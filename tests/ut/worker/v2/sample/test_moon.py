# SPDX-License-Identifier: Apache-2.0

from contextlib import nullcontext
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

import torch
from torch.fx.experimental.proxy_tensor import make_fx

import vllm_ascend.worker.v2.sample.apply_top_k_top_p as sampler
from vllm_ascend.ascend_config import AscendConfig
from vllm_ascend.worker.v2.sample.moon import moon_or_stock


class TestMoon(TestCase):
    def setUp(self):
        device = SimpleNamespace(type="npu")

        def tensor(shape, dtype):
            return SimpleNamespace(
                device=device,
                shape=shape,
                ndim=len(shape),
                dtype=dtype,
                requires_grad=False,
                is_contiguous=lambda: True,
                data_ptr=lambda: 32,
            )

        self.args = (tensor((2, 248320), torch.float32), tensor((2,), torch.int32), tensor((2,), torch.float32))
        self.npu = SimpleNamespace(device=lambda _: nullcontext(), is_current_stream_capturing=lambda: False)
        self.op = Mock()
        self.stock = Mock()
        self.ops = SimpleNamespace(_try_moon=self.op)
        for target, name, value in ((torch, "npu", self.npu), (torch.ops, "_C_ascend", self.ops)):
            patcher = patch.object(target, name, value, create=True)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_registered_dispatch(self):
        candidate = object()
        self.op.return_value = candidate, torch.ones(16, dtype=torch.int32)
        config = AscendConfig(sparse_kv_offload_config=None)
        with (
            patch("vllm_ascend.ascend_config._ASCEND_CONFIG", config),
            patch.object(sampler, "_USE_NPU_TOP_K_TOP_P", True),
            patch.object(sampler, "envs", SimpleNamespace(VLLM_BATCH_INVARIANT=False)),
            patch.object(sampler.torch_npu, "npu_top_k_top_p", self.stock),
        ):
            self.assertIs(sampler.apply_top_k_top_p(*self.args), self.stock.return_value)
            self.op.assert_not_called()
            config.enable_small_k_filter = True
            self.assertIs(sampler.apply_top_k_top_p(*self.args), candidate)
            self.stock.reset_mock()
            self.op.reset_mock()
            self.op.return_value = candidate, torch.tensor([1] * 8 + [0] * 8)
            self.assertIs(sampler.apply_top_k_top_p(*self.args), self.stock.return_value)
            self.op.assert_called_once()
            x, k, p = self.args
            self.stock.assert_called_once_with(x, k=k, p=p)

    def test_batch_status(self):
        cases = (
            ("declined", [0] * 8, False),
            ("negative", [-1] * 8, False),
            ("too large", [32] * 8, False),
            ("inconsistent", [31] * 7 + [7], False),
            ("maximum valid", [31] * 8, True),
        )
        for name, second_row, accepted in cases:
            with self.subTest(name=name):
                self.op.reset_mock()
                self.stock.reset_mock()
                candidate = object()
                flags = [1] * 8 + second_row
                self.op.return_value = candidate, torch.tensor(flags + [0], dtype=torch.int32)
                result = moon_or_stock(*self.args, self.stock, batch_invariant=False)
                self.op.assert_called_once_with(*self.args)
                if accepted:
                    self.stock.assert_not_called()
                    self.assertIs(result, candidate)
                else:
                    self.stock.assert_called_once_with(*self.args, mask_value=-torch.inf, has_topp_only_rows=True)
                    self.assertIs(result, self.stock.return_value)

    def check_bypass(self, *, invariant=False, mask=-torch.inf):
        result = moon_or_stock(
            *self.args, self.stock, batch_invariant=invariant, mask_value=mask, has_topp_only_rows=False
        )
        self.op.assert_not_called()
        self.stock.assert_called_once_with(*self.args, mask_value=mask, has_topp_only_rows=False)
        self.assertIs(result, self.stock.return_value)

    def test_batch_invariant(self):
        self.check_bypass(invariant=True)

    def test_custom_mask(self):
        self.check_bypass(mask=-123.0)

    def test_missing_op(self):
        del self.ops._try_moon
        self.check_bypass()

    def test_capture(self):
        self.npu.is_current_stream_capturing = lambda: True
        self.check_bypass()

    def test_compile(self):
        with patch.object(torch.compiler, "is_compiling", return_value=True):
            self.check_bypass()

    def check_traced_fallback(self, trace):
        logits, k, _ = self.args

        def route(values):
            def stock(*args, **kwargs):
                return values.clone()

            accepted = values < 32
            self.op.return_value = torch.where(accepted, values, -1), accepted.int().repeat_interleave(8)
            return moon_or_stock(logits, k, None, stock, batch_invariant=False)

        valid = torch.tensor([1, 1], dtype=torch.int32)
        mixed = torch.tensor([1, 32], dtype=torch.int32)
        graph = trace(route, valid)
        self.assertTrue(torch.equal(graph(mixed), mixed))
        self.op.assert_not_called()

    @skipUnless(hasattr(torch.jit, "trace"), "TorchScript tracer unavailable")
    def test_jit_trace_routes_to_stock(self):
        self.check_traced_fallback(lambda fn, values: torch.jit.trace(fn, values, check_trace=False))

    def test_make_fx_routes_to_stock(self):
        self.check_traced_fallback(lambda fn, values: make_fx(fn)(values))

    def test_metadata(self):
        self.args[1].dtype = torch.int64
        self.check_bypass()
