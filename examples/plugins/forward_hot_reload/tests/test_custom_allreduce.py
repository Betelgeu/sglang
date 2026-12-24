"""Hot recapture must stage graph inputs and restore each communicator's policy."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from sglang_forward_hot_reload import custom_allreduce as car
from sglang_forward_hot_reload import prefill_recapture

from sglang.srt.distributed import parallel_state
from sglang.srt.distributed.device_communicators import custom_all_reduce as v1
from sglang.test.custom_all_reduce_utils import make_cpu_custom_all_reduce_v2


def make_v1():
    with (
        patch.object(v1.ops, "IS_CUSTOM_AR_AVAILABLE", True),
        patch.object(v1.dist, "get_rank", return_value=0),
        patch.object(v1.dist, "get_world_size", return_value=2),
        patch.object(v1, "can_use_custom_all_reduce_with_nvlink", return_value=True),
        patch.object(v1.CustomAllreduce, "create_shared_buffer"),
        patch.object(v1.ops, "meta_size", return_value=0, create=True),
        patch.object(v1.ops, "init_custom_ar", return_value=0, create=True),
        patch.object(v1.ops, "register_buffer", create=True),
    ):
        return v1.CustomAllreduce(None, torch.device("cpu"), max_size=1024)


def groups(*comms):
    refs = {i: lambda c=c: SimpleNamespace(ca_comm=c) for i, c in enumerate(comms)}
    refs["expired"] = lambda: None
    return patch.object(parallel_state, "_groups", refs)


class TestCustomAllreduceCapture(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ))
        os.environ.pop(car.REGISTERED_OPT_IN, None)

    def test_mixed_groups_restore_each_policy(self):
        legacy = make_v1()
        tp = make_cpu_custom_all_reduce_v2()
        staged = make_cpu_custom_all_reduce_v2()
        staged.enable_register_for_capturing = False
        with groups(legacy, tp, tp, staged):
            self.assertEqual(car.capture_mode(), "copy_in")
            with car.copy_in():
                self.assertFalse(legacy.enable_register_for_capturing)
                self.assertFalse(tp.enable_register_for_capturing)
                self.assertFalse(staged.enable_register_for_capturing)
            self.assertTrue(legacy.enable_register_for_capturing)
            self.assertTrue(tp.enable_register_for_capturing)
            self.assertFalse(staged.enable_register_for_capturing)

    def test_failed_nested_capture_restores_registration(self):
        tp = make_cpu_custom_all_reduce_v2()
        with groups(tp):
            with self.assertRaisesRegex(RuntimeError, "capture failed"), car.copy_in():
                with car.copy_in():
                    self.assertFalse(tp.enable_register_for_capturing)
                self.assertFalse(tp.enable_register_for_capturing)
                raise RuntimeError("capture failed")
            self.assertTrue(tp.enable_register_for_capturing)

    def test_explicit_registered_capture(self):
        tp = make_cpu_custom_all_reduce_v2()
        os.environ[car.REGISTERED_OPT_IN] = "1"
        with groups(tp):
            self.assertEqual(car.capture_mode(), "registered")
            with car.copy_in():
                self.assertTrue(tp.enable_register_for_capturing)
            with self.assertRaisesRegex(RuntimeError, f"unset {car.REGISTERED_OPT_IN}"):
                prefill_recapture._check_registered_capture()

    def test_opt_in_preserves_effective_registration(self):
        legacy = make_v1()
        tp = make_cpu_custom_all_reduce_v2()
        tp.enable_register_for_capturing = False
        os.environ[car.REGISTERED_OPT_IN] = "1"
        with groups(legacy, tp):
            self.assertEqual(car.capture_mode(), "registered")
            legacy.enable_register_for_capturing = False
            self.assertEqual(car.capture_mode(), "copy_in")
            prefill_recapture._check_registered_capture()

    def test_unknown_communicator_cannot_guarantee_copy_in(self):
        tp = make_cpu_custom_all_reduce_v2()
        other = SimpleNamespace(disabled=False)
        with groups(tp, other):
            self.assertEqual(car.capture_mode(), "registered")
            with car.copy_in():
                self.assertFalse(tp.enable_register_for_capturing)
                self.assertNotIn("enable_register_for_capturing", vars(other))
            for opt_in in ("0", "1"):
                os.environ[car.REGISTERED_OPT_IN] = opt_in
                with self.assertRaisesRegex(
                    RuntimeError, "SimpleNamespace does not support copy-in"
                ) as exc:
                    prefill_recapture._check_registered_capture()
                self.assertNotIn(car.REGISTERED_OPT_IN, str(exc.exception))

    def test_disabled_and_expired_groups_are_ignored(self):
        tp = make_cpu_custom_all_reduce_v2()
        tp.disabled = True
        with groups(None, tp), car.copy_in():
            self.assertIsNone(car.capture_mode())
            self.assertTrue(tp.enable_register_for_capturing)


if __name__ == "__main__":
    unittest.main()
