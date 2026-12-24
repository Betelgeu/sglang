"""Construct a real V2 communicator on CPU without a GPU process group."""

from unittest.mock import patch

import torch

from sglang.srt.distributed.device_communicators import custom_all_reduce_v2 as car_v2
from sglang.srt.distributed.device_communicators.configs.custom_all_reduce_v2 import (
    _sm90_configs,
)


def make_cpu_custom_all_reduce_v2() -> car_v2.CustomAllReduceV2:
    with (
        patch.object(car_v2, "can_use_custom_all_reduce_v2", return_value=True),
        patch.object(car_v2.dist, "get_rank", return_value=0),
        patch.object(car_v2.dist, "get_world_size", return_value=2),
        patch.object(car_v2, "in_the_same_node_as", return_value=[True, True]),
        patch.object(
            car_v2, "get_all_reduce_config", return_value=_sm90_configs(132)[2]
        ),
        patch.object(car_v2, "register_v2_push_slot_bytes"),
        patch.object(car_v2, "request_symm_workspace"),
        patch.object(car_v2, "IPCManager"),
    ):
        return car_v2.CustomAllReduceV2(None, torch.device("cpu"))
