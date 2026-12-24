"""How a hot recapture captures custom all-reduce.

A capture that binds the graph's own buffers (the registered capture, SGLang's
default) takes a row of custom all-reduce's fixed-size rank-data table for every
captured collective that reads its peers through it, and nothing frees a row:
an engine that recaptures often overflows the table ("Rank data buffer is
overflowed"), and the failed swap's rollback fails the same way. A recapture
therefore sets ``enable_register_for_capturing = False`` on every custom
all-reduce communicator while it runs, so captured collectives copy their input
into the buffer exchanged at init, which takes no row and registers no IPC
handle. SGLANG_FORWARD_HOT_RELOAD_REGISTERED_CUSTOM_AR=1 preserves each
communicator's existing registration policy.
V2 copy-in requires Core's ``CustomAllReduceV2.enable_register_for_capturing``.
"""

import contextlib
import os
import sys

REGISTERED_OPT_IN = "SGLANG_FORWARD_HOT_RELOAD_REGISTERED_CUSTOM_AR"


def _comms() -> list:
    """Every process group's enabled custom all-reduce communicator, once each."""
    # An engine has imported it to create its groups; without it there are none.
    parallel_state = sys.modules.get("sglang.srt.distributed.parallel_state")
    if parallel_state is None:
        return []
    comms = []
    for ref in tuple(parallel_state._groups.values()):
        group = ref()
        if group is None:
            continue
        comm = group.ca_comm
        if comm is None or comm.disabled:
            continue
        if not any(comm is seen for seen in comms):
            comms.append(comm)
    return comms


def _supports_copy_in(comm) -> bool:
    from sglang.srt.distributed.device_communicators.custom_all_reduce import (
        CustomAllreduce,
    )
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )

    if isinstance(comm, (CustomAllreduce, CustomAllReduceV2)):
        return True
    # AITER is optional and probes the GPU on import. An active group loaded it.
    aiter = sys.modules.get("aiter.dist.device_communicators.custom_all_reduce")
    return aiter is not None and isinstance(comm, aiter.CustomAllreduce)


def registered_capture_requested() -> bool:
    return os.environ.get(REGISTERED_OPT_IN) == "1"


def unsupported_communicator(comms=None) -> str | None:
    """Name the first active communicator that cannot guarantee copy-in."""
    if comms is None:
        comms = _comms()
    return next((type(c).__name__ for c in comms if not _supports_copy_in(c)), None)


def capture_mode() -> str | None:
    """How a recapture captures custom all-reduce: "copy_in", "registered", or
    None without custom all-reduce."""
    comms = _comms()
    if not comms:
        return None
    if unsupported_communicator(comms) is not None:
        return "registered"
    if registered_capture_requested() and any(
        comm.enable_register_for_capturing for comm in comms
    ):
        return "registered"
    return "copy_in"


@contextlib.contextmanager
def copy_in():
    """Capture custom all-reduce through its init-time input buffer while open."""
    comms = []
    if not registered_capture_requested():
        comms = [comm for comm in _comms() if _supports_copy_in(comm)]
    previous = [comm.enable_register_for_capturing for comm in comms]
    try:
        for comm in comms:
            comm.enable_register_for_capturing = False
        yield
    finally:
        for comm, value in zip(comms, previous):
            comm.enable_register_for_capturing = value
