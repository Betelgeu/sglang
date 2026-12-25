"""Coordinate one trusted prefill/decode pair under a single controller."""

from __future__ import annotations

import hashlib
from contextlib import ExitStack, contextmanager
from pathlib import Path

import sglang_forward_hot_reload as plugin


class PDReloadError(RuntimeError):
    """Decode failed after prefill changed. A None rollback_error means it recovered."""

    def __init__(self, decode_error, rollback_error):
        self.decode_error = decode_error
        self.rollback_error = rollback_error
        status = "succeeded" if rollback_error is None else f"failed: {rollback_error}"
        super().__init__(
            f"decode reload failed: {decode_error}; prefill rollback {status}"
        )


@contextmanager
def _paused(
    prefill,
    decode,
    *,
    pause_retract=False,
    prefill_url=None,
    decode_url=None,
    prefill_admin_api_key=None,
    decode_admin_api_key=None,
):
    with ExitStack() as stack:
        if pause_retract:
            targets = (
                (prefill_url or prefill, prefill_admin_api_key),
                (decode_url or decode, decode_admin_api_key),
            )
            if any(isinstance(t, plugin.HotReloadClient) for t, _ in targets):
                raise ValueError("pause_retract needs an HTTP URL for each socket")
            for target, key in targets:
                stack.enter_context(plugin.pause_retract(target, admin_api_key=key))
        yield


def hot_reload_pd(
    prefill,
    decode,
    candidate_path,
    sha256: str | None = None,
    *,
    prefill_side_prefill_graphs: bool = False,
    **pause_options,
) -> dict:
    """Pin one candidate for both sides. On decode failure restore prefill to original.

    With pause_retract=True, supply prefill_url/decode_url for socket clients
    and optionally prefill_admin_api_key/decode_admin_api_key.
    """
    path = Path(candidate_path).resolve()
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if sha256 is not None and sha256 != digest:
        raise ValueError(f"{path} does not match sha256 {sha256}")
    with _paused(prefill, decode, **pause_options):
        p = plugin.hot_reload_forward(
            prefill,
            path,
            digest,
            prefill_graphs=prefill_side_prefill_graphs,
            expected_mode="prefill",
        )
        try:
            d = plugin.hot_reload_forward(decode, path, digest, expected_mode="decode")
        except Exception as error:
            rollback_error = None
            try:
                plugin.restore_forward(prefill, expected_mode="prefill")
            except Exception as failure:
                rollback_error = failure
            raise PDReloadError(error, rollback_error) from error
        return {"prefill": p, "decode": d}


def restore_pd(prefill, decode, **pause_options) -> dict:
    """Attempt both restores under the same optional pauses as hot_reload_pd."""
    results = {}
    errors = []
    with _paused(prefill, decode, **pause_options):
        for role, endpoint in (("prefill", prefill), ("decode", decode)):
            try:
                results[role] = plugin.restore_forward(endpoint, expected_mode=role)
            except Exception as exc:
                errors.append(f"{role} restore failed: {exc}")
        if errors:
            raise RuntimeError("; ".join(errors))
    return results
