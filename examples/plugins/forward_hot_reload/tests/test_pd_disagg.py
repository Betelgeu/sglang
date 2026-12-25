"""PD pauses must drain transfers before either forward changes."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest
import sglang_forward_hot_reload as plugin
import torch
from sglang_forward_hot_reload import forward_hot_reload as fhr
from sglang_forward_hot_reload.__main__ import main

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.managers.io_struct import PauseGenerationReqInput
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.pause_state import PauseState
from sglang.srt.managers.scheduler_components.request_list import PD_KINDS, ListKind
from sglang.srt.runtime_context import get_context


@pytest.fixture
def scheduler(monkeypatch):
    monkeypatch.setenv(plugin.ENABLE_ENV, "1")
    monkeypatch.setattr(fhr, "_cpu_backend", lambda scheduler: "gloo")
    queues = {}
    worker = SimpleNamespace(
        disaggregation_mode=DisaggregationMode.PREFILL,
        pause_state=PauseState(),
        running_batch=ScheduleBatch(reqs=[]),
        last_batch=None,
        inflight_steps=[],
        request_lists=lambda: queues,
        request_receiver=SimpleNamespace(has_pending=lambda: False),
        decode_offload_manager=None,
        uocr_runtime=None,
        enable_hierarchical_cache=False,
        enable_lmcache=False,
        enable_unified_cache_external_linker=False,
        flush_cache=lambda: True,
    )
    worker.is_fully_idle = Scheduler.is_fully_idle.__get__(worker)
    worker._pending_results = Scheduler._pending_results.__get__(worker)
    worker._pp_microbatches_drained = Scheduler._pp_microbatches_drained.__get__(worker)
    with get_context().override_server_args():
        yield worker


def _check_idle(scheduler):
    runner = SimpleNamespace(prefill_cuda_graph_runner=None)
    slot = SimpleNamespace(broken=False, active="original")
    return fhr._preflight(scheduler, runner, slot)


@pytest.mark.parametrize("kind", sorted(PD_KINDS, key=lambda k: k.name))
def test_paused_worker_refuses_every_pd_queue(scheduler, kind):
    if kind not in (
        ListKind.PD_BOOTSTRAP,
        ListKind.PD_ROOM_WAITERS,
        ListKind.PD_SENDING,
    ):
        scheduler.disaggregation_mode = DisaggregationMode.DECODE
    scheduler.pause_state.pause()
    scheduler.request_lists()[kind] = [object()]
    with pytest.raises(RuntimeError, match=plugin.BUSY_REFUSAL):
        _check_idle(scheduler)
    scheduler.request_lists().clear()
    assert _check_idle(scheduler) == "original"


def test_retract_keeps_a_live_prefill_chunk_busy(scheduler):
    scheduler.enable_overlap_mlx = False
    scheduler.hisparse_coordinator = scheduler.dllm_config = None
    scheduler._publish_paused_state = lambda: None
    scheduler._retract_batches = Scheduler._retract_batches.__get__(scheduler)
    chunk = SimpleNamespace(finished=lambda: False)
    scheduler.chunked_req = chunk
    scheduler.request_lists()[ListKind.CHUNKED] = [chunk]
    Scheduler.pause_generation(scheduler, PauseGenerationReqInput(mode="retract"))
    assert scheduler.pause_state.paused and scheduler.chunked_req is chunk
    with pytest.raises(RuntimeError, match=plugin.BUSY_REFUSAL):
        _check_idle(scheduler)


@pytest.mark.parametrize("prefill_graphs", [False, True])
def test_prefill_swap_preserves_absent_or_eager_decode(scheduler, prefill_graphs):
    eager = object()
    decode = eager if prefill_graphs else None
    layer = torch.nn.Identity()
    events = []

    def capture():
        events.append("capture")
        runner.prefill_cuda_graph_runner = SimpleNamespace(
            layer_model=layer,
            prefill_backend_name="breakable",
            backend=SimpleNamespace(cleanup=lambda: events.append("release")),
            replay=layer.forward,
        )

    runner = SimpleNamespace(
        model=torch.nn.Identity(),
        eager_runner=eager,
        is_draft_worker=False,
        decode_cuda_graph_runner=decode,
        prefill_cuda_graph_runner=None,
        init_prefill_cuda_graph=capture,
        recapture_decode_cuda_graph=lambda: pytest.fail("unexpected decode capture"),
    )
    if prefill_graphs:
        capture()
    slot = fhr.ForwardSlot(runner.model)
    fhr._preflight(scheduler, runner, slot, prefill_graphs=prefill_graphs)
    with (
        patch("torch.cuda.synchronize"),
        patch.object(fhr, "_all_ranks", lambda _, check, **kwargs: check()),
    ):
        fhr._swap(
            scheduler,
            runner,
            slot,
            lambda x: x + 1,
            "candidate",
            layer_forward=lambda x: x + 2,
            prefill_graphs=prefill_graphs,
        )
    assert runner.model(1) == 2
    assert runner.decode_cuda_graph_runner is decode
    if prefill_graphs:
        assert events == ["capture", "release", "capture"]
        assert runner.prefill_cuda_graph_runner.replay(1) == 3


def test_decode_refuses_prefill_and_rebuilds_a_failed_capture(scheduler):
    scheduler.disaggregation_mode = DisaggregationMode.DECODE
    model = torch.nn.Identity()
    slot = fhr.ForwardSlot(model)

    def capture():
        runner.decode_cuda_graph_runner = None
        if model.forward(1) == 2:
            raise RuntimeError("decode capture failed")
        runner.decode_cuda_graph_runner = model.forward

    runner = SimpleNamespace(
        model=model,
        eager_runner=object(),
        prefill_cuda_graph_runner=None,
        decode_cuda_graph_runner=model.forward,
        recapture_decode_cuda_graph=capture,
    )
    with pytest.raises(RuntimeError, match="decode worker"):
        fhr._preflight(scheduler, runner, slot, prefill_graphs=True)
    with (
        patch("torch.cuda.synchronize"),
        patch.object(fhr, "_all_ranks", lambda _, check, **kwargs: check()),
        pytest.raises(RuntimeError, match="decode capture failed"),
    ):
        fhr._swap(scheduler, runner, slot, lambda x: x + 1, "candidate")
    assert runner.decode_cuda_graph_runner(1) == model(1) == 1


class Endpoint:
    def __init__(self, role, events):
        self.role = role
        self.events = events
        self.active = "original"
        self.reject = None

    def collective_rpc(self, method, **params):
        reload = method == "plugin_forward_hot_reload"
        self.events.append((self.role, "reload" if reload else "restore"))
        if method == self.reject:
            raise RuntimeError(f"{self.role} refused")
        self.active = params["sha256"] if reload else "original"
        report = {"active": self.active, "prefill_graphs": params.get("prefill_graphs")}
        (Path(params["status_dir"]) / "rank-0.json").write_text(json.dumps(report))


PAUSE = dict(
    pause_retract=True,
    prefill_url="http://p",
    decode_url="http://d",
    prefill_admin_api_key="p-key",
    decode_admin_api_key="d-key",
)
PAUSED = [("p", "pause_generation"), ("d", "pause_generation")]
RESUMED = [("d", "continue_generation"), ("p", "continue_generation")]


@pytest.fixture
def pair(tmp_path, monkeypatch):
    events = []
    candidate = tmp_path / "candidate.py"
    candidate.write_text("def make_forward(orig): return orig")

    def post(url, *, json, headers, timeout):
        req = httpx.Request("POST", url)
        role = req.url.host
        assert headers == {"Authorization": f"Bearer {role}-key"}
        assert json == ({"mode": "retract"} if "pause" in url else {})
        events.append((role, req.url.path[1:]))
        return httpx.Response(200, request=req)

    monkeypatch.setattr(httpx, "post", post)
    return Endpoint("p", events), Endpoint("d", events), candidate, events


def test_dual_pause_hash_and_graphs(pair):
    p, d, path, events = pair
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with patch.object(Path, "read_bytes", side_effect=[path.read_bytes()]):
        result = plugin.hot_reload_pd(
            p, d, path, prefill_side_prefill_graphs=True, **PAUSE
        )
    assert events == PAUSED + [("p", "reload"), ("d", "reload")] + RESUMED
    assert p.active == d.active == digest
    assert result["prefill"]["prefill_graphs"] is True
    assert result["decode"]["prefill_graphs"] is False
    events.clear()
    plugin.restore_pd(p, d, **PAUSE)
    assert events == PAUSED + [("p", "restore"), ("d", "restore")] + RESUMED
    assert p.active == d.active == "original"


@pytest.mark.parametrize("rollback_fails", [False, True])
def test_decode_failure_compensates_before_resume(pair, rollback_fails):
    p, d, path, events = pair
    d.reject = "plugin_forward_hot_reload"
    if rollback_fails:
        p.reject = "plugin_restore_forward"
    status = "failed: p refused" if rollback_fails else "succeeded"
    with pytest.raises(
        plugin.PDReloadError, match=f"d refused.*prefill rollback {status}"
    ) as exc:
        plugin.hot_reload_pd(p, d, path, **PAUSE)
    assert (exc.value.rollback_error is not None) == rollback_fails
    assert exc.value.decode_error is exc.value.__cause__
    assert (
        events
        == PAUSED + [("p", "reload"), ("d", "reload"), ("p", "restore")] + RESUMED
    )
    assert (p.active == "original") is not rollback_fails


def test_lost_second_pause_reply_resumes_both(pair, monkeypatch):
    p, d, path, events = pair
    post = httpx.post

    def lose_reply(url, **kwargs):
        response = post(url, **kwargs)
        if url == "http://d/pause_generation":
            raise httpx.ReadTimeout("lost pause reply")
        return response

    monkeypatch.setattr(httpx, "post", lose_reply)
    with pytest.raises(httpx.ReadTimeout, match="lost pause reply"):
        plugin.hot_reload_pd(p, d, path, **PAUSE)
    assert events == PAUSED + RESUMED


def test_restore_attempts_both_even_on_first_error(pair):
    p, d, path, events = pair
    plugin.hot_reload_pd(p, d, path)
    p.reject = "plugin_restore_forward"
    with pytest.raises(RuntimeError, match="prefill restore failed"):
        plugin.restore_pd(p, d, **PAUSE)
    assert p.active != "original" and d.active == "original"
    assert events[-2:] == RESUMED


def test_pd_cli(pair, monkeypatch, capsys):
    p, d, path, events = pair
    sockets = ["--prefill-socket", "p", "--decode-socket", "d"]
    with pytest.raises(SystemExit) as exc:
        main(["pd-restore", *sockets, "--pause-retract", "--prefill-url", "http://p"])
    assert exc.value.code and "HTTP URL" in capsys.readouterr().err
    monkeypatch.setattr(
        plugin.HotReloadClient, "from_socket", lambda name, **kw: {"p": p, "d": d}[name]
    )
    with pytest.raises(SystemExit) as exc:
        main(["pd-reload", *sockets, str(path), "--sha256", "0" * 64])
    error = capsys.readouterr().err
    assert (
        exc.value.code and "does not match sha256" in error and "Traceback" not in error
    )
    assert events == []
    main(["pd-reload", *sockets, str(path), "--prefill-graphs"])
    assert json.loads(capsys.readouterr().out)["prefill"]["prefill_graphs"]
    main(["pd-restore", *sockets])
    assert json.loads(capsys.readouterr().out)["decode"]["active"] == "original"
