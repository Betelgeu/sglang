"""Exercise a Mooncake TCP handoff across two GPU workers with private sockets."""

import hashlib
import os
import secrets
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from tempfile import TemporaryDirectory

import httpx
import pytest
import sglang_forward_hot_reload as plugin


@pytest.mark.skipif(
    os.environ.get("SGLANG_FORWARD_HOT_RELOAD_TEST_PD") != "1",
    reason="set SGLANG_FORWARD_HOT_RELOAD_TEST_PD=1 on a two-GPU host",
)
def test_launch_server_pd(tmp_path):
    from sglang.test.test_utils import (
        DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
        find_available_port,
        popen_launch_pd_server,
        terminate_and_kill_process_tree,
    )
    from sglang.utils import wait_for_http_ready

    model = os.environ.get("SGLANG_FORWARD_HOT_RELOAD_TEST_MODEL", "Qwen/Qwen3-0.6B")
    bootstrap_port = find_available_port(9000)
    path = tmp_path / "candidate.py"
    path.write_text("def make_forward(original): return original\n")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    key = secrets.token_hex(16)
    urls = {}
    clients = {}
    with TemporaryDirectory() as directory, ExitStack() as stack:
        for gpu, role in enumerate(("prefill", "decode")):
            sock = f"{directory}/{role}.sock"
            url = f"http://127.0.0.1:{find_available_port(30000 + gpu * 2000)}"
            args = [
                "--base-gpu-id",
                str(gpu),
                "--disaggregation-mode",
                role,
                "--disaggregation-transfer-backend",
                "mooncake_tcp",
                "--disaggregation-bootstrap-port",
                str(bootstrap_port),
                "--max-total-tokens",
                "8192",
                "--context-length",
                "4096",
                "--max-running-requests",
                "8",
                "--cuda-graph-backend-prefill",
                "disabled",
            ]
            if role == "decode":
                args += [
                    "--cuda-graph-backend-decode",
                    "full",
                    "--cuda-graph-bs-decode",
                    "1",
                ]
            process = popen_launch_pd_server(
                model,
                url,
                timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
                other_args=args,
                env={
                    plugin.ENABLE_ENV: "1",
                    plugin.SOCKET_ENV: sock,
                    "SGLANG_ADMIN_API_KEY": key,
                    "MOONCAKE_PROTOCOL": "tcp",
                },
            )
            stack.callback(terminate_and_kill_process_tree, process)
            wait_for_http_ready(
                f"{url}/health",
                timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
                process=process,
            )
            urls[role] = url
            clients[role] = plugin.HotReloadClient.from_socket(sock)

        def generate(room):
            def request(role):
                response = httpx.post(
                    f"{urls[role]}/generate",
                    json={
                        "text": "The capital of France is",
                        "bootstrap_host": "127.0.0.1",
                        "bootstrap_port": bootstrap_port,
                        "bootstrap_room": room,
                        "sampling_params": {
                            "temperature": 0,
                            "max_new_tokens": 16,
                            "ignore_eos": True,
                        },
                    },
                    timeout=60,
                )
                response.raise_for_status()
                data = response.json()
                assert data["meta_info"]["finish_reason"]["type"] != "abort"
                return data["output_ids"]

            with ThreadPoolExecutor(2) as pool:
                first, tokens = pool.map(request, ("prefill", "decode"))
            assert len(tokens) == 16 and tokens[:1] == first
            return tokens

        pause = dict(
            pause_retract=True,
            prefill_url=urls["prefill"],
            decode_url=urls["decode"],
            prefill_admin_api_key=key,
            decode_admin_api_key=key,
        )
        baseline = generate(1)
        loaded = plugin.hot_reload_pd(**clients, candidate_path=path, **pause)
        assert generate(2) == baseline
        restored = plugin.restore_pd(**clients, **pause)
        assert generate(3) == baseline
        for role in clients:
            assert loaded[role]["active"] == digest
            assert restored[role]["active"] == "original"
            for result in (loaded, restored):
                assert result[role]["disaggregation_mode"] == role
                assert result[role]["decode_bs"] == ([1] if role == "decode" else [])
        assert loaded["decode"]["calls"][0]["capture"] > 0
        assert restored["prefill"]["calls"][0]["eager"] > 0
