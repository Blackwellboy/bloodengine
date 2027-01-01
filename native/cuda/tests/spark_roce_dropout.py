"""Test RoCE mid-reply CUDA-graph dropout detection and bounded TCP bootstrap timeouts."""
import json
import os
from pathlib import Path
import re
import socket
import struct
import subprocess
from tempfile import TemporaryDirectory
import time

from host_loader import build_loader, dense, forward_source, load, shard

ROCE_CPP = (Path(__file__).resolve().parents[1] / "spark/spark_roce.cpp").read_text()


def test_graph_dropout_guard():
    """Simulate a peer dropping out during CUDA Graph replay (zero host RoCE wrappers called)."""
    stubs = r"""
static int mock_fault_flag = 0;
static int32_t mock_roce_check_fault(const be_roce_comm_t*) {
    return mock_fault_flag ? BE_ERR_COMM_FAILED : BE_OK;
}
#undef cudaGraphDestroy
#undef cudaGraphExecDestroy
#undef be_roce_check_fault
#define cudaGraphDestroy(g) ((void)(g), cudaSuccess)
#define cudaGraphExecDestroy(ex) ((void)(ex), cudaSuccess)
#define be_roce_check_fault mock_roce_check_fault
"""
    src = forward_source()
    # Replace host_loader's aborting graph macros inside forward_source with our mock hooks.
    src = src.replace(
        "#define cudaStreamBeginCapture(...) cudaErrorNotSupported\n"
        "#define cudaStreamEndCapture(...) (abort(),cudaSuccess)\n"
        "#define cudaGraphInstantiate(...) (abort(),cudaSuccess)\n"
        "#define cudaGraphLaunch(...) (abort(),cudaSuccess)",
        r"""
static int mock_graph_dummy = 0;
static int mock_exec_dummy = 0;
static int mock_fault_on_launch = 0;
static int mock_fault_on_sync = 0;
static int mock_graph_launches = 0;
static int mock_sync_calls = 0;
static cudaError_t mock_begin_capture(cudaStream_t, cudaStreamCaptureMode) { return cudaSuccess; }
static cudaError_t mock_end_capture(cudaStream_t, cudaGraph_t* g) { *g = reinterpret_cast<cudaGraph_t>(&mock_graph_dummy); return cudaSuccess; }
static cudaError_t mock_instantiate(cudaGraphExec_t* ex, cudaGraph_t, void*, void*, size_t) { *ex = reinterpret_cast<cudaGraphExec_t>(&mock_exec_dummy); return cudaSuccess; }
static cudaError_t mock_launch(cudaGraphExec_t, cudaStream_t) {
    ++mock_graph_launches;
    if (mock_fault_on_launch > 0 && mock_graph_launches == mock_fault_on_launch) mock_fault_flag = 2;
    return cudaSuccess;
}
static cudaError_t mock_sync(cudaStream_t) {
    ++mock_sync_calls;
    if (mock_fault_on_sync > 0 && mock_sync_calls == mock_fault_on_sync) mock_fault_flag = 1;
    return cudaSuccess;
}
#undef cudaStreamSynchronize
#define cudaStreamBeginCapture mock_begin_capture
#define cudaStreamEndCapture mock_end_capture
#define cudaGraphInstantiate mock_instantiate
#define cudaGraphLaunch mock_launch
#define cudaStreamSynchronize mock_sync
""",
    )
    assert "mock_launch" in src

    check = r"""
    int32_t ids[6] = {1, 2, 0, 3, 1, 2}, tokens[8] = {};
    float logits[137] = {};
    uint32_t len = 99;

    // 1. Healthy CUDA-graph TP=2 decode runs cleanly.
    mock_fault_flag = mock_fault_on_launch = mock_fault_on_sync = mock_graph_launches = mock_sync_calls = 0;
    int grc = be_engine_generate(e, ids, 6, 4, -1, 0, nullptr, tokens, &len, nullptr);
    assert(grc == BE_OK && len == 4 && e->graph_ready && mock_graph_launches == 3);

    // 2. Peer drops out mid-reply on CUDA Graph replay #2 (no host RoCE wrappers called!).
    //    Must fail immediately with BE_ERR_COMM_FAILED and len == 0, NOT silent corrupt tokens.
    mock_fault_flag = mock_fault_on_sync = mock_graph_launches = mock_sync_calls = 0;
    mock_fault_on_launch = 2;
    len = 99;
    grc = be_engine_generate(e, ids, 6, 5, -1, 0, nullptr, tokens, &len, nullptr);
    assert(grc == BE_ERR_COMM_FAILED && len == 0 && mock_graph_launches == 2);

    // 3. Sticky fault: next request on the dead communicator must fail immediately with 0 launches.
    mock_fault_on_launch = 0;
    mock_graph_launches = 0;
    len = 99;
    grc = be_engine_generate(e, ids, 6, 4, -1, 0, nullptr, tokens, &len, nullptr);
    assert(grc == BE_ERR_COMM_FAILED && len == 0 && mock_graph_launches == 0);
    grc = be_engine_forward_logits(e, ids, 4, 0, logits);
    assert(grc == BE_ERR_COMM_FAILED);

    // 4. Async fault occurring during prefill stream sync (after host wrapper returned BE_OK).
    mock_fault_flag = mock_fault_on_launch = mock_graph_launches = mock_sync_calls = 0;
    mock_fault_on_sync = 1;
    len = 99;
    grc = be_engine_generate(e, ids, 6, 4, -1, 0, nullptr, tokens, &len, nullptr);
    assert(grc == BE_ERR_COMM_FAILED && len == 0 && mock_graph_launches == 0);
"""
    with TemporaryDirectory() as directory:
        tmp = Path(directory)
        build_loader(tmp, check, extra=src, stubs=stubs, setup="opts.tp_world_size = 2; opts.use_cuda_graph = 1;")
        cfg, weights = dense()
        cfg.update(num_key_value_heads=2, intermediate_size=318)
        for name in weights:
            if ".mlp." in name:
                weights[name] = [318 if d == 317 else d for d in weights[name]]
            elif ".k_proj." in name or ".v_proj." in name:
                weights[name] = [64, 32]
        (tmp / "config.json").write_text(json.dumps(cfg))
        shard(tmp / "model.safetensors", weights)
        load(tmp, tmp)


def test_bootstrap_timeouts_and_bind():
    """Slice real tcp_bootstrap_star from spark_roce.cpp and verify bounded timeout & bind."""
    start = ROCE_CPP.index("static int64_t roce_env_timeout_ms(")
    end = ROCE_CPP.index("\nstatic std::string netdev_for_ib(", start)
    sliced = ROCE_CPP[start:end]

    harness = r"""
#include <algorithm>
#include <arpa/inet.h>
#include <cassert>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>

constexpr int kMaxWorld = 4;
constexpr uint32_t kBootstrapMagic = 0x42455243u;
""" + sliced + r"""

int main(int argc, char** argv) {
    assert(roce_collective_timeout_ms() >= 500);
    assert(argc >= 3);
    const uint32_t rank = static_cast<uint32_t>(std::atoi(argv[1]));
    const uint32_t port = static_cast<uint32_t>(std::atoi(argv[2]));
    const char* host = (argc >= 4) ? argv[3] : "127.0.0.1";
    int fds[kMaxWorld];
    bool ok = tcp_bootstrap_star(rank, 2u, host, port, fds);
    for (int i = 0; i < kMaxWorld; ++i) if (fds[i] >= 0) ::close(fds[i]);
    return ok ? 0 : 1;
}
"""
    with TemporaryDirectory() as directory:
        tmp = Path(directory)
        cpp = tmp / "boot.cpp"
        exe = tmp / "boot"
        cpp.write_text(harness)
        subprocess.run(["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", "-Wno-unused-function", str(cpp), "-o", str(exe)], check=True)

        def free_port():
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.bind(("127.0.0.1", 0))
                return s.getsockname()[1]

        # 1. Missing peer: rank 0 must time out cleanly instead of blocking forever in accept().
        p1 = free_port()
        t0 = time.monotonic()
        r1 = subprocess.run([exe, "0", str(p1)],
                            env=dict(os.environ, BE_ROCE_BOOTSTRAP_TIMEOUT_MS="250", BE_ROCE_BIND_ADDR="127.0.0.1"),
                            capture_output=True, text=True, timeout=5)
        dt1 = time.monotonic() - t0
        assert r1.returncode == 1 and "timed out" in r1.stderr and dt1 < 2.0, (r1.returncode, dt1, r1.stderr)

        # 2. Silent TCP peer connects and sends 0 bytes: must NOT wedge rank 0 inside tcp_recv_all!
        p2 = free_port()
        t0 = time.monotonic()
        proc = subprocess.Popen([exe, "0", str(p2)],
                                env=dict(os.environ, BE_ROCE_BOOTSTRAP_TIMEOUT_MS="350", BE_ROCE_BIND_ADDR="127.0.0.1"),
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        # Connect and hold open without sending magic bytes.
        cli = None
        for _ in range(40):
            try:
                cli = socket.create_connection(("127.0.0.1", p2), timeout=0.5)
                break
            except OSError:
                time.sleep(0.02)
        assert cli is not None, "could not connect silent client to rank 0"
        try:
            _, err = proc.communicate(timeout=5)
        finally:
            cli.close()
        dt2 = time.monotonic() - t0
        assert proc.returncode == 1 and "timed out" in err and dt2 < 2.5, (proc.returncode, dt2, err)

        # 2b. A hello sent in pieces can't outlast the limit.
        p2b = free_port()
        proc = subprocess.Popen([exe, "0", str(p2b)],
                                env=dict(os.environ, BE_ROCE_BOOTSTRAP_TIMEOUT_MS="500", BE_ROCE_BIND_ADDR="127.0.0.1"),
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        cli = None
        for _ in range(40):
            try:
                cli = socket.create_connection(("127.0.0.1", p2b), timeout=0.5)
                break
            except OSError:
                time.sleep(0.01)
        assert cli is not None, "could not connect slow client to rank 0"
        magic = int(re.search(r"kBootstrapMagic\s*=\s*(0x[0-9A-Fa-f]+)", ROCE_CPP)[1], 16)
        try:
            for byte in struct.pack("<II", magic, 1):
                cli.sendall(bytes([byte]))
                time.sleep(0.15)
        except OSError:
            pass  # rank 0 has hung up, as it should
        try:
            _, err = proc.communicate(timeout=5)
        finally:
            cli.close()
        assert proc.returncode == 1 and "timed out" in err, (proc.returncode, err)

        # 3. Invalid BE_ROCE_BIND_ADDR fails immediately.
        p3 = free_port()
        r3 = subprocess.run([exe, "0", str(p3)],
                            env=dict(os.environ, BE_ROCE_BOOTSTRAP_TIMEOUT_MS="250", BE_ROCE_BIND_ADDR="not-an-ip"),
                            capture_output=True, text=True, timeout=5)
        assert r3.returncode == 1 and "invalid BE_ROCE_BIND_ADDR" in r3.stderr, (r3.returncode, r3.stderr)

        # 4. Healthy 2-rank loopback handshake with BE_ROCE_BIND_ADDR succeeds quickly.
        p4 = free_port()
        env4 = dict(os.environ, BE_ROCE_BOOTSTRAP_TIMEOUT_MS="3000", BE_ROCE_BIND_ADDR="127.0.0.1")
        s0 = subprocess.Popen([exe, "0", str(p4)], env=env4, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        s1 = subprocess.Popen([exe, "1", str(p4), "127.0.0.1"], env=env4, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        _, e0 = s0.communicate(timeout=5)
        _, e1 = s1.communicate(timeout=5)
        assert s0.returncode == 0 and s1.returncode == 0, (s0.returncode, e0, s1.returncode, e1)

        # 5. Default unbounded mode (BE_ROCE_BOOTSTRAP_TIMEOUT_MS unset): silent client times out
        #    on its 1 s per-connection handshake without aborting rank 0, and real rank 1 joins cleanly.
        p5 = free_port()
        env5 = {k: v for k, v in os.environ.items() if k != "BE_ROCE_BOOTSTRAP_TIMEOUT_MS"}
        env5["BE_ROCE_BIND_ADDR"] = "127.0.0.1"
        r0 = subprocess.Popen([exe, "0", str(p5)], env=env5, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        stray = None
        for _ in range(40):
            try:
                stray = socket.create_connection(("127.0.0.1", p5), timeout=0.5)
                break
            except OSError:
                time.sleep(0.02)
        assert stray is not None, "could not connect stray silent client"
        r1 = subprocess.Popen([exe, "1", str(p5), "127.0.0.1"], env=env5, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            _, er0 = r0.communicate(timeout=12)
            _, er1 = r1.communicate(timeout=12)
        finally:
            stray.close()
        assert r0.returncode == 0 and r1.returncode == 0, (r0.returncode, er0, r1.returncode, er1)

    # Verify host_exchange_bytes_op also respects BE_ROCE_TIMEOUT_MS (no leftover hardcoded 30 s wait).
    hex_start = ROCE_CPP.index("bool host_exchange_bytes_op(")
    hex_end = ROCE_CPP.index("bool host_exchange_bytes(", hex_start)
    hex_body = ROCE_CPP[hex_start:hex_end]
    assert "roce_exchange_timeout_ms(nbytes)" in hex_body and "chrono::seconds>" not in hex_body


if __name__ == "__main__":
    test_graph_dropout_guard()
    test_bootstrap_timeouts_and_bind()
