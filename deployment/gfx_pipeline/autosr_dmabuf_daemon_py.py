#!/usr/bin/env python3
"""Workstation-compatible Python implementation of the EXACT same autosr_ipc.h binary
SCM_RIGHTS DMA-BUF/memfd Unix socket protocol used by C++ autosr_dmabuf_daemon.cpp!

Supports multiplexed selectors.DefaultSelector multi-client serving (eliminating
oldSwapchain recreation deadlocks), atomic temp-bind/rename socket readiness,
fstat/overflow validation, and EINTR-safe socket I/O.
"""

import argparse
import array
import errno
import json
import mmap
import os
import selectors
import signal
import socket
import struct
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
import numpy as np
import onnxruntime as ort

IPC_MAGIC = 0x41535232
REQ_FMT = "<IIIIQQQQ"    # magic, src_w, src_h, slots, in_stride, out_stride, in_total, out_total
ACK_FMT = "<IIIIIIffff"  # ok, r_down, r_up, luma_only, lr_w, lr_h, in_inv_scale, in_zp, out_scale, out_zp
JOB_FMT = "<II"          # slot, frame_id

g_stop = False


def _on_sig(_s, _f):
    global g_stop
    g_stop = True


def recv_handshake(conn: socket.socket):
    req_sz = struct.calcsize(REQ_FMT)
    fds = array.array("i")
    flags = getattr(socket, "MSG_CMSG_CLOEXEC", 0)
    while True:
        try:
            msg, ancdata, msg_flags, _addr = conn.recvmsg(req_sz, socket.CMSG_SPACE(8 * fds.itemsize), flags)
            break
        except InterruptedError:
            continue
        except OSError:
            return None, -1, -1

    for cmsg_level, cmsg_type, cmsg_data in ancdata:
        if cmsg_level == socket.SOL_SOCKET and cmsg_type == socket.SCM_RIGHTS:
            fds.frombytes(cmsg_data[: len(cmsg_data) - (len(cmsg_data) % fds.itemsize)])

    if len(msg) != req_sz or (msg_flags & getattr(socket, "MSG_CTRUNC", 0)) or len(fds) != 2:
        for fd in fds:
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass
        return None, -1, -1
    return struct.unpack(REQ_FMT, msg), fds[0], fds[1]


def recv_exact(conn: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        try:
            chunk = conn.recv(n - len(buf))
        except InterruptedError:
            continue
        except OSError:
            return b""
        if not chunk:
            return b""
        buf.extend(chunk)
    return bytes(buf)


@dataclass
class PyClient:
    conn: socket.socket
    connected_at: float
    handshake_done: bool = False
    slots: int = 0
    in_stride: int = 0
    out_stride: int = 0
    fd_in: int = -1
    fd_out: int = -1
    mm_in: Optional[mmap.mmap] = None
    mm_out: Optional[mmap.mmap] = None
    frames: int = 0
    total_ms: float = 0.0

    def close(self) -> None:
        if self.mm_in is not None:
            try:
                self.mm_in.close()
            except Exception:
                pass
            self.mm_in = None
        if self.mm_out is not None:
            try:
                self.mm_out.close()
            except Exception:
                pass
            self.mm_out = None
        for fd_attr in ("fd_in", "fd_out"):
            fd = getattr(self, fd_attr)
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass
                setattr(self, fd_attr, -1)
        try:
            self.conn.close()
        except OSError:
            pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sock", type=str, default="/tmp/autosr_test.sock")
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("/mnt/d/Bazzite-NPU/deployment/onnx/npu_u8io/s2d_balanced_rgb_720p_v2_pureconv_xint8_u8io.onnx"),
    )
    args = parser.parse_args()

    signal.signal(signal.SIGINT, _on_sig)
    signal.signal(signal.SIGTERM, _on_sig)

    qpath = args.model.with_suffix(".io_quant.json")
    qmeta = json.loads(qpath.read_text()) if qpath.exists() else {}
    in_inv_scale = float(qmeta.get("input_quant", {}).get("inv_scale", 128.0))
    in_zp = float(qmeta.get("input_quant", {}).get("zero_point", 128.0))
    out_scale = float(qmeta.get("output_quant", {}).get("scale", 0.00390625))
    out_zp = float(qmeta.get("output_quant", {}).get("zero_point", 128.0))

    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    sess = ort.InferenceSession(str(args.model), sess_options=so, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name
    in_shape = tuple(sess.get_inputs()[0].shape)
    out_shape = tuple(sess.get_outputs()[0].shape)
    in_bytes = int(np.prod(in_shape))
    out_bytes = int(np.prod(out_shape))
    layout = str(qmeta.get("layout", "")).upper()
    is_nhwc = (layout == "NHWC") or (
        len(in_shape) == 4 and in_shape[3] in (4, 12, 16, 48, 75, 108) and in_shape[1] > in_shape[3]
    )
    if is_nhwc:
        lr_h, lr_w, c_in = int(in_shape[1]), int(in_shape[2]), int(in_shape[3])
    else:
        c_in, lr_h, lr_w = int(in_shape[1]), int(in_shape[2]), int(in_shape[3])
    r_down = 2
    r_up = 3
    luma_only = 1 if c_in == r_down * r_down else 0

    sock_path = Path(args.sock)
    sock_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_sock = str(sock_path) + f".tmp.{os.getpid()}"
    if os.path.exists(tmp_sock):
        os.unlink(tmp_sock)
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(tmp_sock)
    os.chmod(tmp_sock, 0o666)
    srv.listen(8)
    os.replace(tmp_sock, str(sock_path))
    srv.setblocking(False)
    print(
        f"[autosr-py-daemon] READY multi-client model={args.model.name} layout={'NHWC' if is_nhwc else 'NCHW'} lr={lr_w}x{lr_h} sock={args.sock}",
        flush=True,
    )

    sel = selectors.DefaultSelector()
    sel.register(srv, selectors.EVENT_READ, data=None)
    clients: dict[int, PyClient] = {}
    job_sz = struct.calcsize(JOB_FMT)

    def _drop_client(cli: PyClient) -> None:
        try:
            sel.unregister(cli.conn)
        except Exception:
            pass
        clients.pop(cli.conn.fileno(), None)
        if cli.handshake_done:
            print(
                f"[autosr-py-daemon] Client detached after {cli.frames} frames (avg {cli.total_ms / max(1, cli.frames):.1f} ms/frame)",
                flush=True,
            )
        cli.close()

    try:
        while not g_stop:
            try:
                events = sel.select(timeout=0.25)
            except InterruptedError:
                continue
            now = time.monotonic()

            for key, _mask in events:
                if key.fileobj is srv:
                    try:
                        conn, _ = srv.accept()
                    except OSError:
                        continue
                    if len(clients) >= 8:
                        conn.close()
                        continue
                    conn.settimeout(0.5)
                    cli = PyClient(conn=conn, connected_at=now)
                    clients[conn.fileno()] = cli
                    sel.register(conn, selectors.EVENT_READ, data=cli)
                else:
                    cli: PyClient = key.data
                    if not cli.handshake_done:
                        req, fd_in, fd_out = recv_handshake(cli.conn)
                        valid = False
                        if req is not None:
                            magic, src_w, src_h, slots, in_stride, out_stride, in_total, out_total = req
                            if (
                                magic == IPC_MAGIC
                                and src_w == 1280
                                and src_h == 720
                                and 3 <= slots <= 8
                                and in_bytes <= in_stride <= 16 * 1024 * 1024
                                and out_bytes <= out_stride <= 16 * 1024 * 1024
                                and (slots - 1) * in_stride + in_bytes <= in_total <= 128 * 1024 * 1024
                                and (slots - 1) * out_stride + out_bytes <= out_total <= 128 * 1024 * 1024
                                and os.fstat(fd_in).st_size >= in_total
                                and os.fstat(fd_out).st_size >= out_total
                            ):
                                valid = True
                        if not valid:
                            try:
                                cli.conn.sendall(struct.pack(ACK_FMT, 0, 0, 0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0))
                            except OSError:
                                pass
                            if fd_in >= 0:
                                os.close(fd_in)
                            if fd_out >= 0:
                                os.close(fd_out)
                            _drop_client(cli)
                            continue

                        cli.fd_in, cli.fd_out = fd_in, fd_out
                        cli.slots, cli.in_stride, cli.out_stride = slots, in_stride, out_stride
                        cli.mm_in = mmap.mmap(fd_in, in_total, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
                        cli.mm_out = mmap.mmap(fd_out, out_total, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
                        ack = struct.pack(
                            ACK_FMT, 1, r_down, r_up, luma_only, lr_w, lr_h, in_inv_scale, in_zp, out_scale, out_zp
                        )
                        try:
                            cli.conn.sendall(ack)
                        except OSError:
                            _drop_client(cli)
                            continue
                        cli.handshake_done = True
                        print(
                            f"[autosr-py-daemon] Client attached ({src_w}x{src_h}, slots={slots}, fds={fd_in},{fd_out}, active={len(clients)})",
                            flush=True,
                        )
                    else:
                        raw = recv_exact(cli.conn, job_sz)
                        if not raw:
                            _drop_client(cli)
                            continue
                        slot, frame_id = struct.unpack(JOB_FMT, raw)
                        if slot >= cli.slots:
                            _drop_client(cli)
                            continue
                        t0 = time.perf_counter()
                        arr_in = np.frombuffer(cli.mm_in, dtype=np.uint8, count=in_bytes, offset=slot * cli.in_stride).reshape(in_shape)
                        res = sess.run([out_name], {in_name: arr_in})[0]
                        arr_out = np.frombuffer(cli.mm_out, dtype=np.uint8, count=out_bytes, offset=slot * cli.out_stride)
                        arr_out[:] = res.reshape(-1)
                        del arr_in, arr_out
                        cli.total_ms += (time.perf_counter() - t0) * 1000.0
                        cli.frames += 1
                        try:
                            cli.conn.sendall(struct.pack(JOB_FMT, slot, frame_id))
                        except OSError:
                            _drop_client(cli)
                            continue

            for cli in list(clients.values()):
                if not cli.handshake_done and (now - cli.connected_at) >= 2.0:
                    _drop_client(cli)
    finally:
        for cli in list(clients.values()):
            _drop_client(cli)
        sel.close()
        srv.close()
        if os.path.exists(args.sock):
            try:
                os.unlink(args.sock)
            except OSError:
                pass


if __name__ == "__main__":
    main()
