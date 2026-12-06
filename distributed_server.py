"""Coordinator server for the Multi-Device Distributed & 3D/WebXR N-Body Demo.

Uses only the Python standard library (asyncio + RFC 6455 WebSockets + HTTP)
so no external packages are required.
"""

import argparse
import asyncio
import base64
import hashlib
import json
import math
import mimetypes
import os
import random
import socket
import struct
import time
from typing import Dict, List, Optional, Tuple

WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
NODE_COLORS = [
    "#00e5ff",  # Cyan
    "#ff9100",  # Orange
    "#76ff03",  # Lime
    "#ff4081",  # Pink
    "#ffd740",  # Amber
    "#b388ff",  # Purple
    "#64ffda",  # Teal
    "#ff5252",  # Red
]

WEB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")


def get_local_ips() -> List[str]:
    ips = set()
    try:
        hostname = socket.gethostname()
        for info in socket.getaddrinfo(hostname, None, socket.AF_INET):
            ip = info[4][0]
            if not ip.startswith("127."):
                ips.add(ip)
    except OSError:
        pass
    if not ips:
        ips.add("127.0.0.1")
    return sorted(ips)


class WebSocketConn:
    """Minimal RFC 6455 WebSocket connection over asyncio StreamReader/StreamWriter."""

    def __init__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter, node_id: int):
        self.reader = reader
        self.writer = writer
        self.node_id = node_id
        self.device_label = f"Node {node_id}"
        self.color = NODE_COLORS[(node_id - 1) % len(NODE_COLORS)]
        self.last_compute_ms: float = 0.0
        self.last_count: int = 0
        self.closed = False
        self.pending_meta: Optional[dict] = None
        self._send_lock = asyncio.Lock()

    async def recv_message(self) -> Optional[Tuple[int, bytes]]:
        """Receive one complete WebSocket message (handles fragmentation and ping/pong)."""
        fragments: List[bytes] = []
        msg_opcode: Optional[int] = None

        while True:
            try:
                header = await self.reader.readexactly(2)
            except (asyncio.IncompleteReadError, ConnectionError, OSError):
                self.closed = True
                return None

            b1, b2 = header[0], header[1]
            fin = (b1 & 0x80) != 0
            opcode = b1 & 0x0F
            masked = (b2 & 0x80) != 0
            length = b2 & 0x7F

            if length == 126:
                ext = await self.reader.readexactly(2)
                length = struct.unpack("!H", ext)[0]
            elif length == 127:
                ext = await self.reader.readexactly(8)
                length = struct.unpack("!Q", ext)[0]

            mask_key = b""
            if masked:
                mask_key = await self.reader.readexactly(4)

            payload = await self.reader.readexactly(length) if length > 0 else b""
            if masked and length > 0:
                payload = bytes(b ^ mask_key[i % 4] for i, b in enumerate(payload))

            if opcode == 0x8:  # Close
                self.closed = True
                return None
            if opcode == 0x9:  # Ping -> Pong
                await self._send_frame(0xA, payload)
                continue
            if opcode == 0xA:  # Pong
                continue

            if opcode != 0x0:
                msg_opcode = opcode
            fragments.append(payload)

            if fin:
                return (msg_opcode or 0x1, b"".join(fragments))

    async def _send_frame(self, opcode: int, payload: bytes) -> None:
        if self.closed:
            return
        length = len(payload)
        header = bytearray()
        header.append(0x80 | opcode)
        if length < 126:
            header.append(length)
        elif length < 65536:
            header.append(126)
            header.extend(struct.pack("!H", length))
        else:
            header.append(127)
            header.extend(struct.pack("!Q", length))

        async with self._send_lock:
            try:
                self.writer.write(bytes(header) + payload)
                await self.writer.drain()
            except (ConnectionError, OSError):
                self.closed = True

    async def send_text(self, obj: dict) -> None:
        await self._send_frame(0x1, json.dumps(obj).encode("utf-8"))

    async def send_binary(self, data: bytes) -> None:
        await self._send_frame(0x2, data)

    def close(self) -> None:
        self.closed = True
        try:
            self.writer.close()
        except OSError:
            pass


class SimulationCoordinator:
    """Manages N-Body state, partitions work across connected devices, and tracks speedup."""

    def __init__(self, n: int = 2000, dt: float = 1.0, seed: int = 42):
        self.n = n
        self.dt = dt
        self.seed = seed
        self.step = 0
        self.running = False
        self.next_node_id = 1
        self.nodes: Dict[int, WebSocketConn] = {}

        self.baseline_ms: Optional[float] = None
        self._baseline_samples: List[float] = []
        self._one_node_steps: int = 0
        self.last_step_ms: float = 0.0
        self.last_step_k: int = 0
        self.step_history: List[float] = []

        self._step_lock = asyncio.Lock()
        self._step_futures: Dict[int, asyncio.Future] = {}
        self._state_changed = asyncio.Event()

        self.x: List[float] = []
        self.y: List[float] = []
        self.z: List[float] = []
        self.vx: List[float] = []
        self.vy: List[float] = []
        self.vz: List[float] = []
        self.mass: List[float] = []
        self.init_bodies(n, seed)

    def init_bodies(self, n: int, seed: int = 42) -> None:
        self.n = n
        self.seed = seed
        self.step = 0
        self.baseline_ms = None
        self._baseline_samples.clear()
        self._one_node_steps = 0
        self.last_step_ms = 0.0
        self.last_step_k = 0
        self.step_history.clear()

        rng = random.Random(seed)
        self.x = [0.0] * n
        self.y = [0.0] * n
        self.z = [0.0] * n
        self.vx = [0.0] * n
        self.vy = [0.0] * n
        self.vz = [0.0] * n
        self.mass = [0.0] * n

        # Initialize two colliding rotating star clusters (binary galaxy merger)
        g_const = 6.67430e-11
        half = n // 2
        cluster_mass = 2.5e24
        centers = [(-4.5e5, 0.0, 0.0, 0.0, 1.4e4, 0.0), (4.5e5, 0.0, 0.0, 0.0, -1.4e4, 0.0)]

        for i in range(n):
            c_idx = 0 if i < half else 1
            cx, cy, cz, cvx, cvy, cvz = centers[c_idx]
            local_i = i if i < half else i - half

            if local_i == 0:
                self.x[i], self.y[i], self.z[i] = cx, cy, cz
                self.vx[i], self.vy[i], self.vz[i] = cvx, cvy, cvz
                self.mass[i] = cluster_mass
            else:
                radius = rng.uniform(4.0e4, 3.8e5)
                theta = rng.uniform(0.0, 2.0 * math.pi)
                phi = rng.uniform(-0.22, 0.22)
                self.x[i] = cx + radius * math.cos(theta) * math.cos(phi)
                self.y[i] = cy + radius * math.sin(theta) * math.cos(phi)
                self.z[i] = cz + radius * math.sin(phi)

                v_orbit = math.sqrt((g_const * cluster_mass) / radius) * rng.uniform(0.9, 1.05)
                sign = 1.0 if c_idx == 0 else -1.0
                self.vx[i] = cvx - sign * v_orbit * math.sin(theta)
                self.vy[i] = cvy + sign * v_orbit * math.cos(theta)
                self.vz[i] = cvz + rng.uniform(-0.08, 0.08) * v_orbit
                self.mass[i] = rng.uniform(1.0e18, 1.0e20)

    def compute_partitions(self) -> List[Tuple[int, int, int]]:
        node_ids = sorted(self.nodes.keys())
        k = len(node_ids)
        if k == 0:
            return []
        base = self.n // k
        rem = self.n % k
        offset = 0
        parts = []
        for idx, nid in enumerate(node_ids):
            cnt = base + (1 if idx < rem else 0)
            parts.append((nid, offset, offset + cnt))
            offset += cnt
        return parts

    def get_metrics(self, parts: Optional[List[Tuple[int, int, int]]] = None) -> dict:
        if parts is None:
            parts = self.compute_partitions()
        k = len(parts)
        speedup = 1.0
        efficiency = 100.0
        if k == 1:
            speedup = 1.0
            efficiency = 100.0
        elif self.baseline_ms and self.last_step_ms > 0 and self.last_step_k == k:
            speedup = self.baseline_ms / self.last_step_ms
            efficiency = min(100.0, (speedup / k) * 100.0)

        node_list = []
        part_map = {nid: (s, e) for nid, s, e in parts}
        for nid in sorted(self.nodes.keys()):
            conn = self.nodes[nid]
            s, e = part_map.get(nid, (0, 0))
            node_list.append({
                "id": nid,
                "label": conn.device_label,
                "color": conn.color,
                "start": s,
                "end": e,
                "count": e - s,
                "compute_ms": round(conn.last_compute_ms, 2),
            })

        return {
            "n": self.n,
            "dt": self.dt,
            "step": self.step,
            "running": self.running,
            "node_count": k,
            "baseline_ms": round(self.baseline_ms, 2) if self.baseline_ms is not None else None,
            "step_ms": round(self.last_step_ms, 2),
            "speedup": round(speedup, 2),
            "efficiency": round(efficiency, 1),
            "history": [round(v, 2) for v in self.step_history[-40:]],
            "nodes": node_list,
        }

    def pack_state_for_slice(self, start: int, end: int) -> bytes:
        """Pack [x(N), y(N), z(N), mass(N), vx(slice), vy(slice), vz(slice)] as float32."""
        cnt = end - start
        fmt = f"<{4 * self.n + 3 * cnt}f"
        return struct.pack(
            fmt,
            *self.x,
            *self.y,
            *self.z,
            *self.mass,
            *self.vx[start:end],
            *self.vy[start:end],
            *self.vz[start:end],
        )

    async def broadcast_snapshot(self) -> None:
        parts = self.compute_partitions()
        metrics = self.get_metrics(parts)
        fmt = f"<{3 * self.n}f"
        pos_bytes = struct.pack(fmt, *self.x, *self.y, *self.z)
        for nid, conn in list(self.nodes.items()):
            await conn.send_text({
                "type": "snapshot",
                "your_id": nid,
                "metrics": metrics,
            })
            await conn.send_binary(pos_bytes)

    async def run_loop(self) -> None:
        while True:
            if not self.running or len(self.nodes) == 0:
                self._state_changed.clear()
                await self._state_changed.wait()
                continue

            async with self._step_lock:
                parts = self.compute_partitions()
                if not parts:
                    continue

                t0 = time.perf_counter()
                loop = asyncio.get_running_loop()
                self._step_futures.clear()

                metrics = self.get_metrics(parts)
                tasks = []
                for nid, start, end in parts:
                    conn = self.nodes.get(nid)
                    if not conn or conn.closed:
                        continue
                    fut = loop.create_future()
                    self._step_futures[nid] = fut
                    payload = self.pack_state_for_slice(start, end)
                    tasks.append(self._dispatch_node_step(conn, start, end, metrics, payload))

                if not tasks:
                    await asyncio.sleep(0.05)
                    continue

                await asyncio.gather(*tasks, return_exceptions=True)

                # Wait for all active nodes to return their slice (with timeout)
                try:
                    await asyncio.wait_for(
                        asyncio.gather(*self._step_futures.values(), return_exceptions=True),
                        timeout=30.0,
                    )
                except asyncio.TimeoutError:
                    pass

                # Apply returned slices if step completed cleanly
                all_ok = all(
                    f.done() and not f.cancelled() and f.exception() is None and f.result() is not None
                    for f in self._step_futures.values()
                )
                if all_ok and self._step_futures:
                    for nid, start, end in parts:
                        res = self._step_futures[nid].result()
                        cnt = end - start
                        if cnt > 0 and len(res) == 6 * cnt:
                            self.x[start:end] = res[0:cnt]
                            self.y[start:end] = res[cnt:2 * cnt]
                            self.z[start:end] = res[2 * cnt:3 * cnt]
                            self.vx[start:end] = res[3 * cnt:4 * cnt]
                            self.vy[start:end] = res[4 * cnt:5 * cnt]
                            self.vz[start:end] = res[5 * cnt:6 * cnt]

                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    self.last_step_ms = elapsed_ms
                    self.last_step_k = len(parts)
                    self.step += 1
                    self.step_history.append(elapsed_ms)
                    if len(parts) == 1 and self.baseline_ms is None:
                        self._one_node_steps += 1
                        # Skip first 2 JIT warm-up steps, then average next 3 steps
                        if self._one_node_steps >= 3:
                            self._baseline_samples.append(elapsed_ms)
                            if len(self._baseline_samples) >= 3:
                                self.baseline_ms = sum(self._baseline_samples) / len(self._baseline_samples)

            await asyncio.sleep(0.005)

    async def _dispatch_node_step(
        self, conn: WebSocketConn, start: int, end: int, metrics: dict, payload: bytes
    ) -> None:
        await conn.send_text({
            "type": "step",
            "your_id": conn.node_id,
            "step": self.step,
            "n": self.n,
            "start": start,
            "end": end,
            "dt": self.dt,
            "metrics": metrics,
        })
        await conn.send_binary(payload)


async def handle_client(
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
    coord: SimulationCoordinator,
) -> None:
    try:
        raw = await reader.readuntil(b"\r\n\r\n")
    except (asyncio.IncompleteReadError, asyncio.LimitOverrunError, ConnectionError, OSError):
        writer.close()
        return

    lines = raw.decode("latin-1").split("\r\n")
    request_line = lines[0].split(" ")
    if len(request_line) < 2:
        writer.close()
        return

    method, path = request_line[0], request_line[1].split("?")[0]
    headers = {}
    for line in lines[1:]:
        if ":" in line:
            k, v = line.split(":", 1)
            headers[k.strip().lower()] = v.strip()

    # WebSocket upgrade
    if headers.get("upgrade", "").lower() == "websocket" and "sec-websocket-key" in headers:
        key = headers["sec-websocket-key"]
        accept = base64.b64encode(hashlib.sha1((key + WS_GUID).encode("utf-8")).digest()).decode("ascii")
        resp = (
            "HTTP/1.1 101 Switching Protocols\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
        )
        writer.write(resp.encode("latin-1"))
        await writer.drain()

        nid = coord.next_node_id
        coord.next_node_id += 1
        conn = WebSocketConn(reader, writer, nid)
        coord.nodes[nid] = conn
        coord._state_changed.set()
        await coord.broadcast_snapshot()

        try:
            while not conn.closed:
                msg = await conn.recv_message()
                if msg is None:
                    break
                opcode, data = msg
                if opcode == 0x1:
                    obj = json.loads(data.decode("utf-8"))
                    mtype = obj.get("type")
                    if mtype == "register":
                        label = str(obj.get("device", "")).strip()
                        if label:
                            conn.device_label = f"Node {nid} ({label})"
                        await coord.broadcast_snapshot()
                    elif mtype == "control":
                        action = obj.get("action")
                        if action == "start":
                            coord.running = True
                            coord._state_changed.set()
                        elif action == "pause":
                            coord.running = False
                        elif action == "reset":
                            new_n = int(obj.get("n", coord.n))
                            new_dt = float(obj.get("dt", coord.dt))
                            coord.dt = max(0.01, new_dt)
                            coord.init_bodies(max(10, min(30000, new_n)), coord.seed)
                            await coord.broadcast_snapshot()
                        elif action == "set_n":
                            new_n = int(obj.get("n", coord.n))
                            coord.init_bodies(max(10, min(30000, new_n)), coord.seed)
                            await coord.broadcast_snapshot()
                        elif action == "clear_baseline":
                            coord.baseline_ms = None
                            coord._baseline_samples.clear()
                            coord._one_node_steps = 0
                            await coord.broadcast_snapshot()
                        await coord.broadcast_snapshot()
                    elif mtype == "step_done":
                        conn.pending_meta = obj
                        conn.last_compute_ms = float(obj.get("compute_ms", 0.0))
                elif opcode == 0x2 and conn.pending_meta is not None:
                    meta = conn.pending_meta
                    conn.pending_meta = None
                    step_num = meta.get("step")
                    if step_num == coord.step and nid in coord._step_futures:
                        fut = coord._step_futures[nid]
                        if not fut.done():
                            cnt = len(data) // 4
                            vals = struct.unpack(f"<{cnt}f", data)
                            fut.set_result(vals)
        finally:
            coord.nodes.pop(nid, None)
            if nid in coord._step_futures and not coord._step_futures[nid].done():
                coord._step_futures[nid].cancel()
            conn.close()
            await coord.broadcast_snapshot()
        return

    # Static HTTP serving from web/
    if method != "GET":
        writer.write(b"HTTP/1.1 405 Method Not Allowed\r\nContent-Length: 0\r\n\r\n")
        await writer.drain()
        writer.close()
        return

    rel = "index.html" if path == "/" else path.lstrip("/")
    safe_path = os.path.normpath(os.path.join(WEB_DIR, rel))
    if not safe_path.startswith(WEB_DIR) or not os.path.isfile(safe_path):
        writer.write(b"HTTP/1.1 404 Not Found\r\nContent-Length: 9\r\n\r\nNot Found")
        await writer.drain()
        writer.close()
        return

    with open(safe_path, "rb") as f:
        body = f.read()
    ctype, _ = mimetypes.guess_type(safe_path)
    ctype = ctype or "application/octet-stream"
    header = (
        "HTTP/1.1 200 OK\r\n"
        f"Content-Type: {ctype}; charset=utf-8\r\n"
        f"Content-Length: {len(body)}\r\n"
        "Cache-Control: no-store\r\n"
        "Connection: close\r\n\r\n"
    ).encode("latin-1")
    writer.write(header + body)
    await writer.drain()
    writer.close()


async def main_async(host: str, port: int, n: int, dt: float) -> None:
    coord = SimulationCoordinator(n=n, dt=dt)
    server = await asyncio.start_server(lambda r, w: handle_client(r, w, coord), host, port)

    print(f"Multi-Device Distributed N-Body Server running on port {port} (N={n}, dt={dt})")
    print(f"  Local URL : http://localhost:{port}")
    for ip in get_local_ips():
        print(f"  Wi-Fi URL : http://{ip}:{port}")
    print("Open the URL in multiple browser tabs or on phones/laptops on the same Wi-Fi.")

    asyncio.create_task(coord.run_loop())
    async with server:
        await server.serve_forever()


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-Device Distributed N-Body Coordinator")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Bind address")
    parser.add_argument("--port", type=int, default=8000, help="HTTP/WebSocket port")
    parser.add_argument("--bodies", type=int, default=2000, help="Initial number of bodies")
    parser.add_argument("--dt", type=float, default=1.0, help="Time step")
    args = parser.parse_args()

    try:
        asyncio.run(main_async(args.host, args.port, args.bodies, args.dt))
    except KeyboardInterrupt:
        print("\nServer stopped.")


if __name__ == "__main__":
    main()
