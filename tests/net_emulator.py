"""A lossy UDP relay between the PC client and the mock robot: latency, jitter and packet loss in software.

    client --(send_port)--> relay.client_side --> robot (robot_port)
    client <--(recv_port)-- relay.robot_side  <-- robot

The relay rewrites nothing: the mock robot answers to the relay's ``robot_side`` port, which forwards to the
client's receive port.
"""

from __future__ import annotations

import heapq
import random
import socket
import threading
import time


class LossyRelay:
    def __init__(
        self,
        *,
        client_side_port: int,
        robot_side_port: int,
        robot_port: int,
        client_port: int,
        latency_ms: float = 0.0,
        jitter_ms: float = 0.0,
        loss: float = 0.0,
        seed: int = 0,
        host: str = "127.0.0.1",
    ) -> None:
        self.host = host
        self.latency, self.jitter, self.loss = latency_ms / 1e3, jitter_ms / 1e3, loss
        self.rng = random.Random(seed)
        self.dropped = self.forwarded = 0
        self._a = self._bind(client_side_port)  # from the client
        self._b = self._bind(robot_side_port)  # from the robot
        self._routes = {self._a: (self._b, (host, robot_port)), self._b: (self._a, (host, client_port))}
        self._queue: list[tuple[float, int, socket.socket, bytes, tuple[str, int]]] = []
        self._seq = 0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._threads = [
            threading.Thread(target=self._recv, args=(self._a,), daemon=True),
            threading.Thread(target=self._recv, args=(self._b,), daemon=True),
            threading.Thread(target=self._send, daemon=True),
        ]

    def _bind(self, port: int) -> socket.socket:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind((self.host, port))
        s.settimeout(0.01)
        return s

    def __enter__(self) -> LossyRelay:
        for t in self._threads:
            t.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        for t in self._threads:
            t.join(timeout=1.0)
        self._a.close()
        self._b.close()

    def _recv(self, sock: socket.socket) -> None:
        out_sock, dest = self._routes[sock]
        while not self._stop.is_set():
            try:
                data, _ = sock.recvfrom(65536)
            except (TimeoutError, OSError):
                continue
            with self._lock:
                if self.rng.random() < self.loss:
                    self.dropped += 1
                    continue
                delay = max(0.0, self.latency + self.rng.uniform(-self.jitter, self.jitter))
                self._seq += 1
                heapq.heappush(self._queue, (time.monotonic() + delay, self._seq, out_sock, data, dest))

    def _send(self) -> None:
        while not self._stop.is_set():
            with self._lock:
                due = self._queue and self._queue[0][0] <= time.monotonic()
                item = heapq.heappop(self._queue) if due else None
            if item is None:
                time.sleep(0.0005)
                continue
            _, _, sock, data, dest = item
            try:
                sock.sendto(data, dest)
                self.forwarded += 1
            except OSError:
                pass
