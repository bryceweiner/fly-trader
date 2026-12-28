"""Forward [::1]:PORT to 127.0.0.1:PORT for each port given (the local Solana validator listens on IPv4 only, but
browsers and Phantom's "Solana Localnet" often resolve localhost to ::1 first).

    python tools/ipv6_forward.py 8899 8900
"""
from __future__ import annotations

import asyncio
import sys

MAX_CONNS = 64
IDLE_TIMEOUT_S = 300.0


async def pipe(r: asyncio.StreamReader, w: asyncio.StreamWriter) -> None:
    try:
        while True:
            data = await asyncio.wait_for(r.read(65536), timeout=IDLE_TIMEOUT_S)
            if not data:
                break
            w.write(data)
            await asyncio.wait_for(w.drain(), timeout=IDLE_TIMEOUT_S)
    except (ConnectionError, OSError, asyncio.TimeoutError, asyncio.CancelledError):
        pass
    finally:
        w.close()
        try:
            await w.wait_closed()
        except (ConnectionError, OSError, asyncio.CancelledError):
            pass


def handler(port: int, sem: asyncio.Semaphore):
    async def handle(cr: asyncio.StreamReader, cw: asyncio.StreamWriter) -> None:
        if sem.locked():
            cw.close()
            try:
                await cw.wait_closed()
            except (ConnectionError, OSError):
                pass
            return
        async with sem:
            try:
                ur, uw = await asyncio.wait_for(asyncio.open_connection("127.0.0.1", port), timeout=5.0)
            except (OSError, asyncio.TimeoutError):
                cw.close()
                try:
                    await cw.wait_closed()
                except (ConnectionError, OSError):
                    pass
                return
            t1 = asyncio.create_task(pipe(cr, uw))
            t2 = asyncio.create_task(pipe(ur, cw))
            try:
                _, pending = await asyncio.wait({t1, t2}, return_when=asyncio.FIRST_COMPLETED)
                for task in pending:
                    task.cancel()
                if pending:
                    await asyncio.gather(*pending, return_exceptions=True)
            finally:
                for task in (t1, t2):
                    if not task.done():
                        task.cancel()
                await asyncio.gather(t1, t2, return_exceptions=True)
    return handle


def parse_ports(argv: list[str]) -> list[int]:
    if not argv:
        raise ValueError("usage: python tools/ipv6_forward.py <port> [port ...]")
    ports: list[int] = []
    for raw in argv:
        try:
            p = int(raw)
        except ValueError:
            raise ValueError(f"invalid port {raw!r}: must be an integer in 1..65535") from None
        if not 1 <= p <= 65535:
            raise ValueError(f"invalid port {p}: must be in 1..65535")
        ports.append(p)
    return ports


async def main(ports: list[int]) -> None:
    sem = asyncio.Semaphore(MAX_CONNS)
    servers = [await asyncio.start_server(handler(p, sem), "::1", p) for p in ports]
    await asyncio.gather(*(s.serve_forever() for s in servers))


if __name__ == "__main__":
    try:
        parsed = parse_ports(sys.argv[1:])
    except ValueError as e:
        print(str(e), file=sys.stderr)
        sys.exit(2)
    asyncio.run(main(parsed))
