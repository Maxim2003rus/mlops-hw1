import asyncio
import socket

import uvicorn
from uvicorn.protocols.http.h11_impl import H11Protocol


class Http(H11Protocol):
    def connection_made(self, transport: asyncio.BaseTransport) -> None:
        assert isinstance(transport, asyncio.Transport)
        # Send short JSON bodies immediately after the response headers.
        sock = transport.get_extra_info("socket")
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        super().connection_made(transport)


if __name__ == "__main__":
    uvicorn.run(
        "server:app",
        host="0.0.0.0",
        port=8080,
        workers=4,
        http=Http,
        ws="none",
        lifespan="off",
        access_log=False,
    )
