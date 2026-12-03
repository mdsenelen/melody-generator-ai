# Lets us write type hints that refer to classes defined later in the file.
from __future__ import annotations

# A helper for reading the request's headers.
from starlette.datastructures import Headers
# For sending a JSON answer.
from starlette.responses import JSONResponse
# Type names from Starlette (the toolkit under FastAPI).
from starlette.types import ASGIApp, Message, Receive, Scope, Send


# The error we raise when the body is too big.
class RequestBodyTooLarge(Exception):
    """Raised mid-stream when a request body exceeds the cap but arrived
    without a trustworthy Content-Length (chunked encoding, a stripped
    header, or a lying client). Caught by the exception handler registered
    in main.py -- see MaxBodySizeMiddleware below for why this has to be an
    exception rather than a response sent directly."""

    # Remember the biggest size we allow.
    def __init__(self, max_bytes: int):
        # Save it on the object.
        self.max_bytes = max_bytes


# Builds the "too big" answer (HTTP 413).
def _too_large_response(max_bytes: int) -> JSONResponse:
    # Send JSON with a 413 status.
    return JSONResponse(
        # The 413 status code, which means "payload too large".
        status_code=413,
        # The message, which shows the limit in megabytes.
        content={"detail": f"Request body exceeds the {max_bytes // (1024 * 1024)}MB upload limit"},
    )


# A guard that stops requests whose body is too big, before we read them into memory.
class MaxBodySizeMiddleware:
    """Rejects oversized request bodies before they're read into memory.

    Content-Length, when present, lets us reject with zero bytes read --
    the fast path FastAPI's `await file.read()` skips entirely today. A
    missing/understated Content-Length (chunked transfer, a stripped
    header, or a client that just lies) can't be caught that way, so the
    streaming fallback counts bytes as they arrive and raises once the
    running total crosses the cap -- still well short of the full body
    being materialized. The raise (rather than sending a response
    directly) is necessary there: by the time we're mid-stream, the
    downstream app already owns `send` and is mid-flight parsing the body,
    so this middleware can't hijack the response itself. Because this
    middleware is added outermost (app.add_middleware inserts at position
    0, ahead of CORSMiddleware/ExceptionMiddleware), the exception
    propagates up through routing/dependency-resolution -- which is what's
    actually calling `receive()` while parsing multipart data -- into
    ExceptionMiddleware, where the handler registered in main.py turns it
    into a clean response.
    """

    # Set up the guard.
    def __init__(self, app: ASGIApp, max_bytes: int):
        # The app that the guard protects.
        self.app = app
        # The biggest body size we allow, in bytes.
        self.max_bytes = max_bytes

    # Runs for every request.
    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        # If it isn't a normal web request (for example a websocket)...
        if scope["type"] != "http":
            # ...just pass it on.
            await self.app(scope, receive, send)
            # Stop here.
            return

        # Read the headers.
        headers = Headers(scope=scope)
        # The "content-length" header tells us the size the client says it will send.
        content_length = headers.get("content-length")
        # If it's there...
        if content_length is not None:
            # ...try to read it as a number.
            try:
                # Turn it into a number.
                declared_size = int(content_length)
            # If it isn't a number...
            except ValueError:
                # ...ignore it.
                declared_size = None
            # If the declared size is over the limit...
            if declared_size is not None and declared_size > self.max_bytes:
                # ...answer straight away with "too large". We haven't read the body at all.
                await _too_large_response(self.max_bytes)(scope, receive, send)
                # Stop here.
                return

        # Start counting the bytes we actually receive.
        total = 0

        # A wrapper around "receive" that counts the bytes as they come in.
        async def limited_receive() -> Message:
            # We will change "total" from inside this function.
            nonlocal total
            # Get the next piece of the request.
            message = await receive()
            # If it's a piece of the body...
            if message["type"] == "http.request":
                # ...add its size to the total.
                total += len(message.get("body", b""))
                # If the total is over the limit...
                if total > self.max_bytes:
                    # ...stop with an error. Another part of the app turns it into a 413 answer.
                    raise RequestBodyTooLarge(self.max_bytes)
            # Give the piece back unchanged.
            return message

        # Run the app, but with our counting wrapper.
        await self.app(scope, limited_receive, send)
