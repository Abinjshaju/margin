"""The library and the permission come from the key, never from the request."""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from margin.engine import Engine
from margin.errors import Forbidden, Unauthorized
from margin.scope import Principal
from margin.storage import keys

_bearer = HTTPBearer(auto_error=False)
_REFUSED = "A valid API key is required"


def get_engine(request: Request) -> Engine:
    engine: Engine = request.app.state.engine
    return engine


async def require_reader(
    request: Request,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
) -> Principal:
    if credentials is None:
        raise Unauthorized(_REFUSED)
    principal = await keys.authenticate(get_engine(request).pool, credentials.credentials)
    if principal is None:
        raise Unauthorized(_REFUSED)
    return principal


async def require_writer(
    principal: Annotated[Principal, Depends(require_reader)],
) -> Principal:
    if not principal.can_write:
        raise Forbidden("This key can only read")
    return principal


Reader = Annotated[Principal, Depends(require_reader)]
Writer = Annotated[Principal, Depends(require_writer)]
CurrentEngine = Annotated[Engine, Depends(get_engine)]
