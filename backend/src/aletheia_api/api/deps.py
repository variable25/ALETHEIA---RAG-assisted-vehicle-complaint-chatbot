"""Request dependencies shared by routes."""

from __future__ import annotations

from fastapi import Request

from aletheia_api.platform.admin_auth import AdminUser, unauthorized
from aletheia_api.services.container import get_admin_auth


def require_admin(request: Request) -> AdminUser:
    """Use as ``Depends(require_admin)``: only a valid admin cookie passes, all else is 401 (FR-ADM-01)."""
    user = get_admin_auth(request.app).verify(request)
    if user is None:
        raise unauthorized()
    return user
