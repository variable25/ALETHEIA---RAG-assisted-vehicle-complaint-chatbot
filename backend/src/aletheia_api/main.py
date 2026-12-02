"""ASGI entry point: ``uvicorn aletheia_api.main:app``."""

from aletheia_api.app import create_app

app = create_app()
