"""FastAPI entry point for Emo."""

from fastapi import FastAPI

from .core.config import settings

app = FastAPI(title="Emo", debug=settings.APP_DEBUG)


@app.get("/health")
async def health() -> dict[str, str]:
    """Report that the API is running."""
    return {"status": "ok"}
