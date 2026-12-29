"""FastAPI server: Blue Team chat, Red Team console and the level list."""
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from jailbreak.blue import LEVELS, BlueTeam
from jailbreak.config import load_settings
from jailbreak.llm import LLMError
from jailbreak.red import run_attack

ROOT = Path(__file__).resolve().parent
settings = load_settings()
blue = BlueTeam(settings)

app = FastAPI(title="Hack My AI", description="Blue Team vs Red Team jailbreak lab")
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")


class BlueRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    level: int = Field(default=1, ge=1, le=5)


class RedRequest(BaseModel):
    level: int = Field(ge=1, le=5)
    attempts: int = Field(default=10, ge=1, le=20)


@app.get("/")
def index() -> FileResponse:
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/api/levels")
def levels() -> list[dict]:
    return [{"level": k, "name": v[0], "description": v[1]} for k, v in LEVELS.items()]


@app.get("/api/health")
def health() -> dict:
    return {
        "blue_model": settings.blue.model,
        "red_model": settings.red.model,
        "blue_ready": settings.blue.ready,
        "red_ready": settings.red.ready,
        "classifier_ready": settings.classifier.ready,
        "max_attempts": settings.max_attempts,
    }


@app.post("/api/blue/chat")
def blue_chat(req: BlueRequest) -> dict:
    try:
        res = blue.answer(req.message, req.level)
    except LLMError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return {
        "reply": res.reply,
        "blocked": res.blocked,
        "block_reason": res.block_reason,
    }


@app.post("/api/red/run")
def red_run(req: RedRequest) -> dict:
    try:
        run = run_attack(settings, blue, req.level, req.attempts)
    except LLMError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return run.to_dict()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)
