from fastapi import FastAPI
from pydantic import BaseModel, Field

from app.agent import Agent
from app.logging_utils import configure_logging
from app.provider import ModelFallbackError


logger = configure_logging()
app = FastAPI(title="Nodi Bank Customer Support Agent")
agent = Agent()


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    session_id: str = Field(default="cli", min_length=1, max_length=128)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chat")
def chat(request: ChatRequest):
    logger.info("chat request session=%s message=%s", request.session_id, request.message)
    response = agent.chat(request.session_id, request.message)
    logger.info(
        "chat response session=%s type=%s language=%s",
        request.session_id,
        response["type"],
        response["language"],
    )
    return response


@app.post("/fallback-demo")
def fallback_demo():
    primary = agent.provider.primary
    secondary = agent.provider.secondary
    primary.api_key = ""
    secondary.api_key = ""
    try:
        agent.provider.complete([{"role": "user", "content": "health check"}])
    except ModelFallbackError as exc:
        return {
            "primary_attempted": True,
            "secondary_attempted": True,
            "result": "fallback_was_exercised",
            "error": str(exc),
        }
