from dataclasses import replace

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.agent import Agent
from app.logging_utils import configure_logging
from app.provider import ModelFallbackError, ModelFallbackProvider


logger = configure_logging()
load_dotenv()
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
    if not agent.provider.secondary.api_key:
        raise HTTPException(
            status_code=503,
            detail="Set GEMINI_API_KEY (or SECONDARY_MODEL_API_KEY) to run the fallback demo.",
        )
    demo_provider = ModelFallbackProvider(
        primary=replace(agent.provider.primary, name="invalid-model-to-demonstrate-fallback"),
        secondary=agent.provider.secondary,
    )
    try:
        content = demo_provider.complete([
            {"role": "user", "content": "Reply exactly: Gemini fallback succeeded."}
        ])
    except ModelFallbackError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return {
        "primary_model": "invalid-model-to-demonstrate-fallback",
        "secondary_model": demo_provider.last_used_model,
        "fallback_used": demo_provider.fallback_used,
        "answer": content,
    }
