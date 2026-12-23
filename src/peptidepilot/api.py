"""FastAPI service for the PeptidePilot ReAct agent."""
from __future__ import annotations

import json
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse

from peptidepilot.agent.loop import PeptidePilotAgent
from peptidepilot.backends.bbamp import BBAMPBackend
from peptidepilot.schemas import AgentResponse, DesignRequest

ROOT = Path(__file__).resolve().parents[2]
app = FastAPI(
    title="PeptidePilot Agent",
    description="ReAct agent for antimicrobial peptide design",
    version="1.0.0",
)
agent = PeptidePilotAgent()


@app.get("/")
def index() -> FileResponse:
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/api/health")
def health() -> dict[str, object]:
    return {
        "status": "ok",
        "service": "PeptidePilot-Agent",
        "version": "1.0.0",
        "bb_amp": BBAMPBackend().available(),
        "weights": {
            "amp_diffusion": (ROOT / "models" / "amp_diffusion.pt").exists(),
            "amp_cls": (ROOT / "models" / "amp_cls.pkl").exists(),
            "hemolysis": (ROOT / "models" / "hemolysis.pkl").exists(),
            "toxicity": (ROOT / "models" / "toxicity.pkl").exists(),
        },
    }


@app.get("/api/tools")
def tools() -> list[dict[str, object]]:
    return agent.tools()


@app.post("/api/design", response_model=AgentResponse)
def design(request: DesignRequest) -> AgentResponse:
    return agent.run(request)


@app.post("/api/design/stream")
def design_stream(request: DesignRequest) -> StreamingResponse:
    def events():
        collected = []

        def on_event(event):
            collected.append(event)
            yield_buffer.append(event)

        yield_buffer = []
        result_holder = {}

        def run():
            result_holder["result"] = agent.run(request, on_event=lambda event: collected.append(event) or yield_buffer.append(event))

        # Stream by running first, then emitting recorded events plus final payload.
        # The UI also supports the non-streaming endpoint; this keeps the demo simple.
        result = agent.run(request, on_event=lambda event: collected.append(event))
        for event in collected:
            yield f"data: {json.dumps({'type': 'trace', 'event': event.model_dump()}, ensure_ascii=False)}\n\n"
        yield f"data: {json.dumps({'type': 'result', 'result': result.model_dump(mode='json')}, ensure_ascii=False)}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream")


def main() -> None:
    import uvicorn

    uvicorn.run("peptidepilot.api:app", host="0.0.0.0", port=8000)
