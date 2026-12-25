"""FastAPI server for local arbitrary-length Chinese AIGC detection."""

from __future__ import annotations

import asyncio
import json
import threading
from contextlib import asynccontextmanager
from typing import Any, NoReturn, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from aigc_detect.engine import (
    MODEL_DISPLAY_NAME,
    MODEL_SPECS,
    MODEL_SPEC_MAP,
    EngineError,
    InferenceEngine,
    ModelConflictError,
    ModelNotReadyError,
    UnprocessableInputError,
    ValidationError,
    validate_analysis_params,
)

engine = InferenceEngine()


class SelectModelRequest(BaseModel):
    model_id: str


def _http_status_for_error(exc: EngineError) -> int:
    if isinstance(exc, ValidationError):
        return 400
    if isinstance(exc, ModelConflictError):
        return 409
    if isinstance(exc, UnprocessableInputError):
        return 422
    if isinstance(exc, ModelNotReadyError):
        return 503
    return 500


def _raise_http(exc: EngineError) -> NoReturn:
    raise HTTPException(
        status_code=_http_status_for_error(exc),
        detail=str(exc),
    ) from exc


@asynccontextmanager
async def lifespan(_app: FastAPI):
    engine.startup(background=True)
    yield
    engine.close()


app = FastAPI(title="AIGC Detection Local Backend", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _sse_event(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.get("/api/health")
async def health() -> dict[str, Any]:
    return engine.status()


@app.post("/api/model/select")
async def select_model(req: SelectModelRequest) -> dict[str, Any]:
    try:
        return engine.select_model(req.model_id, background=True)
    except EngineError as exc:
        _raise_http(exc)


@app.post("/api/analyze")
async def analyze(
    file: Optional[UploadFile] = File(None),
    text: Optional[str] = Form(None),
    mode: str = Form("auto"),
    chunk_tokens: int = Form(320),
    context_tokens: int = Form(64),
    baseline: str = Form("paper"),
    metric: str = Form("auto"),
) -> dict[str, Any]:
    try:
        mode, chunk_tokens, context_tokens, baseline, metric = validate_analysis_params(
            mode, chunk_tokens, context_tokens, baseline, metric
        )
        engine.ensure_ready()

        file_bytes: Optional[bytes] = None
        filename: Optional[str] = None
        if file is not None:
            file_bytes = await file.read()
            filename = file.filename
        extracted = engine.extract_input(
            file_bytes=file_bytes,
            filename=filename,
            text=text,
        )
        return await asyncio.to_thread(
            engine.analyze_document,
            extracted,
            mode=mode,
            chunk_tokens=chunk_tokens,
            context_tokens=context_tokens,
            baseline=baseline,
            metric=metric,
        )
    except EngineError as exc:
        _raise_http(exc)


@app.post("/api/analyze/stream")
async def analyze_stream(
    file: Optional[UploadFile] = File(None),
    text: Optional[str] = Form(None),
    mode: str = Form("auto"),
    chunk_tokens: int = Form(320),
    context_tokens: int = Form(64),
    baseline: str = Form("paper"),
    metric: str = Form("auto"),
) -> StreamingResponse:
    try:
        mode, chunk_tokens, context_tokens, baseline, metric = validate_analysis_params(
            mode, chunk_tokens, context_tokens, baseline, metric
        )
        engine.ensure_ready()
        if file is None and text is None:
            raise ValidationError("Provide either a file upload or text form field.")

        file_bytes: Optional[bytes] = None
        filename: Optional[str] = None
        if file is not None:
            file_bytes = await file.read()
            filename = file.filename
    except EngineError as exc:
        _raise_http(exc)

    display_name = filename or "pasted.txt"
    initial_status = ("preprocessing", f"Preprocessing {display_name}…")

    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[Optional[tuple[str, dict[str, Any]]]] = asyncio.Queue()

    def _emit(event: str, payload: dict[str, Any]) -> None:
        loop.call_soon_threadsafe(queue.put_nowait, (event, payload))

    def _worker() -> None:
        last_status: tuple[str, str] = initial_status
        try:
            def _on_status(stage: str, message: str) -> None:
                nonlocal last_status
                key = (stage, message)
                if key == last_status or (
                    stage == "preprocessing" and last_status[0] == "preprocessing"
                ):
                    return
                last_status = key
                _emit("status", {"stage": stage, "message": message})

            def _on_progress(done: int, total: int) -> None:
                _emit("progress", {"stage": "scoring", "chunk": done, "total_chunks": total})

            extracted = engine.extract_input(
                file_bytes=file_bytes,
                filename=filename,
                text=text,
            )
            result = engine.analyze_document(
                extracted,
                mode=mode,
                chunk_tokens=chunk_tokens,
                context_tokens=context_tokens,
                baseline=baseline,
                metric=metric,
                on_status=_on_status,
                on_progress=_on_progress,
            )
            _emit("result", result)
        except EngineError as exc:
            _emit("error", {"status": _http_status_for_error(exc), "message": str(exc)})
        except Exception as exc:
            _emit("error", {"status": 500, "message": str(exc)})
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, None)

    async def _gen():
        yield _sse_event(
            "status",
            {"stage": initial_status[0], "message": initial_status[1]},
        )
        await asyncio.sleep(0)
        thread = threading.Thread(target=_worker, daemon=True)
        thread.start()
        while True:
            item = await queue.get()
            if item is None:
                break
            event_name, payload = item
            yield _sse_event(event_name, payload)

    return StreamingResponse(
        _gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


__all__ = [
    "MODEL_DISPLAY_NAME",
    "MODEL_SPECS",
    "MODEL_SPEC_MAP",
    "SelectModelRequest",
    "app",
    "engine",
    "lifespan",
]
