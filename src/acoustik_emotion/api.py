"""HTTP-сервис: ограниченная параллельность, проверки готовности и WAV-инференс."""

import asyncio
import logging
import os
import time
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from starlette.concurrency import run_in_threadpool

from acoustik_emotion.audio import MAX_BYTES, AudioError
from acoustik_emotion.features import extract_waveform
from acoustik_emotion.predictor import Predictor

logger = logging.getLogger(__name__)


def create_app(model_dir=None, predictor=None, max_inflight=2):
    if max_inflight < 1:
        raise ValueError("max_inflight must be positive")

    @asynccontextmanager
    async def lifespan(app):
        app.state.predictor = predictor
        app.state.active = 0
        app.state.metrics = {"completed": 0, "invalid": 0, "failed": 0, "rejected": 0}
        if predictor is None:
            try:
                app.state.predictor = Predictor(
                    model_dir or os.environ.get("MODEL_DIR", "models/emotion")
                )
                # Компиляция pyin/numba до ready, чтобы отделить холодный старт от нагрузки.
                await run_in_threadpool(extract_waveform, np.zeros(16000, dtype=np.float32), 16000)
            except (OSError, ValueError, KeyError) as exc:
                app.state.predictor = None
                logger.error("Model unavailable: %s", type(exc).__name__)
        yield
        app.state.predictor = None

    app = FastAPI(title="Acoustic Stress & Emotion Monitor", version="0.2.0", lifespan=lifespan)

    @app.get("/healthz")
    def health():
        return {"status": "alive"}

    @app.get("/readyz")
    def ready():
        if app.state.predictor is None:
            raise HTTPException(503, "model_unavailable")
        return {"status": "ready", "model_version": app.state.predictor.version}

    @app.get("/metrics")
    def metrics():
        return {**app.state.metrics, "active": app.state.active, "capacity": max_inflight}

    @app.post(
        "/v1/predict",
        openapi_extra={
            "requestBody": {
                "required": True,
                "content": {"audio/wav": {"schema": {"type": "string", "format": "binary"}}},
            }
        },
    )
    async def predict(request: Request):
        if app.state.predictor is None:
            raise HTTPException(503, "model_unavailable")
        content_type = request.headers.get("content-type", "").split(";")[0]
        if content_type not in {"audio/wav", "audio/x-wav", "application/octet-stream"}:
            raise HTTPException(415, "wav_content_type_required")
        if app.state.active >= max_inflight:
            app.state.metrics["rejected"] += 1
            raise HTTPException(429, "capacity_exceeded", headers={"Retry-After": "1"})
        app.state.active += 1
        start = time.perf_counter()
        try:
            body = bytearray()
            async with asyncio.timeout(10):
                async for chunk in request.stream():
                    body.extend(chunk)
                    if len(body) > MAX_BYTES:
                        raise HTTPException(413, "body_too_large")
            result = await run_in_threadpool(app.state.predictor.predict_audio, bytes(body))
            result["processing_ms"] = round((time.perf_counter() - start) * 1000, 3)
            app.state.metrics["completed"] += 1
            return result
        except AudioError as exc:
            app.state.metrics["invalid"] += 1
            raise HTTPException(422, str(exc)) from exc
        except TimeoutError as exc:
            raise HTTPException(408, "upload_timeout") from exc
        except HTTPException:
            raise
        except Exception as exc:
            app.state.metrics["failed"] += 1
            logger.error("Inference failed: %s", type(exc).__name__)
            raise HTTPException(500, "inference_failed") from exc
        finally:
            app.state.active -= 1

    return app


app = create_app()
