import hashlib
import json
import os
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import onnxruntime as ort
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from preprocessing import softmax, validate_image


class PredictRequest(BaseModel):
    image: list[list[float]] = Field(description="28 x 28 grayscale image, normalized float32 values")


class PredictResponse(BaseModel):
    probabilities: list[float] = Field(description="Probability of each of the 10 classes")
    prediction: int
    label: str
    confidence: float


def load_model(path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def create_app(model_dir, log_path):
    model_dir, log_path = Path(model_dir), Path(log_path)
    info = json.loads((model_dir / "model_info.json").read_text(encoding="utf-8"))
    lock = threading.Lock()

    @asynccontextmanager
    async def lifespan(app):
        app.state.session = load_model(model_dir / "model.onnx")
        log_path.parent.mkdir(parents=True, exist_ok=True)
        yield

    app = FastAPI(title="Fashion-MNIST classifier", lifespan=lifespan)

    @app.middleware("http")
    async def log_request(request: Request, call_next):
        if request.url.path != "/predict":
            return await call_next(request)
        start = time.perf_counter()
        body = await request.body()
        request.state.result = {}
        response = await call_next(request)
        entry = {
            "time": datetime.now(timezone.utc).isoformat(),
            "input_hash": hashlib.sha256(body).hexdigest(),
            "status": response.status_code,
            "prediction": None,
            "confidence": None,
            **request.state.result,
            "latency_ms": round((time.perf_counter() - start) * 1000, 3),
        }
        with lock, open(log_path, "a", encoding="utf-8") as file:
            file.write(json.dumps(entry) + "\n")
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, error: RequestValidationError):
        first = error.errors()[0]
        place = ".".join(str(part) for part in first["loc"])
        return JSONResponse(status_code=400, content={"detail": f"{place}: {first['msg']}"})

    @app.get("/health")
    def health():
        return {"status": "ok", "model": info["name"]}

    @app.post("/predict", response_model=PredictResponse)
    def predict(data: PredictRequest, request: Request):
        try:
            image = validate_image(data.image, info["mean"], info["std"])
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error))
        start = time.perf_counter()
        logits = app.state.session.run(None, {"image": image[None, None]})[0][0]
        model_ms = (time.perf_counter() - start) * 1000
        probabilities = softmax(logits)
        prediction = int(probabilities.argmax())
        confidence = float(probabilities[prediction])
        request.state.result = {
            "prediction": prediction,
            "confidence": round(confidence, 4),
            "input_mean": round(float(image.mean()), 4),
            "model_ms": round(model_ms, 3),
        }
        return PredictResponse(
            probabilities=probabilities.tolist(), prediction=prediction,
            label=info["classes"][prediction], confidence=confidence,
        )

    return app


app = create_app("lab10/model", os.environ.get("REQUEST_LOG", "lab10/logs/requests.jsonl"))