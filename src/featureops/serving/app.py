"""FastAPI application: versioned routes, strict validation, bounded requests.

Routes are synchronous ``def`` handlers, so FastAPI runs them in its bounded
thread pool and DuckDB/SQLite/scikit-learn work never blocks the event loop.
Binds to localhost by default. If ``auth_token`` is set, feature retrieval,
prediction and model metadata require ``Authorization: Bearer <token>``.
No route executes user SQL, accepts model uploads or exposes historical
retrieval.
"""

from __future__ import annotations

import datetime as dt
import hmac
import time
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel, ConfigDict, Field

from featureops import __version__
from featureops.errors import (
    ConflictError,
    FeatureOpsError,
    IncompatibleError,
    InvalidInputError,
    MissingEntityError,
    NotFoundError,
    StaleFeatureError,
    StoreUnavailableError,
)
from featureops.metrics import Metrics
from featureops.platform import Platform
from featureops.serving.predictor import PredictionService

MAX_BODY_BYTES = 64 * 1024
_STATUS = {
    InvalidInputError: 422,
    NotFoundError: 404,
    MissingEntityError: 404,
    StaleFeatureError: 409,
    IncompatibleError: 409,
    ConflictError: 409,
    StoreUnavailableError: 503,
}


class Entity(BaseModel):
    model_config = ConfigDict(extra="forbid")
    key: list[str | int] = Field(min_length=1, max_length=4)


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    entities: list[Entity] = Field(min_length=1, max_length=500)
    request_time: dt.datetime | None = None


class RetrieveRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    feature_set_version: str = Field(max_length=64)
    entities: list[Entity] = Field(min_length=1, max_length=500)
    generation_id: str | None = Field(default=None, max_length=64)


def create_app(
    platform: Platform, *, auth_token: str | None = None, metrics: Metrics | None = None
) -> FastAPI:
    metrics = metrics or Metrics()
    metrics.describe("featureops_http_requests_total", "counter", "HTTP requests by route/status")
    metrics.describe("featureops_http_request_seconds", "histogram", "HTTP latency (seconds)")
    metrics.describe("featureops_predictions_total", "counter", "Predictions served")
    service = PredictionService(platform, metrics)
    app = FastAPI(
        title="FeatureOps",
        version=__version__,
        description="Feature retrieval and prediction (synthetic demo data).",
    )
    app.state.service = service
    app.state.metrics = metrics

    def require_auth(authorization: str | None = Header(default=None)) -> None:
        if auth_token is None:
            return
        expected = f"Bearer {auth_token}"
        if authorization is None or not hmac.compare_digest(authorization, expected):
            raise HTTPException(status_code=401, detail="unauthorized")

    @app.middleware("http")
    async def bound_and_measure(request: Request, call_next: Any) -> Any:
        length = request.headers.get("content-length")
        if length is not None and (not length.isdigit() or int(length) > MAX_BODY_BYTES):
            return JSONResponse({"error": "payload_too_large"}, status_code=413)
        start = time.monotonic()
        response = await call_next(request)
        route = request.scope.get("route")
        path = getattr(route, "path", "unmatched")
        metrics.inc("featureops_http_requests_total", route=path, status=str(response.status_code))
        metrics.observe("featureops_http_request_seconds", time.monotonic() - start, route=path)
        return response

    @app.exception_handler(FeatureOpsError)
    def handle(_: Request, exc: FeatureOpsError) -> JSONResponse:
        status = next((s for cls, s in _STATUS.items() if isinstance(exc, cls)), 500)
        return JSONResponse(exc.to_dict(), status_code=status)

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz")
    def readyz() -> JSONResponse:
        ok, detail = service.readiness()
        return JSONResponse({"ready": ok, **detail}, status_code=200 if ok else 503)

    @app.get("/metrics", response_class=PlainTextResponse, dependencies=[Depends(require_auth)])
    def metrics_endpoint() -> str:
        return metrics.render()

    @app.get("/v1/feature-sets")
    def feature_sets() -> dict[str, Any]:
        return {
            "feature_sets": [
                {
                    "version_id": r.version_id,
                    "fingerprint": r.fingerprint,
                    "features": [{"name": f.name, "dtype": f.dtype} for f in r.definition.features],
                }
                for r in platform.features.list()
            ]
        }

    @app.get("/v1/model", dependencies=[Depends(require_auth)])
    def model() -> dict[str, Any]:
        return service.active_metadata()

    @app.post("/v1/features:retrieve", dependencies=[Depends(require_auth)])
    def retrieve(req: RetrieveRequest) -> dict[str, Any]:
        reg = platform.features.get(req.feature_set_version)
        fs = reg.definition
        entity = platform.snapshots.get_schema(fs.source, fs.source_schema_version).entity
        keys = [entity.encode(e.key) for e in req.entities]
        res = platform.online.get_features(
            keys,
            req.feature_set_version,
            req.generation_id,
            max_keys=platform.cfg.limits.max_request_entities,
        )
        return {
            "feature_set_version": req.feature_set_version,
            "generation_id": res.generation.generation_id,
            "as_of": res.generation.as_of,
            "records": [
                {"entity_key": r.entity_key, "status": r.status, "values": r.values}
                for r in res.records
            ],
        }

    @app.post("/v1/predict", dependencies=[Depends(require_auth)])
    def predict(req: PredictRequest) -> dict[str, Any]:
        resp = service.predict(
            [e.key for e in req.entities],
            req.request_time,
            max_entities=platform.cfg.limits.max_request_entities,
        )
        return resp.to_dict()

    return app
