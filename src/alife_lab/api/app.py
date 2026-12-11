"""FastAPI application: REST + WebSocket + built Web GUI delivery."""

from __future__ import annotations

import asyncio
import contextlib
import html
import json
import re
import struct
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, Any, Literal

from fastapi import FastAPI, Header, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.concurrency import run_in_threadpool

from alife_lab import __version__
from alife_lab.api.security import AccessPolicy, BodyTooLarge, SecurityMiddleware
from alife_lab.connectome.query import (
    get_connectome_geometry,
    get_connectome_meta,
    search_connectome_cells,
)
from alife_lab.connectome.registry import DatasetError
from alife_lab.core.hashing import sha256_json
from alife_lab.core.spec import ExperimentSpec
from alife_lab.core.states import RunState
from alife_lab.core.sweep import SweepSpec
from alife_lab.execution.executors import Executor
from alife_lab.execution.probe import probe_system
from alife_lab.service.controller import Controller, ControllerError, NotFound, Subscriber
from alife_lab.service.research_tools import (
    ResearchJobManager,
    list_backups,
    list_connectome_datasets,
    list_research_tools,
    run_create_backup,
    run_test_restore_backup,
    run_verify_backup,
    summarize_connectome_dataset,
    verify_connectome_dataset,
)
from alife_lab.service.settings import Settings
from alife_lab.service.sweeps import deep_merge
from alife_lab.storage.backup import BackupError
from alife_lab.substrates import get_manifest, has_substrate, list_substrates
from alife_lab.substrates.bff.adapter import parse_program
from alife_lab.substrates.bff.trace import trace_scalar, trace_summary

API = "/api/v1"
_IDEMPOTENCY_RE = re.compile(r"^[A-Za-z0-9_\-]{8,128}$")


def envelope(data: Any) -> dict[str, Any]:
    return {"api_version": "v1", "server_version": __version__, "data": data}


# --------------------------------------------------------------------------- #
# Request models
# --------------------------------------------------------------------------- #


class _Req(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CreateExperimentRequest(_Req):
    preset_id: str | None = None
    spec: dict[str, Any] | None = None
    overrides: dict[str, Any] | None = None
    profile_id: str = "local_interactive"
    ticks_per_second: float | None = None
    auto_start: bool = False
    start_paused: bool = False


class ValidateRequest(_Req):
    preset_id: str | None = None
    spec: dict[str, Any] | None = None
    overrides: dict[str, Any] | None = None
    profile_id: str = "local_interactive"


class ControlRequest(_Req):
    command_id: str | None = None
    expected_revision: int | None = None
    requested_clock: int | None = None


class StepRequest(ControlRequest):
    count: Annotated[int, Field(ge=1, le=10_000)] = 1


class SpeedRequest(ControlRequest):
    ticks_per_second: Annotated[float, Field(ge=0, le=10_000)]


class InterventionRequest(ControlRequest):
    # Validated against the substrate's declared intervention_types by the controller.
    kind: Annotated[str, Field(pattern=r"^[a-z_]{1,32}$")]
    payload: dict[str, Any]


class InterventionSpec(_Req):
    kind: Annotated[str, Field(pattern=r"^[a-z_]{1,32}$")]
    payload: dict[str, Any]


class ForkRequest(_Req):
    checkpoint_id: str = "latest"
    # Alternative to checkpoint_id: fork at an arbitrary tick via deterministic replay.
    tick: Annotated[int, Field(ge=0)] | None = None
    label: Annotated[str, Field(min_length=1, max_length=120)] | None = None
    spec_overrides: dict[str, Any] | None = None
    intervention: InterventionSpec | None = None
    profile_id: str | None = None
    ticks_per_second: Annotated[float, Field(ge=0, le=10_000)] | None = None
    auto_start: bool = False
    start_paused: bool = True


class PairedForkRequest(_Req):
    checkpoint_id: str = "now"
    treatment_intervention: InterventionSpec | None = None
    name: Annotated[str, Field(min_length=1, max_length=200)] | None = None
    ticks_per_second: Annotated[float, Field(ge=0, le=10_000)] | None = None
    start: bool = True
    start_paused: bool = True


class ComparisonRequest(_Req):
    run_ids: Annotated[list[str], Field(min_length=2, max_length=4)]
    name: Annotated[str, Field(min_length=1, max_length=200)] = "manual comparison"


class DiscoveryRequest(_Req):
    run_id: str = Field(pattern=r"^run_[0-9a-f]{16}$")
    candidate: int = Field(default=0, ge=0)
    tick: int | None = Field(default=None, ge=0)
    claim_kind: Literal[
        "moving_localized",
        "faster_than_base",
        "clip_prompt_specific",
        "cumulative_culture",
    ] = "moving_localized"
    title: str = Field(default="", max_length=200)


class GalleryRequest(_Req):
    run_id: str = Field(pattern=r"^run_[0-9a-f]{16}$")
    tick: int = Field(ge=0)
    title: str = Field(default="", max_length=200)
    note: str = Field(default="", max_length=2000)
    png_base64: str = Field(min_length=10, max_length=3_000_000)


class DiscoveryReviewRequest(_Req):
    status: Literal["new", "triaged"] | None = None
    note: str | None = Field(default=None, max_length=2000)


class ResearchCampaignRequest(_Req):
    template_id: str | None = None
    title: str | None = Field(default=None, max_length=200)
    treatment_preset_id: str | None = None
    control_preset_id: str | None = None
    primary_metric: str | None = None
    secondary_metrics: list[str] | None = None
    expected_direction: Literal["greater", "less", "two_sided"] | None = None
    intervention_kind: str | None = None
    intervention_payload: dict[str, Any] | None = None
    seeds: list[int] | None = None
    horizon_ticks: int | None = None
    max_walltime_seconds: float | None = None
    max_runs: int | None = None
    include_causal_intervention: bool | None = None
    source_run_id: str | None = None
    source_checkpoint_id: str | None = None
    base_spec_override: dict[str, Any] | None = None


class InvestigateAlertRequest(_Req):
    seeds: list[int] | None = None
    horizon_ticks: int | None = None


class RestoreRequest(_Req):
    checkpoint_id: str = "latest"
    start_paused: bool = True


class BFFAssayRequest(_Req):
    program: str | None = Field(default=None, max_length=256)
    encoding: Literal["text", "hex"] = "hex"
    run_id: str | None = Field(default=None, pattern=r"^run_[0-9a-f]{16}$")
    index: int | None = Field(default=None, ge=0)
    tick: int | None = Field(default=None, ge=0)
    params: dict[str, Any] = Field(default_factory=dict)


class BFFTraceRequest(_Req):
    program_a: str = Field(max_length=256)
    program_b: str = Field(max_length=256)
    encoding: Literal["text", "hex"] = "text"
    variant: Literal["bff_noheads", "bff"] = "bff_noheads"
    step_limit: int = Field(default=8192, ge=0, le=8192)


_ALLOWED_OVERRIDE_KEYS = {
    "soup",
    "target",
    "pad",
    "name",
    "seed",
    "mode",
    "world",
    "initialization",
    "runner",
    "dynamics",
    "observations",
    "space",
    "qd",
    "asal",
    "dataset_id",
    "subcircuit_id",
    "wiring",
    "stimuli",
    "silenced_ports",
    "silenced_cell_types",
    "plasticity",
    "mechanisms",
    "observation",
    "arena",
    "num_flies",
    "initial_population",
    "max_population",
    "female_dataset_id",
}


def _resolve_spec(
    controller: Controller,
    preset_id: str | None,
    spec: dict[str, Any] | None,
    overrides: dict[str, Any] | None,
) -> ExperimentSpec:
    if (preset_id is None) == (spec is None):
        raise ControllerError("provide exactly one of preset_id or spec")
    if spec is not None:
        base = spec
    else:
        assert preset_id is not None
        preset = controller.presets.get(preset_id)
        if preset is None:
            raise ControllerError(f"unknown preset {preset_id!r}", "not_found")
        base = preset.spec.model_dump(mode="json")
    if overrides:
        unknown = set(overrides) - _ALLOWED_OVERRIDE_KEYS
        if unknown:
            raise ControllerError(f"unsupported override keys: {sorted(unknown)}")
        merged = json.loads(json.dumps(base))
        merged["experiment"] = deep_merge(merged["experiment"], overrides)
        base = merged
    try:
        return ExperimentSpec.model_validate(base)
    except ValidationError as exc:
        raise ControllerError(_format_validation(exc), "invalid_spec") from exc


def _format_validation(exc: ValidationError) -> str:
    parts = []
    for err in exc.errors()[:10]:
        loc = ".".join(str(p) for p in err["loc"])
        parts.append(f"{loc}: {err['msg']}")
    return "; ".join(parts)


# --------------------------------------------------------------------------- #
# Application factory
# --------------------------------------------------------------------------- #


class ResearchJobRequest(_Req):
    tool_id: Annotated[str, Field(min_length=1, max_length=64)]
    params: dict[str, Any] = Field(default_factory=dict)


def create_app(
    settings: Settings,
    executor: Executor,
    token: str,
    port: int,
    extra_hosts: tuple[str, ...] = (),
) -> FastAPI:
    holder: dict[str, Controller] = {}
    research_jobs = ResearchJobManager(settings)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        controller = Controller(settings, executor)
        await controller.start()
        holder["c"] = controller
        try:
            yield
        finally:
            research_jobs.shutdown()
            await controller.shutdown()

    app = FastAPI(
        title="ALife Lab",
        version=__version__,
        lifespan=lifespan,
        docs_url=f"{API}/docs",
        openapi_url=f"{API}/openapi.json",
        redoc_url=None,
    )
    policy = AccessPolicy(token, port, extra_hosts)

    def ctl() -> Controller:
        return holder["c"]

    @app.exception_handler(ControllerError)
    async def _controller_error(_: Request, exc: ControllerError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"api_version": "v1", "error": {"code": exc.code, "message": str(exc)}},
        )

    @app.exception_handler(RequestValidationError)
    async def _validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        errors = [{"loc": [str(p) for p in e["loc"]], "msg": e["msg"]} for e in exc.errors()[:20]]
        return JSONResponse(
            status_code=422,
            content={
                "api_version": "v1",
                "error": {
                    "code": "invalid_request",
                    "message": "request validation failed",
                    "details": errors,
                },
            },
        )

    @app.exception_handler(BodyTooLarge)
    async def _too_large(_: Request, __: BodyTooLarge) -> JSONResponse:
        return JSONResponse(
            status_code=413,
            content={
                "api_version": "v1",
                "error": {"code": "body_too_large", "message": "Request body too large"},
            },
        )

    # ------------------------------------------------------------- system

    @app.get(f"{API}/health")
    async def health() -> dict[str, Any]:
        return envelope({"status": "ok"})

    @app.get(f"{API}/system/capabilities")
    async def capabilities() -> dict[str, Any]:
        return envelope(ctl().system_info())

    @app.get(f"{API}/system/resources")
    async def resources() -> dict[str, Any]:
        info = await run_in_threadpool(probe_system, settings.runs_root, settings.frontend_dist)
        return envelope(info)

    @app.get(f"{API}/compute-targets")
    async def compute_targets() -> dict[str, Any]:
        target = ctl().target.to_json()
        planned = [
            {"target_id": role, "status": "not_implemented", "roles": [role]}
            for role in ("remote_compute", "multi_gpu", "cluster_batch")
        ]
        return envelope({"targets": [{**target, "status": "ready"}], "planned": planned})

    @app.get(f"{API}/execution-profiles")
    async def execution_profiles() -> dict[str, Any]:
        out = []
        for pid, profile in ctl().profiles.items():
            selector = profile.execution.target_selector
            implemented = selector.role in ("cpu_dev", "local_interactive")
            out.append(
                {
                    "id": pid,
                    "role": selector.role,
                    "implemented": implemented,
                    "profile_hash": profile.digest(),
                    "profile": profile.model_dump(mode="json"),
                }
            )
        return envelope(out)

    # ------------------------------------------------------------- catalog

    @app.get(f"{API}/substrates")
    async def substrates() -> dict[str, Any]:
        return envelope([_manifest_json(m) for m in list_substrates()])

    @app.get(f"{API}/substrates/{{slug}}/schema")
    async def substrate_schema(slug: str) -> dict[str, Any]:
        if not has_substrate(slug):
            raise ControllerError(f"unknown substrate {slug!r}", "not_found")
        return envelope(
            {
                "substrate": slug,
                "experiment_spec_schema": ExperimentSpec.model_json_schema(),
                "manifest": _manifest_json(get_manifest(slug)),
            }
        )

    @app.get(f"{API}/presets")
    async def presets() -> dict[str, Any]:
        return envelope([p.to_json() for p in ctl().presets.values()])

    # ------------------------------------------------------------- experiments

    @app.post(f"{API}/experiments/validate")
    async def validate(body: ValidateRequest) -> dict[str, Any]:
        spec = _resolve_spec(ctl(), body.preset_id, body.spec, body.overrides)
        profile, report = ctl().validate(spec, body.profile_id)
        return envelope(
            {
                "report": report.to_json(),
                "spec": spec.model_dump(mode="json"),
                "spec_hash": spec.digest(),
                "profile_hash": profile.digest(),
            }
        )

    @app.post(f"{API}/experiments", status_code=201)
    async def create_experiment(
        body: CreateExperimentRequest,
        idempotency_key: Annotated[str | None, Header()] = None,
    ) -> dict[str, Any]:
        c = ctl()
        request_hash = sha256_json(body.model_dump(mode="json"))
        if idempotency_key is not None:
            if not _IDEMPOTENCY_RE.match(idempotency_key):
                raise ControllerError("invalid Idempotency-Key")
            previous = c.idempotency_lookup(idempotency_key, "create_experiment", request_hash)
            if previous is not None:
                return envelope({**c.run_summary(previous["run_id"]), "idempotent_replay": True})
        spec = _resolve_spec(c, body.preset_id, body.spec, body.overrides)
        summary = c.create_run(
            spec, body.profile_id, body.ticks_per_second, author="browser_or_api"
        )
        if idempotency_key is not None:
            c.idempotency_store(
                idempotency_key, "create_experiment", request_hash, {"run_id": summary["id"]}
            )
        if body.auto_start:
            summary = await c.start_run(summary["id"], start_paused=body.start_paused)
        return envelope(summary)

    @app.get(f"{API}/experiments")
    async def list_experiments(
        status: Annotated[str | None, Query()] = None,
        limit: Annotated[int, Query(ge=1, le=1000)] = 200,
    ) -> dict[str, Any]:
        if status is not None and status not in {s.value for s in RunState}:
            raise ControllerError(f"unknown status {status!r}")
        return envelope(ctl().list_runs(status, limit))

    @app.get(f"{API}/experiments/{{run_id}}")
    async def get_experiment(run_id: str) -> dict[str, Any]:
        return envelope(ctl().run_summary(run_id))

    @app.post(f"{API}/experiments/{{run_id}}/start")
    async def start(run_id: str, start_paused: bool = False) -> dict[str, Any]:
        return envelope(await ctl().start_run(run_id, start_paused=start_paused))

    async def _control(
        run_id: str, kind: str, body: ControlRequest, payload: dict[str, Any]
    ) -> dict[str, Any]:
        result = await ctl().control(
            run_id,
            kind,
            payload,
            command_id=body.command_id,
            expected_revision=body.expected_revision,
            requested_clock=body.requested_clock,
            author="browser_or_api",
        )
        return envelope({**result, "run": ctl().run_summary(run_id)})

    @app.post(f"{API}/experiments/{{run_id}}/pause")
    async def pause(run_id: str, body: ControlRequest | None = None) -> dict[str, Any]:
        return await _control(run_id, "pause", body or ControlRequest(), {})

    @app.post(f"{API}/experiments/{{run_id}}/resume")
    async def resume(run_id: str, body: ControlRequest | None = None) -> dict[str, Any]:
        return await _control(run_id, "play", body or ControlRequest(), {})

    @app.post(f"{API}/experiments/{{run_id}}/step")
    async def step(run_id: str, body: StepRequest | None = None) -> dict[str, Any]:
        body = body or StepRequest()
        return await _control(run_id, "step", body, {"count": body.count})

    @app.post(f"{API}/experiments/{{run_id}}/speed")
    async def speed(run_id: str, body: SpeedRequest) -> dict[str, Any]:
        return await _control(
            run_id, "set_speed", body, {"ticks_per_second": body.ticks_per_second}
        )

    @app.post(f"{API}/experiments/{{run_id}}/interventions")
    async def intervene(run_id: str, body: InterventionRequest) -> dict[str, Any]:
        return await _control(
            run_id, "intervene", body, {"kind": body.kind, "payload": body.payload}
        )

    @app.get(f"{API}/experiments/{{run_id}}/interventions")
    async def interventions(run_id: str) -> dict[str, Any]:
        return envelope(ctl().list_interventions(run_id))

    @app.post(f"{API}/experiments/{{run_id}}/checkpoints")
    async def checkpoint(run_id: str, body: ControlRequest | None = None) -> dict[str, Any]:
        return await _control(run_id, "checkpoint", body or ControlRequest(), {})

    @app.get(f"{API}/experiments/{{run_id}}/checkpoints")
    async def checkpoints(run_id: str) -> dict[str, Any]:
        return envelope(ctl().list_checkpoints(run_id))

    @app.get(f"{API}/experiments/{{run_id}}/checkpoints/{{checkpoint_id}}/frame")
    async def checkpoint_frame(run_id: str, checkpoint_id: str) -> Response:
        header, data = await run_in_threadpool(ctl().checkpoint_frame, run_id, checkpoint_id)
        return Response(content=_pack_frame(header, data), media_type="application/octet-stream")

    @app.post(f"{API}/experiments/{{run_id}}/restore")
    async def restore(run_id: str, body: RestoreRequest | None = None) -> dict[str, Any]:
        body = body or RestoreRequest()
        return envelope(await ctl().restore_run(run_id, body.checkpoint_id, body.start_paused))

    @app.post(f"{API}/experiments/{{run_id}}/fork", status_code=201)
    async def fork(
        run_id: str,
        body: ForkRequest,
        idempotency_key: Annotated[str | None, Header()] = None,
    ) -> dict[str, Any]:
        c = ctl()
        request_hash = sha256_json({"run": run_id, **body.model_dump(mode="json")})
        if idempotency_key is not None:
            if not _IDEMPOTENCY_RE.match(idempotency_key):
                raise ControllerError("invalid Idempotency-Key")
            previous = c.idempotency_lookup(idempotency_key, "fork", request_hash)
            if previous is not None:
                return envelope({**c.run_summary(previous["run_id"]), "idempotent_replay": True})
        intervention = body.intervention.model_dump() if body.intervention else None
        if body.tick is not None:
            if body.checkpoint_id != "latest" or body.spec_overrides or body.profile_id:
                raise ControllerError(
                    "tick forks cannot be combined with checkpoint_id, spec_overrides or profile_id"
                )
            child = await c.fork_at_tick(
                run_id,
                body.tick,
                label=body.label,
                intervention=intervention,
                ticks_per_second=body.ticks_per_second,
                author="browser_or_api",
            )
        else:
            child = c.fork_run(
                run_id,
                body.checkpoint_id,
                label=body.label,
                spec_overrides=body.spec_overrides,
                intervention=intervention,
                profile_id=body.profile_id,
                ticks_per_second=body.ticks_per_second,
                author="browser_or_api",
            )
        if idempotency_key is not None:
            c.idempotency_store(idempotency_key, "fork", request_hash, {"run_id": child["id"]})
        if body.auto_start:
            child = await c.start_run(child["id"], start_paused=body.start_paused)
        return envelope(child)

    @app.post(f"{API}/experiments/{{run_id}}/paired-fork", status_code=201)
    async def paired_fork(
        run_id: str,
        body: PairedForkRequest,
        idempotency_key: Annotated[str | None, Header()] = None,
    ) -> dict[str, Any]:
        c = ctl()
        request_hash = sha256_json({"run": run_id, **body.model_dump(mode="json")})
        if idempotency_key is not None:
            if not _IDEMPOTENCY_RE.match(idempotency_key):
                raise ControllerError("invalid Idempotency-Key")
            previous = c.idempotency_lookup(idempotency_key, "paired_fork", request_hash)
            if previous is not None:
                return envelope(
                    {**c.comparison_summary(previous["comparison_id"]), "idempotent_replay": True}
                )
        result = await c.paired_fork(
            run_id,
            body.checkpoint_id,
            treatment_intervention=(
                body.treatment_intervention.model_dump() if body.treatment_intervention else None
            ),
            name=body.name,
            ticks_per_second=body.ticks_per_second,
            start=body.start,
            start_paused=body.start_paused,
            author="browser_or_api",
        )
        if idempotency_key is not None:
            c.idempotency_store(
                idempotency_key, "paired_fork", request_hash, {"comparison_id": result["id"]}
            )
        return envelope(result)

    @app.get(f"{API}/experiments/{{run_id}}/inspect")
    async def inspect(
        run_id: str,
        x: Annotated[float, Query()] = 0.0,
        y: Annotated[float, Query()] = 0.0,
        radius: Annotated[float, Query(ge=0, le=1000)] = 2,
        tick: Annotated[int | None, Query(ge=0)] = None,
        mode: Annotated[Literal["summary", "trace_self", "trace_next_epoch"], Query()] = "summary",
        candidate: Annotated[int | None, Query(ge=0)] = None,
        scene: Annotated[bool, Query()] = False,
        cell_index: Annotated[int | None, Query(ge=0)] = None,
        port: Annotated[str | None, Query(max_length=64)] = None,
        view: Annotated[str | None, Query(max_length=32)] = None,
    ) -> dict[str, Any]:
        query: dict[str, Any] = {"x": x, "y": y, "radius": radius}
        if mode != "summary":
            query["mode"] = mode
        if candidate is not None:  # search runs: look a candidate up by archive index
            query["candidate"] = candidate
        if scene:  # creature runs: static scene data (terrain) for the 3D view
            query["scene"] = True
        if cell_index is not None:
            query["cell_index"] = cell_index
        if port is not None:
            query["port"] = port
        if view is not None:
            query["view"] = view
        return envelope(await ctl().inspect(run_id, query, tick))

    # ------------------------------------------------------------- connectome

    @app.get(f"{API}/connectome/datasets")
    async def connectome_datasets() -> dict[str, Any]:
        data = await run_in_threadpool(list_connectome_datasets, settings.resolved_datasets_dir)
        return envelope(data)

    @app.post(f"{API}/connectome/datasets/{{dataset_id}}/verify")
    async def connectome_dataset_verify(dataset_id: str) -> dict[str, Any]:
        try:
            data = await run_in_threadpool(
                verify_connectome_dataset, dataset_id, settings.resolved_datasets_dir
            )
        except DatasetError as exc:
            raise ControllerError(str(exc), "dataset_error") from exc
        return envelope(data)

    @app.get(f"{API}/connectome/datasets/{{dataset_id}}/summary")
    async def connectome_dataset_summary(dataset_id: str) -> dict[str, Any]:
        try:
            data = await run_in_threadpool(
                summarize_connectome_dataset, dataset_id, settings.resolved_datasets_dir
            )
        except DatasetError as exc:
            raise NotFound(str(exc)) from exc
        return envelope(data)

    @app.post(f"{API}/connectome/datasets/{{dataset_id}}/fetch", status_code=202)
    async def connectome_dataset_fetch(dataset_id: str) -> dict[str, Any]:
        try:
            job = research_jobs.submit_dataset_fetch(dataset_id)
        except DatasetError as exc:
            raise NotFound(str(exc)) from exc
        except RuntimeError as exc:
            raise ControllerError(str(exc), "busy") from exc
        return envelope(job)

    @app.get(f"{API}/connectome/{{dataset_id}}/meta")
    async def connectome_meta(dataset_id: str) -> dict[str, Any]:
        try:
            data = await run_in_threadpool(
                get_connectome_meta, dataset_id, settings.resolved_datasets_dir
            )
        except DatasetError as exc:
            raise NotFound(str(exc)) from exc
        return envelope(data)

    @app.get(f"{API}/connectome/{{dataset_id}}/cells")
    async def connectome_cells(
        dataset_id: str,
        q: Annotated[str, Query(max_length=128)] = "",
        region: Annotated[str, Query(max_length=64)] = "",
        role: Annotated[str, Query(max_length=32)] = "",
        port: Annotated[str, Query(max_length=64)] = "",
        limit: Annotated[int, Query(ge=1, le=200)] = 50,
        offset: Annotated[int, Query(ge=0)] = 0,
    ) -> dict[str, Any]:
        try:
            data = await run_in_threadpool(
                search_connectome_cells,
                dataset_id,
                settings.resolved_datasets_dir,
                q=q,
                region=region,
                role=role,
                port=port,
                limit=limit,
                offset=offset,
            )
        except DatasetError as exc:
            raise NotFound(str(exc)) from exc
        return envelope(data)

    @app.get(f"{API}/connectome/{{dataset_id}}/geometry")
    async def connectome_geometry(dataset_id: str) -> Response:
        try:
            header, body = await run_in_threadpool(
                get_connectome_geometry, dataset_id, settings.resolved_datasets_dir
            )
        except DatasetError as exc:
            raise NotFound(str(exc)) from exc
        return Response(
            content=_pack_frame(header, body),
            media_type="application/octet-stream",
            headers={"Cache-Control": "private, max-age=3600"},
        )

    @app.get(f"{API}/connectome/neuromechfly/mesh/{{mesh_name}}")
    async def neuromechfly_mesh(mesh_name: str) -> Response:
        """Serve verified Apache-2.0 NeuroMechFly v2 CT-scanned STL meshes for 3D fly rendering."""
        if not re.fullmatch(r"[a-z0-9_]+\.stl", mesh_name):
            raise ControllerError("invalid STL mesh name", "invalid_name")
        mesh_path = settings.resolved_datasets_dir / "neuromechfly_v2" / "meshes" / mesh_name
        if not mesh_path.is_file():
            raise NotFound(f"mesh {mesh_name} not installed")
        return Response(
            content=mesh_path.read_bytes(),
            media_type="application/octet-stream",
            headers={"Cache-Control": "public, max-age=86400"},
        )

    # ------------------------------------------------------------------- tools

    @app.post(f"{API}/experiments/{{run_id}}/nca/export")
    async def export_nca(run_id: str, checkpoint_id: str = "latest") -> dict[str, Any]:
        """Spec (with embedded weights) for running a trained NCA; the client creates the run."""
        return envelope(ctl().export_nca_spec(run_id, checkpoint_id))

    @app.post(f"{API}/experiments/{{run_id}}/fly-world/replay")
    async def export_fly_world_replay(
        run_id: str, body: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """F12d: build a full-brain + MuJoCo replay spec for an evolved fly_world descendant."""
        payload = body or {}
        fly_id = payload.get("fly_id")
        checkpoint_id = str(payload.get("checkpoint_id", "latest"))
        return envelope(
            ctl().export_fly_world_replay_spec(
                run_id,
                fly_id=int(fly_id) if fly_id is not None else None,
                checkpoint_id=checkpoint_id,
            )
        )

    @app.post(f"{API}/tools/bff/assay")
    async def bff_assay(body: BFFAssayRequest) -> dict[str, Any]:
        """Replicator assay of a manual program or of program ``index`` of a BFF run."""
        program_hex: str | None = None
        if body.program is not None:
            try:
                program_hex = parse_program(body.program, body.encoding).hex()
            except ValueError as exc:
                raise ControllerError(str(exc)) from exc
        result = await ctl().bff_assay(
            body.params, program_hex=program_hex, run_id=body.run_id, index=body.index,
            tick=body.tick,
        )  # fmt: skip
        return envelope(result)

    @app.get(f"{API}/experiments/{{run_id}}/assays")
    async def list_assays(run_id: str) -> dict[str, Any]:
        return envelope(ctl().list_assays(run_id))

    @app.post(f"{API}/tools/bff/trace")
    async def bff_trace(body: BFFTraceRequest) -> dict[str, Any]:
        """Stateless VM trace of two programs (no run involved; programs are data only)."""
        try:
            a = parse_program(body.program_a, body.encoding)
            b = parse_program(body.program_b, body.encoding)
            trace = trace_scalar(a + b, body.step_limit, body.variant)
        except ValueError as exc:
            raise ControllerError(str(exc)) from exc
        trace["pairing"] = "manual"
        trace["summary"] = trace_summary(trace, a, b)
        return envelope(trace)

    # --------------------------------------------------------- research tools

    @app.get(f"{API}/tools/research/catalog")
    async def research_catalog() -> dict[str, Any]:
        return envelope(list_research_tools())

    @app.post(f"{API}/tools/research/jobs", status_code=201)
    async def create_research_job(body: ResearchJobRequest) -> dict[str, Any]:
        try:
            job = research_jobs.submit_tool(body.tool_id, body.params)
        except ValueError as exc:
            raise ControllerError(str(exc), "invalid_params") from exc
        except RuntimeError as exc:
            raise ControllerError(str(exc), "busy") from exc
        return envelope(job)

    @app.get(f"{API}/tools/research/jobs")
    async def get_research_jobs() -> dict[str, Any]:
        return envelope(research_jobs.list_jobs())

    @app.get(f"{API}/tools/research/jobs/{{job_id}}")
    async def get_research_job(job_id: str) -> dict[str, Any]:
        try:
            return envelope(research_jobs.get_job(job_id))
        except KeyError as exc:
            raise NotFound(str(exc)) from exc

    @app.post(f"{API}/tools/research/jobs/{{job_id}}/cancel")
    async def cancel_research_job(job_id: str) -> dict[str, Any]:
        try:
            return envelope(research_jobs.cancel_job(job_id))
        except KeyError as exc:
            raise NotFound(str(exc)) from exc

    # ---------------------------------------------------------------- backups

    @app.get(f"{API}/backups")
    async def get_backups() -> dict[str, Any]:
        return envelope(await run_in_threadpool(list_backups, settings))

    @app.post(f"{API}/backups", status_code=201)
    async def create_backup_route() -> dict[str, Any]:
        try:
            return envelope(await run_in_threadpool(run_create_backup, settings))
        except BackupError as exc:
            raise ControllerError(str(exc), "backup_error") from exc

    @app.post(f"{API}/backups/{{backup_id}}/verify")
    async def verify_backup_route(backup_id: str) -> dict[str, Any]:
        try:
            return envelope(await run_in_threadpool(run_verify_backup, backup_id, settings))
        except BackupError as exc:
            raise ControllerError(str(exc), "backup_error") from exc

    @app.post(f"{API}/backups/{{backup_id}}/restore")
    async def restore_backup_route(backup_id: str) -> dict[str, Any]:
        try:
            return envelope(await run_in_threadpool(run_test_restore_backup, backup_id, settings))
        except BackupError as exc:
            raise ControllerError(str(exc), "backup_error") from exc

    @app.get(f"{API}/experiments/{{run_id}}/timeline")
    async def timeline(run_id: str) -> dict[str, Any]:
        return envelope(ctl().timeline(run_id))

    @app.get(f"{API}/experiments/{{run_id}}/replay/frames")
    async def replay_frames(
        run_id: str,
        start: Annotated[int, Query(ge=0)],
        count: Annotated[int, Query(ge=1, le=200)] = 1,
        stride: Annotated[int, Query(ge=1, le=100_000)] = 1,
    ) -> Response:
        frames = await ctl().replay_frames(run_id, start, count, stride)
        parts = [struct.pack(">I", len(frames))]
        for frame in frames:
            header = {k: v for k, v in frame.items() if k != "data"}
            packed = _pack_frame(header, frame["data"])
            parts.append(struct.pack(">I", len(packed)))
            parts.append(packed)
        return Response(content=b"".join(parts), media_type="application/octet-stream")

    @app.post(f"{API}/experiments/{{run_id}}/replay/verify")
    async def replay_verify(run_id: str) -> dict[str, Any]:
        return envelope(await ctl().verify_replay(run_id))

    # ------------------------------------------------------------- sweeps

    def _sweep_spec(raw: dict[str, Any]) -> SweepSpec:
        try:
            return SweepSpec.model_validate(raw)
        except ValidationError as exc:
            raise ControllerError(_format_validation(exc), "invalid_sweep") from exc

    def _plan_json(plan: dict[str, Any]) -> dict[str, Any]:
        return {
            **{k: v for k, v in plan.items() if k != "members"},
            "members": [
                {
                    "condition_index": m["condition_index"],
                    "condition_label": m["condition_label"],
                    "seed": m["seed"],
                    "spec_hash": m["spec"].digest(),
                }
                for m in plan["members"]
            ],
        }

    @app.post(f"{API}/sweeps/validate")
    async def sweep_validate(body: dict[str, Any]) -> dict[str, Any]:
        return envelope(_plan_json(ctl().sweeps.plan(_sweep_spec(body))))

    @app.post(f"{API}/sweeps", status_code=201)
    async def sweep_create(
        body: dict[str, Any],
        idempotency_key: Annotated[str | None, Header()] = None,
    ) -> dict[str, Any]:
        c = ctl()
        spec = _sweep_spec(body)
        request_hash = spec.digest()
        if idempotency_key is not None:
            if not _IDEMPOTENCY_RE.match(idempotency_key):
                raise ControllerError("invalid Idempotency-Key")
            previous = c.idempotency_lookup(idempotency_key, "sweep", request_hash)
            if previous is not None:
                return envelope(
                    {**c.sweeps.summary(previous["sweep_id"]), "idempotent_replay": True}
                )
        result = await c.sweeps.create(spec, author="browser_or_api")
        if idempotency_key is not None:
            c.idempotency_store(idempotency_key, "sweep", request_hash, {"sweep_id": result["id"]})
        return envelope(result)

    @app.get(f"{API}/sweeps")
    async def sweep_list() -> dict[str, Any]:
        return envelope(ctl().sweeps.list_sweeps())

    @app.get(f"{API}/sweeps/{{sweep_id}}")
    async def sweep_get(sweep_id: str) -> dict[str, Any]:
        return envelope(ctl().sweeps.summary(sweep_id))

    @app.get(f"{API}/sweeps/{{sweep_id}}/report")
    async def sweep_report(sweep_id: str) -> dict[str, Any]:
        return envelope(await run_in_threadpool(ctl().sweeps.report, sweep_id))

    @app.post(f"{API}/sweeps/{{sweep_id}}/cancel")
    async def sweep_cancel(sweep_id: str) -> dict[str, Any]:
        return envelope(await ctl().sweeps.cancel(sweep_id))

    # ------------------------------------------------------------- gallery

    @app.get(f"{API}/gallery")
    async def gallery_list() -> dict[str, Any]:
        return envelope(ctl().gallery.list())

    @app.post(f"{API}/gallery", status_code=201)
    async def gallery_add(body: GalleryRequest) -> dict[str, Any]:
        return envelope(
            ctl().gallery.add(body.run_id, body.tick, body.title, body.note, body.png_base64)
        )

    @app.get(f"{API}/gallery/{{gallery_id}}/image")
    async def gallery_image(gallery_id: str) -> Response:
        data = await run_in_threadpool(ctl().gallery.image, gallery_id)
        return Response(content=data, media_type="image/png",
                        headers={"Cache-Control": "private, max-age=3600"})  # fmt: skip

    @app.delete(f"{API}/gallery/{{gallery_id}}")
    async def gallery_hide(gallery_id: str) -> dict[str, Any]:
        return envelope(ctl().gallery.hide(gallery_id))

    # ------------------------------------------------------------- lineage

    @app.get(f"{API}/experiments/{{run_id}}/lineage")
    async def lineage(
        run_id: str, tick: Annotated[int | None, Query(ge=0)] = None
    ) -> dict[str, Any]:
        return envelope(await ctl().inspect(run_id, {"lineage": True}, tick))

    # ------------------------------------------------------------- discoveries

    @app.get(f"{API}/discoveries")
    async def discoveries() -> dict[str, Any]:
        return envelope(ctl().discoveries.list())

    @app.post(f"{API}/discoveries", status_code=201)
    async def discovery_create(body: DiscoveryRequest) -> dict[str, Any]:
        return envelope(
            await ctl().discoveries.create(
                body.run_id, body.candidate, body.claim_kind, body.title, body.tick
            )
        )

    @app.get(f"{API}/discoveries/{{discovery_id}}")
    async def discovery_get(discovery_id: str) -> dict[str, Any]:
        return envelope(ctl().discoveries.get(discovery_id))

    @app.post(f"{API}/discoveries/{{discovery_id}}/review")
    async def discovery_review(discovery_id: str, body: DiscoveryReviewRequest) -> dict[str, Any]:
        return envelope(ctl().discoveries.review(discovery_id, body.status, body.note))

    @app.post(f"{API}/discoveries/{{discovery_id}}/assays", status_code=202)
    async def discovery_assay(discovery_id: str) -> dict[str, Any]:
        return envelope(await ctl().discoveries.start_assay(discovery_id))

    @app.get(f"{API}/discoveries/{{discovery_id}}/record")
    async def discovery_record(discovery_id: str) -> dict[str, Any]:
        return envelope(await run_in_threadpool(ctl().discoveries.record, discovery_id))

    # ------------------------------------------------------------- autonomous research agent

    @app.get(f"{API}/research-agent/templates")
    async def research_agent_templates() -> dict[str, Any]:
        return envelope(ctl().research_agent.list_templates())

    @app.get(f"{API}/research-agent/campaigns")
    async def research_agent_campaigns() -> dict[str, Any]:
        return envelope(ctl().research_agent.list_campaigns())

    @app.post(f"{API}/research-agent/campaigns", status_code=201)
    async def research_agent_create_campaign(body: ResearchCampaignRequest) -> dict[str, Any]:
        return envelope(
            await ctl().research_agent.create_campaign(
                template_id=body.template_id,
                title=body.title,
                treatment_preset_id=body.treatment_preset_id,
                control_preset_id=body.control_preset_id,
                primary_metric=body.primary_metric,
                secondary_metrics=body.secondary_metrics,
                expected_direction=body.expected_direction,
                intervention_kind=body.intervention_kind,
                intervention_payload=body.intervention_payload,
                seeds=body.seeds,
                horizon_ticks=body.horizon_ticks,
                max_walltime_seconds=body.max_walltime_seconds,
                max_runs=body.max_runs,
                include_causal_intervention=body.include_causal_intervention,
                source_run_id=body.source_run_id,
                source_checkpoint_id=body.source_checkpoint_id,
                base_spec_override=body.base_spec_override,
            )
        )

    @app.get(f"{API}/research-agent/campaigns/{{campaign_id}}")
    async def research_agent_get_campaign(campaign_id: str) -> dict[str, Any]:
        return envelope(ctl().research_agent.get_campaign(campaign_id))

    @app.post(f"{API}/research-agent/campaigns/{{campaign_id}}/cancel")
    async def research_agent_cancel_campaign(campaign_id: str) -> dict[str, Any]:
        return envelope(await ctl().research_agent.cancel_campaign(campaign_id))

    # ------------------------------------------------------------- long-horizon watcher alerts

    @app.get(f"{API}/alerts")
    async def all_watcher_alerts(
        limit: Annotated[int, Query(ge=1, le=500)] = 100,
    ) -> dict[str, Any]:
        return envelope(ctl().watcher.list_alerts(limit=limit))

    @app.get(f"{API}/experiments/{{run_id}}/alerts")
    async def run_watcher_alerts(
        run_id: str,
        limit: Annotated[int, Query(ge=1, le=500)] = 100,
    ) -> dict[str, Any]:
        return envelope(ctl().watcher.list_alerts(run_id, limit=limit))

    @app.post(f"{API}/experiments/{{run_id}}/alerts/{{alert_id}}/ack")
    async def ack_watcher_alert(run_id: str, alert_id: str) -> dict[str, Any]:
        return envelope(ctl().watcher.ack_alert(run_id, alert_id))

    @app.post(f"{API}/experiments/{{run_id}}/alerts/{{alert_id}}/investigate", status_code=201)
    async def investigate_watcher_alert(
        run_id: str,
        alert_id: str,
        body: InvestigateAlertRequest | None = None,
    ) -> dict[str, Any]:
        req = body or InvestigateAlertRequest()
        return envelope(
            await ctl().watcher.investigate_alert(
                run_id,
                alert_id,
                seeds=req.seeds,
                horizon_ticks=req.horizon_ticks,
            )
        )

    @app.post(f"{API}/comparisons", status_code=201)
    async def create_comparison(body: ComparisonRequest) -> dict[str, Any]:
        return envelope(ctl().create_comparison(body.run_ids, body.name))

    @app.get(f"{API}/comparisons")
    async def comparisons() -> dict[str, Any]:
        return envelope(ctl().list_comparisons())

    @app.get(f"{API}/comparisons/{{comparison_id}}")
    async def comparison(comparison_id: str) -> dict[str, Any]:
        return envelope(ctl().comparison_summary(comparison_id))

    @app.get(f"{API}/comparisons/{{comparison_id}}/report")
    async def comparison_report(
        comparison_id: str,
        max_points: Annotated[int, Query(ge=1, le=20_000)] = 1000,
    ) -> dict[str, Any]:
        report = await run_in_threadpool(ctl().comparison_report, comparison_id, max_points)
        return envelope(report)

    @app.post(f"{API}/experiments/{{run_id}}/cancel")
    async def cancel(run_id: str) -> dict[str, Any]:
        return envelope(await ctl().cancel_run(run_id))

    @app.get(f"{API}/experiments/{{run_id}}/metrics")
    async def metrics(
        run_id: str,
        since_tick: Annotated[int, Query(ge=-1)] = -1,
        max_points: Annotated[int, Query(ge=1, le=20_000)] = 2000,
        until_tick: Annotated[int | None, Query(ge=0)] = None,
    ) -> dict[str, Any]:
        return envelope(
            await run_in_threadpool(ctl().metrics, run_id, since_tick, max_points, until_tick)
        )

    @app.get(f"{API}/experiments/{{run_id}}/events")
    async def events(
        run_id: str,
        since_seq: Annotated[int, Query(ge=0)] = 0,
        limit: Annotated[int, Query(ge=1, le=5000)] = 500,
    ) -> dict[str, Any]:
        return envelope(ctl().list_events(run_id, since_seq, limit))

    @app.get(f"{API}/experiments/{{run_id}}/provenance")
    async def provenance(run_id: str) -> dict[str, Any]:
        return envelope(ctl().provenance(run_id))

    @app.post(f"{API}/experiments/{{run_id}}/verify")
    async def verify(run_id: str) -> dict[str, Any]:
        return envelope(await run_in_threadpool(ctl().verify_run, run_id))

    # ------------------------------------------------------------- streaming

    @app.websocket(f"{API}/stream/experiments/{{run_id}}")
    async def stream(websocket: WebSocket, run_id: str) -> None:
        c = ctl()
        try:
            sub = c.subscribe(run_id)
        except ControllerError:
            await websocket.close(code=1008, reason="run_not_found")
            return
        await websocket.accept()
        try:
            await websocket.send_json({"type": "hello", "run": c.run_summary(run_id)})
            await _pump(websocket, sub)
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            c.unsubscribe(sub)

    # ------------------------------------------------------------- web GUI

    dist = settings.frontend_dist
    if (dist / "assets").is_dir():
        app.mount("/assets", StaticFiles(directory=dist / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    async def spa(path: str) -> Response:
        if path.startswith("api/"):
            return JSONResponse(
                status_code=404,
                content={
                    "api_version": "v1",
                    "error": {"code": "not_found", "message": "unknown API route"},
                },
            )
        index = dist / "index.html"
        if path and "/" not in path and "." in path:
            candidate = (dist / path).resolve()
            if candidate.parent == dist.resolve() and candidate.is_file():
                return FileResponse(candidate)
        if not index.is_file():
            return HTMLResponse(_MISSING_UI, status_code=200)
        page = index.read_text(encoding="utf-8").replace(
            "</head>",
            f'<meta name="alife-token" content="{html.escape(token)}"></head>',
            1,
        )
        return HTMLResponse(page, headers={"Cache-Control": "no-store"})

    app.add_middleware(SecurityMiddleware, policy=policy)
    return app


async def _pump(websocket: WebSocket, sub: Subscriber) -> None:
    async def receiver() -> None:
        while True:
            message = await websocket.receive_text()
            if message == "ping":
                await websocket.send_json({"type": "pong"})

    recv_task = asyncio.create_task(receiver())
    try:
        while not recv_task.done():
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(sub.wake.wait(), 1.0)
            sub.wake.clear()
            if sub.overflowed:
                while not sub.queue.empty():
                    sub.queue.get_nowait()
                sub.overflowed = False
                await websocket.send_json({"type": "resync_required"})
            while not sub.queue.empty():
                await websocket.send_json(sub.queue.get_nowait())
            preview = sub.latest_preview
            if preview is not None:
                sub.latest_preview = None
                header = {k: v for k, v in preview.items() if k != "data"}
                header["dropped_previews"] = sub.dropped_previews
                await websocket.send_bytes(_pack_frame(header, preview["data"]))
    finally:
        recv_task.cancel()
        with contextlib.suppress(asyncio.CancelledError, WebSocketDisconnect, RuntimeError):
            await recv_task


def _pack_frame(header: dict[str, Any], data: bytes) -> bytes:
    raw = json.dumps(header, sort_keys=True).encode("utf-8")
    return struct.pack(">I", len(raw)) + raw + data


def _manifest_json(manifest: Any) -> dict[str, Any]:
    from dataclasses import asdict

    out: dict[str, Any] = asdict(manifest)
    return out


_MISSING_UI = """<!doctype html><html lang="ja"><head><meta charset="utf-8">
<title>ALife Lab</title></head>
<body style="font-family:sans-serif;max-width:40rem;margin:3rem auto">
<h1>ALife Lab</h1>
<p>Web GUI がビルドされていません / The web GUI has not been built.</p>
<pre>npm --prefix frontend ci
npm --prefix frontend run build</pre>
<p>API: <a href="/api/v1/docs">/api/v1/docs</a></p></body></html>"""
