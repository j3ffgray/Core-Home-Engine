"""FastAPI application: the service manager and every service's routes."""

from __future__ import annotations

import importlib
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from . import __version__, logbuffer
from .api_gpu import router as gpu_router
from .api_ha import router as ha_router
from .api_lights import router as lights_router
from .api_rest import public, router as rest_router
from .api_services import router as services_router
from .api_ws import router as ws_router
from .config import get_settings
from .engine import StoppedEngine
from .errors import ChsError
from .services import ServiceManager
from .services_builtin import ClefService, HomeAssistantService, LightsService
from .store.api import router as store_router, ws_router as store_ws_router
from .store.service import StoreService
from .imagegen.api import router as image_router, ws_router as image_ws_router
from .imagegen.service import ImageService
from .mesh.api import router as mesh_router
from .mesh.service import MeshService
from .rig.api import router as rig_router
from .rig.service import RigService
from .track.api import router as track_router, ws_router as track_ws_router
from .track.service import TrackService

STATIC_DIR = Path(__file__).resolve().parent / "static"
log = logging.getLogger("chs_server")

# Services added as self-contained packages. Each package has ``service.py`` defining ``SERVICE`` (a Service
# subclass whose ``id`` is also its ``app.state`` attribute) and ``api.py`` defining ``routers`` (or ``router``).
# A package that isn't in this checkout is skipped, so CORE starts with any subset of them.
EXTENSION_PACKAGES = ("bonemap", "retarget", "kimodo", "motionbricks")


def _optional(module: str):
    """Import ``module``, or return None when it (or its package) isn't in this checkout."""
    try:
        return importlib.import_module(module)
    except ModuleNotFoundError as exc:
        parts = module.split(".")
        if exc.name in {".".join(parts[:i]) for i in range(2, len(parts) + 1)}:
            return None
        raise


def _load_extensions() -> list[tuple[type, list]]:
    found = []
    for name in EXTENSION_PACKAGES:
        service_mod = _optional(f"{__package__}.{name}.service")
        api_mod = _optional(f"{__package__}.{name}.api")
        if service_mod is None or api_mod is None:
            continue
        routers = getattr(api_mod, "routers", None) or [api_mod.router]
        found.append((service_mod.SERVICE, list(routers)))
    return found


EXTENSIONS = _load_extensions()
# Flows: mini-apps that orchestrate services through their public APIs (chs_server/flows/).
_flows_mod = _optional(f"{__package__}.flows")
_flows_api = _optional(f"{__package__}.flows.api") if _flows_mod is not None else None


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    os.environ.setdefault("HF_HOME", settings.hf_home)
    logbuffer.install(settings.log_buffer_lines, settings.log_level)
    app.state.settings = settings
    # Placeholders until each service starts; routes report "stopped" instead of crashing.
    app.state.engine = StoppedEngine(settings)
    app.state.amaran = None
    app.state.ha = None
    app.state.shutdown = None  # set by POST /v1/system/shutdown
    app.state.store = None
    app.state.tracker = None
    app.state.imagegen = None
    app.state.mesh = None
    app.state.rig = None
    for cls, _routers in EXTENSIONS:
        setattr(app.state, cls.id, None)
    app.state.flows = None
    services = ServiceManager(app, settings, [
        ClefService(app, settings),
        LightsService(app, settings),
        HomeAssistantService(app, settings),
        StoreService(app, settings),
        TrackService(app, settings),
        ImageService(app, settings),
        MeshService(app, settings),
        RigService(app, settings),
        *[cls(app, settings) for cls, _routers in EXTENSIONS],
    ])
    app.state.services = services
    await services.startup()
    if settings.mock:  # tests and UI work expect the mock model to be ready straight away
        for task in list(services._tasks):
            await task
    flows = _flows_mod.FlowManager(app, settings, services) if _flows_mod is not None else None
    app.state.flows = flows
    if flows is not None:
        await flows.startup()
    try:
        yield
    finally:
        if flows is not None:
            await flows.shutdown()
        await services.shutdown()


app = FastAPI(
    title="CORE",
    version=__version__,
    description="A LAN service host: Clef-Flash decisions, Amaran lights, Home Assistant lights and switches, "
                "a multimodal content store, TAPNext++ point tracking, FLUX.2 klein image generation, "
                "TRELLIS.2 3D meshes and Puppeteer rigging, each switchable at runtime.",
    lifespan=lifespan,
)

_settings = get_settings()
app.add_middleware(
    CORSMiddleware,
    allow_origins=_settings.cors_origin_list or ["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(ChsError)
async def clef_error_handler(_: Request, exc: ChsError) -> JSONResponse:
    return JSONResponse(status_code=exc.status_code, content={"error": exc.to_dict()})


app.include_router(public)
app.include_router(services_router)
app.include_router(gpu_router)
app.include_router(rest_router)
app.include_router(ws_router)
app.include_router(lights_router)
app.include_router(ha_router)
app.include_router(store_router)
app.include_router(store_ws_router)
app.include_router(track_router)
app.include_router(track_ws_router)
app.include_router(image_router)
app.include_router(image_ws_router)
app.include_router(mesh_router)
app.include_router(rig_router)
for _cls, _routers in EXTENSIONS:
    for _router in _routers:
        app.include_router(_router)
if _flows_api is not None:
    app.include_router(_flows_api.router)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

_NO_CACHE = {"Cache-Control": "no-cache"}


@app.get("/", include_in_schema=False)
async def console() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html", headers=_NO_CACHE)


@app.get("/ui/{page}", include_in_schema=False)
async def service_page(page: str):
    path = STATIC_DIR / f"{page}.html"
    if page not in ("clef", "lights", "ha", "store", "track", "image", "mesh", "rig", *EXTENSION_PACKAGES) or not path.exists():
        return RedirectResponse("/")
    return FileResponse(path, headers=_NO_CACHE)


@app.get("/lights", include_in_schema=False)
async def lights_page() -> RedirectResponse:
    return RedirectResponse("/#lights")


@app.get("/playground", include_in_schema=False)
async def playground_page() -> RedirectResponse:
    return RedirectResponse("/#clef")
