"""
api/main.py

FastAPI backend for HealthGuard AI.
- Async file upload + pipeline trigger
- Background task execution (Celery-ready)
- API-key auth (X-API-Key header) on every /api/v1/* endpoint
- Prometheus metrics endpoint
- Swagger docs at /docs (use "Authorize" to set the API key)
"""

from __future__ import annotations
import uuid
import time
import logging
import shutil
import threading
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, FastAPI, UploadFile, File, Form, HTTPException, Depends, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from prometheus_fastapi_instrumentator import Instrumentator
from starlette.concurrency import run_in_threadpool

from api.middleware.auth import require_api_key
from api.schemas.request_schemas import AnalysisResponse
from agents.critic_agent.agent import CRITIC_MODEL
from agents.orchestrator.graph import run_pipeline
from agents.orchestrator.synthesizer import SYNTHESIZER_MODEL
from agents.validation_agent.agent import run_validation_agent
from agents.vision_agent.agent import describe_vision_backend, load_image
from config.settings import settings

logger = logging.getLogger(__name__)

# ── App init ──────────────────────────────────────────────────────────────────

app = FastAPI(
    title="HealthGuard AI API",
    description=(
        "Multimodal Clinical Intelligence Platform — "
        "Chest X-ray analysis + NLP symptom extraction + RAG-based clinical decision support"
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Restrict in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Prometheus metrics
Instrumentator().instrument(app).expose(app)

# In-memory job store (replace with Redis in production)
_job_store: dict[str, dict] = {}

if not settings.API_KEY:
    logger.error("[Auth] API_KEY is not set — all /api/v1 endpoints will return 503 until it is")

# Every route on this router requires the X-API-Key header, so new endpoints
# are protected by default. /health, /metrics and /docs stay on `app`, open.
v1 = APIRouter(prefix="/api/v1", dependencies=[Depends(require_api_key)])


# ── Health check ──────────────────────────────────────────────────────────────

@app.get("/health", tags=["System"])
async def health_check():
    return {
        "status": "healthy",
        "version": "1.0.0",
        "models": {
            "vision": describe_vision_backend(),
            "nlp": "symptom lexicon + d4data/biomedical-ner-all",
            "rag": "faiss-hybrid",
            "llm": f"{SYNTHESIZER_MODEL} (synthesizer) + {CRITIC_MODEL} (critic)",
        },
    }


@app.get("/", tags=["System"])
async def root():
    return {"message": "HealthGuard AI API", "docs": "/docs"}


# ── Main analysis endpoint ────────────────────────────────────────────────────

@v1.post(
    "/analyse",
    response_model=AnalysisResponse,
    tags=["Analysis"],
    summary="Submit chest X-ray + symptoms for clinical analysis",
    description=(
        "Accepts a chest X-ray image (JPEG/PNG/DICOM) and free-text symptom description. "
        "Triggers the 5-agent LangGraph pipeline asynchronously. "
        "Returns a job_id to poll for results."
    ),
)
async def analyse(
    background_tasks: BackgroundTasks,
    image: UploadFile = File(..., description="Chest X-ray image (JPEG, PNG, or DICOM)"),
    symptoms: str = Form(..., description="Patient symptom description"),
    patient_age: Optional[int] = Form(None, description="Patient age in years"),
    patient_sex: Optional[str] = Form(None, description="Patient sex: M, F, or unknown"),
):
    # Validate file type
    allowed_types = {".jpg", ".jpeg", ".png", ".dcm"}
    original_name = image.filename or ""
    suffix = Path(original_name).suffix.lower()
    if suffix not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {suffix}. Allowed: {allowed_types}",
        )

    # Save under a server-generated name. The client-supplied filename is never
    # used in the path — it can contain "../" and escape UPLOAD_DIR.
    job_id = str(uuid.uuid4())[:8]
    upload_dir = Path(settings.UPLOAD_DIR) / job_id
    upload_dir.mkdir(parents=True, exist_ok=True)
    image_path = str(upload_dir / f"xray{suffix}")

    with open(image_path, "wb") as f:
        shutil.copyfileobj(image.file, f)

    # Decode with the vision agent's loader so validation sees exactly what the
    # model will see: DICOM is supported and RGBA/palette PNGs become RGB.
    # Decoding and validation are CPU-bound (large PNGs, the CLIP detector), so
    # they run in a worker thread instead of blocking the event loop.
    try:
        pil_image, _ = await run_in_threadpool(load_image, image_path)
    except Exception as e:
        shutil.rmtree(upload_dir, ignore_errors=True)
        logger.warning(f"[API] Could not decode upload {original_name!r}: {e}")
        raise HTTPException(
            status_code=400,
            detail=f"Could not read the uploaded file as a {suffix} image. Please upload a valid chest X-ray.",
        ) from None

    try:
        validation = await run_in_threadpool(run_validation_agent, pil_image, symptoms)
    except Exception as e:
        # Fail closed: if the X-ray detector can't run, don't accept unchecked images.
        shutil.rmtree(upload_dir, ignore_errors=True)
        logger.error(f"[API] Input validation unavailable: {e}", exc_info=True)
        raise HTTPException(
            status_code=503,
            detail="The image check is temporarily unavailable. Please try again shortly.",
        ) from None
    if not validation.is_valid:
        shutil.rmtree(upload_dir, ignore_errors=True)
        raise HTTPException(status_code=400, detail=validation.message)

    logger.info(f"[API] Job {job_id} created for {original_name!r}")

    # Store job status
    _job_store[job_id] = {
        "status": "queued",
        "created_at": time.time(),
        "image_path": image_path,
        "symptoms": symptoms,
    }

    # Run pipeline in background
    background_tasks.add_task(
        _run_pipeline_task,
        job_id=job_id,
        image_path=image_path,
        symptoms=symptoms,
        patient_age=patient_age,
        patient_sex=patient_sex or "unknown",
    )

    return AnalysisResponse(
        job_id=job_id,
        status="queued",
        message="Analysis pipeline started. Poll /api/v1/results/{job_id} for results.",
        estimated_time_seconds=25,
        warnings=validation.warnings,
    )


# One pipeline at a time: each run holds ~2 GB of models plus activations, and
# concurrent cold starts would each load their own copy.
_pipeline_lock = threading.Lock()


def _run_pipeline_task(
    job_id: str,
    image_path: str,
    symptoms: str,
    patient_age: Optional[int],
    patient_sex: str,
):
    """
    Background task: runs the full LangGraph pipeline.

    Deliberately a plain `def`, not `async def`: Starlette runs sync background
    tasks in a worker thread. As a coroutine, the blocking pipeline froze the
    event loop for the whole run, so /health, /metrics and result polling all
    hung until it finished.
    """
    try:
        with _pipeline_lock:
            _job_store[job_id]["status"] = "processing"
            result = run_pipeline(
                image_path=image_path,
                symptom_text=symptoms,
                patient_age=patient_age,
                patient_sex=patient_sex,
            )
        if not result.get("report"):
            # run_pipeline returns {"error", "error_log"} when no report was produced
            # (e.g. the synthesizer's Gemini call failed). Fail the job so the UI shows
            # why, instead of "Analysis complete!" over an empty report.
            raise RuntimeError("; ".join(result.get("error_log") or [result.get("error", "No report was produced")]))
        _job_store[job_id].update({
            "status": "complete",
            "result": result,
            "completed_at": time.time(),
        })
        logger.info(f"[API] Job {job_id} complete")
    except Exception as e:
        logger.error(f"[API] Job {job_id} failed: {e}", exc_info=True)
        _job_store[job_id].update({
            "status": "failed",
            "error": str(e),
            "completed_at": time.time(),
        })


# ── Results polling ───────────────────────────────────────────────────────────

@v1.get(
    "/results/{job_id}",
    tags=["Analysis"],
    summary="Poll for analysis results",
)
async def get_results(job_id: str):
    if job_id not in _job_store:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")

    job = _job_store[job_id]

    if job["status"] == "queued":
        return {"job_id": job_id, "status": "queued", "message": "Job is queued"}
    elif job["status"] == "processing":
        elapsed = time.time() - job["created_at"]
        return {"job_id": job_id, "status": "processing", "elapsed_seconds": elapsed}
    elif job["status"] == "failed":
        return {"job_id": job_id, "status": "failed", "error": job.get("error")}
    else:
        return {"job_id": job_id, "status": "complete", "result": job["result"]}


# ── GradCAM image endpoint ────────────────────────────────────────────────────

@v1.get(
    "/gradcam/{session_id}",
    tags=["Analysis"],
    summary="Retrieve Grad-CAM heatmap for a session",
)
async def get_gradcam(session_id: str):
    path = Path(settings.GRADCAM_OUTPUT_DIR) / f"{session_id}_gradcam.png"
    if not path.exists():
        raise HTTPException(status_code=404, detail="GradCAM not found for this session")
    return FileResponse(str(path), media_type="image/png")


# ── MLflow run metadata ────────────────────────────────────────────────────────

@v1.get(
    "/runs/{mlflow_run_id}",
    tags=["Monitoring"],
    summary="Get MLflow run metrics for a pipeline execution",
)
async def get_mlflow_run(mlflow_run_id: str):
    from monitoring.mlflow_tracking.tracker import MLflowTracker
    tracker = MLflowTracker()
    try:
        run_data = tracker.get_run(mlflow_run_id)
        return run_data
    except Exception as e:
        raise HTTPException(status_code=404, detail=str(e))


# ── System stats ──────────────────────────────────────────────────────────────

@v1.get("/stats", tags=["System"])
async def get_stats():
    total = len(_job_store)
    completed = sum(1 for j in _job_store.values() if j["status"] == "complete")
    failed = sum(1 for j in _job_store.values() if j["status"] == "failed")
    return {
        "total_jobs": total,
        "completed": completed,
        "failed": failed,
        "success_rate": f"{(completed / total * 100):.1f}%" if total > 0 else "N/A",
    }


# Must come after every @v1 route above: include_router copies the routes
# that exist at the time it is called.
app.include_router(v1)
