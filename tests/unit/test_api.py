"""
tests/unit/test_api.py

API upload handling: filename safety, image decoding (PNG / RGBA / DICOM)
and the /health endpoint. The LangGraph pipeline is mocked, so these tests
make no LLM calls and load no models.
"""
import io
from unittest.mock import patch

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from api import main
from config.settings import settings

SYMPTOMS = "65 year old male with productive cough and fever for 3 days"


# ── Test images ───────────────────────────────────────────────────────────────

def _xray_like_png(mode: str = "L") -> bytes:
    """Grayscale, square, mid-dark image that passes the validation heuristics."""
    rng = np.random.default_rng(0)
    arr = rng.integers(40, 160, size=(256, 256), dtype=np.uint8)
    img = Image.fromarray(arr, mode="L").convert(mode)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _colourful_rgba_png() -> bytes:
    """A saturated colour image saved with an alpha channel, like a screenshot."""
    arr = np.zeros((256, 256, 4), dtype=np.uint8)
    arr[..., 0], arr[..., 1], arr[..., 2], arr[..., 3] = 220, 30, 160, 255
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGBA").save(buf, format="PNG")
    return buf.getvalue()


def _xray_like_dicom() -> bytes:
    """Minimal 12-bit MONOCHROME2 CR DICOM file."""
    import pydicom
    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid

    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.1"  # CR Image Storage
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian

    ds = Dataset()
    ds.file_meta = meta
    ds.SOPClassUID = meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.Modality = "CR"
    ds.Rows, ds.Columns = 256, 256
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated, ds.BitsStored, ds.HighBit = 16, 12, 11
    ds.PixelRepresentation = 0
    rng = np.random.default_rng(0)
    ds.PixelData = rng.integers(500, 2500, size=(256, 256), dtype=np.uint16).tobytes()

    buf = io.BytesIO()
    pydicom.dcmwrite(buf, ds, enforce_file_format=True)
    return buf.getvalue()


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def upload_root(tmp_path, monkeypatch):
    root = tmp_path / "uploads"
    monkeypatch.setattr(settings, "UPLOAD_DIR", str(root))
    return root


TEST_API_KEY = "test-api-key"


@pytest.fixture(autouse=True)
def fake_models():
    """The synthetic test images aren't real X-rays, so the CLIP detector is faked
    to say they are; individual tests override it. NER and the symptom gate are
    faked so CI downloads nothing (the gate calls anything mentioning pizza non-medical)."""
    from agents.nlp_agent import agent as nlp
    from agents.validation_agent import agent as val

    with patch.object(val, "chest_xray_probability", return_value=(0.99, "a photograph")) as detector, \
         patch.object(val, "medical_text_probability", side_effect=lambda t: 0.02 if "pizza" in t else 0.97), \
         patch.object(nlp, "get_ner_pipeline", return_value=lambda text: []):
        yield detector


@pytest.fixture
def client(upload_root, monkeypatch):
    monkeypatch.setattr(settings, "API_KEY", TEST_API_KEY)
    with patch.object(main, "run_pipeline", return_value={}):
        yield TestClient(main.app, headers={"X-API-Key": TEST_API_KEY})


def _post(client, filename, data, content_type="image/png", symptoms=SYMPTOMS):
    return client.post(
        "/api/v1/analyse",
        files={"image": (filename, data, content_type)},
        data={"symptoms": symptoms, "patient_age": "65", "patient_sex": "M"},
    )


# ── Upload handling ───────────────────────────────────────────────────────────

class TestAnalyseUpload:
    def test_valid_png_is_accepted_and_saved_inside_upload_dir(self, client, upload_root):
        resp = _post(client, "chest.png", _xray_like_png())
        assert resp.status_code == 200, resp.text
        main.run_pipeline.assert_called_once()
        image_path = main.run_pipeline.call_args.kwargs["image_path"]
        assert image_path.startswith(str(upload_root))

    def test_filename_cannot_escape_upload_dir(self, client, upload_root, tmp_path):
        resp = _post(client, "../../evil.png", _xray_like_png())
        assert resp.status_code == 200, resp.text
        saved = [p for p in tmp_path.rglob("*") if p.is_file()]
        assert len(saved) == 1
        assert saved[0].resolve().is_relative_to(upload_root.resolve())

    def test_unsupported_extension_rejected(self, client):
        resp = _post(client, "notes.txt", b"hello", content_type="text/plain")
        assert resp.status_code == 400
        assert "Unsupported file type" in resp.json()["detail"]

    def test_corrupt_image_returns_400_not_500(self, client, upload_root):
        resp = _post(client, "broken.png", b"this is not a png")
        assert resp.status_code == 400
        assert not any(p.is_file() for p in upload_root.rglob("*"))

    def test_dicom_is_accepted(self, client):
        resp = _post(client, "chest.dcm", _xray_like_dicom(), content_type="application/dicom")
        assert resp.status_code == 200, resp.text
        assert main.run_pipeline.call_args.kwargs["image_path"].endswith(".dcm")

    def test_colourful_rgba_image_is_rejected(self, client):
        resp = _post(client, "screenshot.png", _colourful_rgba_png())
        assert resp.status_code == 400
        assert "photograph" in resp.json()["detail"]

    def test_grayscale_rgba_xray_is_still_accepted(self, client):
        # Some NIH ChestX-ray14 PNGs are stored as RGBA; they must not be rejected.
        resp = _post(client, "nih.png", _xray_like_png(mode="RGBA"))
        assert resp.status_code == 200, resp.text

    def test_screenshot_is_rejected_by_the_xray_detector(self, client, fake_models, upload_root):
        fake_models.return_value = (0.01, "a screenshot")
        resp = _post(client, "screenshot.png", _xray_like_png())
        assert resp.status_code == 400
        assert "screenshot" in resp.json()["detail"]
        main.run_pipeline.assert_not_called()
        assert not any(p.is_file() for p in upload_root.rglob("*"))

    def test_detector_failure_fails_closed_with_503(self, client, fake_models):
        fake_models.side_effect = OSError("weights missing")
        resp = _post(client, "chest.png", _xray_like_png())
        assert resp.status_code == 503
        main.run_pipeline.assert_not_called()

    def test_single_symptom_is_accepted_with_a_warning(self, client):
        resp = _post(client, "chest.png", _xray_like_png(), symptoms="i have fever")
        assert resp.status_code == 200, resp.text
        assert resp.json()["warnings"] and "fever" in resp.json()["warnings"][0]

    def test_text_without_symptoms_is_rejected(self, client):
        resp = _post(client, "chest.png", _xray_like_png(), symptoms="I am hungry today and want pizza")
        assert resp.status_code == 400
        assert "doesn't look like a description of medical symptoms" in resp.json()["detail"]

    def test_pipeline_task_does_not_block_event_loop(self):
        # An async background task running the (blocking) pipeline freezes every
        # other endpoint for the whole run; a sync one runs in a worker thread.
        import inspect
        assert not inspect.iscoroutinefunction(main._run_pipeline_task)


# ── Job results ───────────────────────────────────────────────────────────────

class TestJobResults:
    @staticmethod
    def _run_job(client, pipeline_result):
        main.run_pipeline.return_value = pipeline_result
        resp = _post(client, "chest.png", _xray_like_png())
        assert resp.status_code == 200, resp.text
        # TestClient runs the background task before returning, so the job has finished
        return client.get(f"/api/v1/results/{resp.json()['job_id']}").json()

    def test_job_with_report_is_complete(self, client):
        job = self._run_job(client, {"report": {"primary_diagnosis": "Pneumonia"}})
        assert job["status"] == "complete"
        assert job["result"]["report"]["primary_diagnosis"] == "Pneumonia"

    def test_job_without_report_fails_with_reason(self, client):
        # e.g. Gemini timed out: an error, not "complete" with an empty report
        job = self._run_job(client, {"error": "Pipeline failed", "error_log": ["Synthesizer: timed out"]})
        assert job["status"] == "failed"
        assert job["error"] == "Synthesizer: timed out"

    def test_job_without_report_or_error_log_still_fails(self, client):
        job = self._run_job(client, {"error": "Pipeline failed", "error_log": []})
        assert job["status"] == "failed"
        assert job["error"] == "Pipeline failed"


# ── /health ───────────────────────────────────────────────────────────────────

class TestHealth:
    def test_reports_llm_models_actually_in_use(self, client):
        from agents.critic_agent.agent import CRITIC_MODEL
        from agents.orchestrator.synthesizer import SYNTHESIZER_MODEL

        llm = client.get("/health").json()["models"]["llm"]
        assert SYNTHESIZER_MODEL in llm
        assert CRITIC_MODEL in llm

    def test_reports_pretrained_backend_when_no_finetuned_weights(self, client, tmp_path, monkeypatch):
        monkeypatch.setattr(settings, "VISION_MODEL_WEIGHTS_PATH", str(tmp_path / "missing.pth"))
        vision = client.get("/health").json()["models"]["vision"]
        assert "torchxrayvision" in vision.lower()
        assert "research use only" in vision.lower()

    def test_reports_finetuned_weights_when_present(self, client, tmp_path, monkeypatch):
        weights = tmp_path / "best.pth"
        weights.write_bytes(b"")
        monkeypatch.setattr(settings, "VISION_MODEL_WEIGHTS_PATH", str(weights))
        assert "best.pth" in client.get("/health").json()["models"]["vision"]
