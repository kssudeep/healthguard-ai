"""
ui/app.py

Streamlit dashboard for HealthGuard AI.
- Image upload (X-ray / DICOM)
- Symptom text input
- Live pipeline status tracker
- Structured report display
- Grad-CAM heatmap viewer
- MLflow metrics panel
"""

import io
import os
import time

import requests
import streamlit as st
from PIL import Image

API_BASE = os.getenv("API_BASE", "http://api:8000")
# Sent as X-API-Key on every /api/v1 call; must match the API's API_KEY.
API_HEADERS = {"X-API-Key": os.getenv("API_KEY", "")}
# Cold starts (model loading) plus slow LLM responses can take 60–90 s.
RESULT_TIMEOUT_S = 180


def _auth_error(resp: requests.Response) -> bool:
    """Shows a clear message for auth/config failures. Returns True if it handled one."""
    if resp.status_code == 401:
        st.error("❌ The API rejected the UI's API key. Check that API_KEY in .env is set and "
                 "that the api and ui containers were restarted after changing it.")
        return True
    if resp.status_code == 503 and "API_KEY" in resp.text:
        st.error("❌ The API has no API_KEY configured. Add API_KEY to .env and run `docker compose up -d`.")
        return True
    return False

st.set_page_config(
    page_title="HealthGuard AI",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🏥 HealthGuard AI")
    st.markdown("**Multimodal Clinical Intelligence Platform**")
    st.divider()
    st.markdown("### About")
    st.markdown(
        "This system combines:\n"
        "- 🔬 **DenseNet-121** chest X-ray analysis\n"
        "- 🧠 **BioBERT NER** symptom extraction\n"
        "- 📚 **Hybrid RAG** clinical knowledge\n"
        "- 🤖 **LangGraph** 5-agent orchestration\n"
        "- ✅ **Critic agent** quality control"
    )
    st.divider()
    st.warning(
        "⚠️ **Research Use Only**\n\n"
        "This tool is for educational and research purposes. "
        "Always consult a licensed medical professional."
    )

# ── Main UI ───────────────────────────────────────────────────────────────────
st.title("🏥 HealthGuard AI — Clinical Decision Support")
st.caption("Upload a chest X-ray and describe symptoms for AI-assisted analysis")

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("📷 Chest X-Ray Upload")
    uploaded_file = st.file_uploader(
        "Upload chest X-ray",
        type=["jpg", "jpeg", "png", "dcm"],
        help="Supports JPEG, PNG, and DICOM formats",
    )
    if uploaded_file:
        if uploaded_file.name.endswith(".dcm"):
            st.info("DICOM file detected — will be processed with pydicom")
        else:
            img = Image.open(uploaded_file)
            st.image(img, caption="Uploaded X-ray", use_container_width=True)

with col2:
    st.subheader("📝 Patient Information")
    symptoms = st.text_area(
        "Describe symptoms",
        height=150,
        placeholder=(
            "e.g. Patient presents with 3-day history of productive cough, "
            "fever of 38.5°C, shortness of breath on exertion, and right-sided chest pain..."
        ),
    )
    col_age, col_sex = st.columns(2)
    with col_age:
        patient_age = st.number_input("Patient Age", min_value=0, max_value=120, value=45)
    with col_sex:
        patient_sex = st.selectbox("Sex", ["unknown", "M", "F"])

# ── Submit ────────────────────────────────────────────────────────────────────
st.divider()
submit = st.button("🚀 Run Clinical Analysis", type="primary", use_container_width=True)

if submit:
    # A new submission replaces the previous report, even if it fails: otherwise
    # the next rerun shows the last patient's report under the new inputs.
    st.session_state.pop("result", None)

    # ── Client-side validation ────────────────────────────────────────────
    validation_errors = []

    if not uploaded_file:
        validation_errors.append("❌ Please upload a chest X-ray image.")

    if not symptoms.strip():
        validation_errors.append("❌ Please describe the patient symptoms (e.g. cough, fever, chest pain).")
    elif len(symptoms.strip()) < 10:
        validation_errors.append("❌ Symptom description is too short. Please provide more detail.")
    elif len(symptoms.strip().split()) < 3:
        validation_errors.append("❌ Please describe symptoms in at least 3 words (e.g. 'chest pain and cough').")

    if patient_age <= 0:
        validation_errors.append("❌ Please enter a valid patient age (must be greater than 0).")
    elif patient_age > 120:
        validation_errors.append("❌ Please enter a realistic patient age (0–120 years).")

    if patient_sex == "unknown":
        validation_errors.append("❌ Please select the patient sex (M or F).")

    if validation_errors:
        for err in validation_errors:
            st.error(err)
        st.stop()

    # ── Submit to API ─────────────────────────────────────────────────────
    with st.spinner("Submitting to analysis pipeline..."):
        try:
            uploaded_file.seek(0)
            response = requests.post(
                f"{API_BASE}/api/v1/analyse",
                files={"image": (uploaded_file.name, uploaded_file, "image/jpeg")},
                data={
                    "symptoms": symptoms,
                    "patient_age": patient_age,
                    "patient_sex": patient_sex,
                },
                headers=API_HEADERS,
                timeout=120,
            )

            if _auth_error(response):
                st.stop()

            # Handle validation errors from API (400)
            if response.status_code == 400:
                error_detail = response.json().get("detail", "Invalid input.")
                st.error(f"❌ Input rejected: {error_detail}")
                if "symptom" in error_detail.lower():
                    st.info("💡 Describe what the patient is experiencing and for how long, "
                            "e.g. \"dry cough and fever for 3 days\".")
                else:
                    st.info("💡 Please upload a frontal chest X-ray (not a screenshot, photo, or other scan).")
                st.stop()

            if response.status_code == 503:
                st.error(f"❌ {response.json().get('detail', 'Service temporarily unavailable.')}")
                st.stop()

            # Handle other API errors
            if response.status_code != 200:
                st.error(f"❌ API error (status {response.status_code}): {response.text}")
                st.stop()

            job_data = response.json()
            if "job_id" not in job_data:
                st.error(f"❌ Unexpected API response: {job_data}")
                st.stop()

            job_id = job_data["job_id"]
            st.session_state["job_id"] = job_id
            st.success(f"✅ Job submitted: **{job_id}**")
            for warning in job_data.get("warnings", []):
                st.warning(f"⚠️ {warning}")

        except Exception as e:
            st.error(f"❌ Connection error: {e}")
            st.info(f"💡 Make sure the API is running at {API_BASE}")
            st.stop()

        # Poll for results with progress
        st.subheader("🔄 Pipeline Progress")
        progress_bar = st.progress(0)
        status_placeholder = st.empty()

        pipeline_stages = [
            "👁️ Vision Agent — Analyzing X-ray...",
            "🧠 NLP Agent — Extracting symptoms...",
            "📚 RAG Agent — Retrieving clinical evidence...",
            "✅ Critic Agent — Quality evaluation...",
            "📋 Synthesizer — Generating report...",
        ]

        stage = 0
        for attempt in range(RESULT_TIMEOUT_S):
            time.sleep(1)
            try:
                result_resp = requests.get(
                    f"{API_BASE}/api/v1/results/{job_id}", headers=API_HEADERS, timeout=30
                )
                if _auth_error(result_resp):
                    st.stop()
                result_data = result_resp.json()
            except requests.RequestException:
                continue

            status = result_data.get("status")
            progress = min(0.95, attempt / 60)
            progress_bar.progress(progress)

            if stage < len(pipeline_stages):
                status_placeholder.info(pipeline_stages[min(stage, len(pipeline_stages)-1)])
                stage = int(progress * len(pipeline_stages))

            if status == "complete":
                progress_bar.progress(1.0)
                status_placeholder.success("✅ Analysis complete!")
                st.session_state["result"] = result_data["result"]
                break
            elif status == "failed":
                st.error(f"Pipeline failed: {result_data.get('error')}")
                st.stop()
        else:
            st.warning("Analysis timed out — try again or check the API logs")

# ── Display Results ───────────────────────────────────────────────────────────
if "result" in st.session_state:
    result = st.session_state["result"]
    report = result.get("report", {})

    st.divider()
    st.header("📋 Clinical Analysis Report")

    # Urgency banner
    urgency = report.get("urgency_level", "routine")
    urgency_colors = {"routine": "🟢", "urgent": "🟡", "emergency": "🔴"}
    st.markdown(
        f"**Urgency:** {urgency_colors.get(urgency, '⚪')} {urgency.upper()}"
    )

    # Metrics row
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Confidence", f"{report.get('confidence_score', 0):.1%}")
    m2.metric("Report ID", report.get("report_id", "N/A"))
    m3.metric("Reflection Loops", result.get("reflection_loops", 0))
    m4.metric("Pipeline Time", f"{result.get('total_time_ms', 0)/1000:.1f}s")

    # Primary diagnosis + a deterministic check of it against the X-ray scores
    st.subheader("🎯 Primary Diagnosis")
    st.info(report.get("primary_diagnosis", "N/A"))
    verdict, check = report.get("imaging_verdict"), report.get("imaging_check_summary", "")
    if verdict == "supports":
        st.success(f"🩻 X-ray supports this diagnosis — {check}")
    elif verdict == "does_not_support":
        st.warning(f"🩻 The X-ray does **not** show this — {check} "
                   "This diagnosis is based on the symptoms, not the image.")
    elif verdict == "inconclusive":
        st.warning(f"🩻 X-ray is inconclusive for this diagnosis — {check}")
    elif verdict == "not_assessed":
        st.info(f"🩻 {check}")

    # Imaging vs symptoms, side by side
    col_x, col_s = st.columns(2)
    with col_x:
        st.subheader("🩻 What the X-ray shows")
        st.write(report.get("imaging_impression", ""))
        scores = report.get("imaging_scores") or {}
        status = report.get("imaging_status") or {}
        if scores:
            ranked = sorted(scores.items(), key=lambda x: -x[1])
            for k, v in ranked:
                if status.get(k) == "detected":
                    st.markdown(f"- **{k.replace('_', ' ')}** {v:.0%} — detected")
            borderline = [f"{k.replace('_', ' ')} {v:.0%}" for k, v in ranked if status.get(k) == "borderline"]
            if borderline:
                # On the Montgomery test set 96% of normal X-rays had at least one borderline finding
                st.caption("Borderline (indeterminate, common on normal X-rays): " + ", ".join(borderline))
            with st.expander("All X-ray finding scores"):
                st.caption(report.get("imaging_bands", ""))
                st.table({"Finding": [k.replace("_", " ") for k, _ in ranked],
                          "Score": [f"{v:.0%}" for _, v in ranked],
                          "Status": [status.get(k, "") for k, _ in ranked]})
    with col_s:
        st.subheader("🩺 What the symptoms suggest")
        st.write(report.get("clinical_impression", ""))

    # Main report content
    col_r1, col_r2 = st.columns(2)
    with col_r1:
        st.subheader("🔀 Differential Diagnoses")
        for d in report.get("differential_diagnoses", []):
            st.markdown(f"- {d}")

        st.subheader("📄 Patient Summary")
        st.write(report.get("patient_summary", ""))

    with col_r2:
        st.subheader("🔬 Supporting Evidence")
        for e in report.get("supporting_evidence", []):
            st.markdown(f"- {e}")

        st.subheader("💊 Recommended Actions")
        for r_item in report.get("recommended_actions", []):
            st.markdown(f"- {r_item}")

    # Grad-CAM
    if st.session_state.get("job_id"):
        st.subheader("🔥 Grad-CAM Heatmap (Explainability)")
        try:
            session_id = result.get("session_id", "")
            gcam_resp = requests.get(
                f"{API_BASE}/api/v1/gradcam/{session_id}", headers=API_HEADERS, timeout=30
            )
            if gcam_resp.status_code == 200:
                gcam_img = Image.open(io.BytesIO(gcam_resp.content))
                st.image(gcam_img, caption="Regions influencing AI diagnosis", width=400)
            else:
                st.info("GradCAM not available for this session")
        except Exception:
            st.info("GradCAM visualization unavailable")

    # Raw JSON expander
    with st.expander("🔧 Raw JSON Response"):
        st.json(result)

    # Disclaimer
    st.divider()
    st.caption(
        "⚠️ " + report.get(
            "disclaimer",
            "This report is AI-generated for research purposes only. "
            "Always consult a licensed medical professional.",
        )
    )
