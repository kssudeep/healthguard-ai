# HealthGuard AI — Multimodal Clinical Intelligence Platform

![Python](https://img.shields.io/badge/Python-3.11-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.3-orange)
![LangGraph](https://img.shields.io/badge/LangGraph-0.2-green)
![Azure](https://img.shields.io/badge/Azure-Deployed-blue)
![MLflow](https://img.shields.io/badge/MLflow-Tracked-red)
![License](https://img.shields.io/badge/License-MIT-yellow)

> A production-grade, multi-agent AI system for automated clinical decision support. Combines computer vision (chest X-ray analysis), NLP (symptom extraction), RAG (clinical knowledge retrieval), and LLM-based synthesis — orchestrated via LangGraph with a supervisor-reflection pattern, deployed on Azure with full MLflow experiment tracking and LangSmith observability.

---

## Architecture Overview

```
User Input (Image + Symptom Text)
         │
         ▼
┌─────────────────────────────────────────────────────────────┐
│              SUPERVISOR AGENT (LangGraph)                    │
│   Routes → Retries → Resolves Conflicts → Quality Gates      │
└──────────┬──────────────┬──────────────────┬────────────────┘
           │              │                  │
    ┌──────▼──────┐ ┌──────▼──────┐ ┌────────▼────────┐
    │ VISION      │ │ NLP/NER     │ │  RAG RETRIEVAL  │
    │ AGENT       │ │ AGENT       │ │  AGENT          │
    │ DenseNet121 │ │ BioBERT NER │ │  FAISS + BM25   │
    │ + GradCAM   │ │ + SpaCy     │ │  Hybrid Search  │
    │ + DICOM     │ │ + Sentiment │ │  PubMed + Guide │
    └──────┬──────┘ └──────┬──────┘ └────────┬────────┘
           └──────────────┬┘                  │
                          ▼                   │
              ┌───────────────────────────────▼──────┐
              │         CRITIC AGENT                  │
              │  Confidence Scoring + Hallucination   │
              │  Detection + Reflection Loop          │
              └───────────────────┬──────────────────┘
                                  │
                          ┌───────▼───────┐
                          │  SYNTHESIZER  │
                          │  Claude / GPT │
                          │  Structured   │
                          │  Report Gen.  │
                          └───────┬───────┘
                                  │
                    ┌─────────────▼──────────────┐
                    │  FastAPI REST Backend        │
                    │  + Streamlit Dashboard       │
                    │  + MLflow Tracking           │
                    │  + LangSmith Observability   │
                    └─────────────────────────────┘
```

## Key Features

- **5-agent LangGraph system** with supervisor-reflection pattern and circuit breakers
- **DenseNet-121** fine-tuned on NIH ChestX-ray14 (14 pathologies) with Grad-CAM explainability
- **BioBERT NER** for clinical entity extraction (symptoms, medications, body parts)
- **Hybrid RAG** (FAISS dense + BM25 sparse) over PubMed abstracts + clinical guidelines
- **Critic agent** with hallucination detection and confidence-gated reflection loops
- **DICOM support** for real medical imaging files
- **MLflow** experiment tracking with model registry
- **LangSmith** full trace observability for every agent node
- **Azure Container Apps** deployment with GitHub Actions CI/CD
- **Redis** for agent state caching and conversation memory
- **Prometheus + Grafana** for production monitoring

## Tech Stack

| Layer | Technology |
|---|---|
| Vision | PyTorch, DenseNet-121, OpenCV, pydicom, torchcam (Grad-CAM) |
| NLP | BioBERT, SpaCy (en_core_sci_lg), Hugging Face Transformers |
| RAG | LangChain, FAISS, BM25Retriever, sentence-transformers |
| Orchestration | LangGraph 0.2, LangSmith (optional) |
| LLM — Synthesizer | **Gemini 2.0 Flash** (FREE — aistudio.google.com) |
| LLM — Critic Agent | **Groq Llama 3.3 70B** (FREE — console.groq.com) |
| Embeddings | sentence-transformers/all-MiniLM (FREE — Hugging Face) |
| Backend | FastAPI, Pydantic v2, Redis, Celery |
| Frontend | Streamlit |
| Tracking | MLflow, Prometheus, Grafana |
| Infra | Docker, Azure Container Apps, GitHub Actions |

## Project Structure

```
healthguard_ai/
├── agents/
│   ├── orchestrator/       # LangGraph supervisor + graph definition
│   ├── vision_agent/       # DenseNet + GradCAM + DICOM
│   ├── nlp_agent/          # BioBERT NER + symptom parser
│   ├── rag_agent/          # Hybrid retriever + reranker
│   └── critic_agent/       # Confidence scoring + reflection
├── core/
│   ├── state/              # LangGraph shared state schema
│   ├── memory/             # Redis conversation memory
│   └── tools/              # LangChain tool wrappers
├── ml/
│   ├── vision/             # Model training + evaluation
│   ├── nlp/                # NER fine-tuning
│   └── rag/                # Vector store + indexing
├── api/
│   ├── routes/             # FastAPI routers
│   ├── middleware/          # Auth, rate limit, CORS
│   └── schemas/            # Pydantic request/response models
├── monitoring/
│   ├── mlflow_tracking/    # Experiment logging
│   └── langsmith/          # Trace configuration
├── ui/                     # Streamlit dashboard
├── tests/                  # Unit + integration + agent tests
├── config/                 # Settings, env management
├── scripts/                # Data download, DB seeding
├── .github/workflows/      # CI/CD pipelines
├── docker-compose.yml
├── Dockerfile
└── requirements.txt
```

## Quickstart

```bash
git clone https://github.com/kssudeep/healthguard-ai
cd healthguard_ai
cp .env.example .env          # Fill in API keys
echo "API_KEY=$(openssl rand -hex 32)" >> .env   # Key for the HealthGuard API itself
docker compose up --build     # Spins up all services
# Visit http://localhost:8501  (Streamlit UI)
# Visit http://localhost:8000/docs  (FastAPI Swagger — click "Authorize", paste API_KEY)
# Visit http://localhost:5001  (MLflow UI)
```

### Calling the API

Every `/api/v1/*` endpoint requires the `X-API-Key` header (`/health`, `/metrics`
and `/docs` are open):

```bash
curl -H "X-API-Key: $API_KEY" \
     -F "image=@chest.png" -F "symptoms=cough and fever for 3 days" \
     http://localhost:8000/api/v1/analyse
```

## Dataset Setup

```bash
python scripts/download_data.py   # Downloads NIH ChestX-ray14 subset
python scripts/build_vector_db.py # Indexes PubMed + clinical guidelines
python scripts/seed_redis.py      # Seeds conversation memory store
```

## Training

```bash
python ml/vision/train.py --epochs 30 --batch_size 32 --model densenet121
python ml/nlp/finetune_ner.py --model biobert --dataset i2b2
```

## Evaluating the vision model

Without fine-tuned weights the vision agent uses TorchXRayVision's pretrained
chest X-ray DenseNet-121 (`densenet121-res224-all`). Those weights are for
research/demo use only — they were trained on datasets whose licences restrict
commercial use.

Its built-in per-finding thresholds flag almost every normal X-ray from other
hospitals, so the agent applies thresholds calibrated on a separate dataset
(`config/vision_calibration.json`, written by `scripts/calibrate_vision.py`).
Always calibrate on one dataset and evaluate on another. The NLM tuberculosis
sets work well for this and are not in the model's training data. Keep them
outside this repo: their terms ask that they not be shared outside your group.

```bash
python scripts/download_nlm_tb.py --dataset shenzhen   --out ~/Documents/healthguard_data/shenzhen
python scripts/download_nlm_tb.py --dataset montgomery --out ~/Documents/healthguard_data/montgomery
RUN="docker compose run --rm --no-deps -v $HOME/Documents/healthguard_data:/data:ro -v $HOME/Documents/healthguard_data/eval:/eval api"

# 1. fit thresholds on Shenzhen's normal images (writes config/vision_calibration.json)
$RUN python scripts/calibrate_vision.py --labels /data/shenzhen/labels.csv \
     --dataset-name "NLM Shenzhen" --target-specificity 0.90 --scores-cache /eval/shenzhen_raw_scores.csv
# 2. test on Montgomery (add --uncalibrated for the built-in thresholds)
$RUN python scripts/evaluate_vision.py --labels /data/montgomery/labels.csv --out /eval/montgomery
```

The report gives AUC-ROC with a bootstrap 95% CI plus sensitivity/specificity
at the detection threshold, per finding. It also reads NIH-style
(`Finding Labels`) and CheXpert-style (one column per finding) label CSVs.

Current results on Montgomery (138 images, TB vs normal, "any finding detected"):

| Thresholds | AUC (95% CI) | Sensitivity | Specificity |
|---|---|---:|---:|
| Built-in (0.5) | 0.884 (0.818–0.939) | 100% | 1% |
| Calibrated on Shenzhen, 90% target | 0.899 (0.839–0.947) | 97% | 45% |
| Calibrated, "detected" = ≥ 0.55 (what the app reports) | 0.899 | 50% | 98% |

Thresholds don't fully transfer between hospitals (Infiltration still fires on
41/80 Montgomery normals), so each deployment site needs its own calibration
and validation.

The app reports a finding as **detected** only at ≥ 0.55; 0.45–0.55 is
**borderline** (indeterminate). On Montgomery, half the TB X-rays have a
detected finding and the other half only borderline ones, while 96% of normal
X-rays also have a borderline finding — so borderline findings carry little
signal, and the report never treats them as present. Each report also gets a
deterministic check of its diagnosis against the X-ray scores
(`agents/orchestrator/imaging_check.py`), shown next to the diagnosis: e.g.
"The X-ray does not show this — Not seen on X-ray: Pneumonia 4%,
Consolidation 37%".

## Input validation

Before any model or LLM runs, the API rejects uploads that aren't chest X-rays
and symptom text with nothing clinical in it:

- **Image:** cheap pixel checks (colour photos, odd aspect ratios), then a CLIP
  zero-shot check — "chest X-ray" vs screenshot, photo, document, other scans.
  All 800 Montgomery + Shenzhen X-rays scored ≥ 0.997; screenshots and photos
  ≤ 0.05 (threshold 0.5). Re-measure with:
  `$RUN python scripts/evaluate_xray_detector.py --xrays "/data/montgomery/images/*.png" "/data/shenzhen/images/*.png" --others "/data/your_screenshots/*.png"`
- **Symptoms:** a classifier decides whether the text describes medical
  symptoms (logistic regression on the RAG agent's PubMedBERT sentence
  embeddings, `config/symptom_gate.json`). Trained on 853 real patient symptom
  descriptions ([gretelai/symptom_to_diagnosis](https://huggingface.co/datasets/gretelai/symptom_to_diagnosis),
  Apache-2.0) plus short/clinical and everyday sentences in
  `ml/symptom_gate/data/`. On held-out data it accepts 100% of patient
  descriptions (a keyword list managed 61%) and, on a final test set written
  before tuning, accepts 92.5% of medical text and rejects 97.4% of
  non-medical text ("I want to go on vacation" is rejected). A single symptom
  with no duration ("I have fever") is accepted with a warning asking for more
  detail. Retrain after editing the example files:
  `$RUN python scripts/train_symptom_gate.py --gretel-dir /data/symptom_to_diagnosis`

## Author
Sudeep K S | MS Applied AI, Northeastern University
