FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y \
    libgl1 libglib2.0-0 libsm6 libxext6 libxrender-dev \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
# pip gives up after 15 s without data by default; one stalled download then
# fails the whole build.
ENV PIP_DEFAULT_TIMEOUT=120
# CPU-only torch, as in CI: the default Linux wheel is a CUDA build that brings
# ~3 GB of CUDA libraries, and the app runs on CPU (Docker on a Mac has no GPU).
# Same versions as requirements.txt, so the next install keeps them.
RUN pip install --no-cache-dir $(grep -E '^(torch|torchvision)==' requirements.txt) \
        --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir -r requirements.txt

# Bake the pretrained chest X-ray weights (~30 MB) into the image so containers
# don't download them on every start. Research-use weights; see vision agent.
RUN python -c "import torchxrayvision as xrv; xrv.models.DenseNet(weights='densenet121-res224-all')"
# CLIP model the validation agent uses to reject non-X-ray uploads (~600 MB).
RUN python -c "from transformers import CLIPModel, CLIPProcessor; m='openai/clip-vit-base-patch32'; CLIPModel.from_pretrained(m); CLIPProcessor.from_pretrained(m)"
# Text models: medical sentence embeddings (RAG + the symptom gate), NER, reranker.
# Baked so a new container doesn't download ~1 GB before its first request.
RUN python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; SentenceTransformer('pritamdeka/S-PubMedBert-MS-MARCO'); CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2'); from transformers import AutoTokenizer, AutoModelForTokenClassification as M; AutoTokenizer.from_pretrained('d4data/biomedical-ner-all'); M.from_pretrained('d4data/biomedical-ner-all')"

COPY . .

ENV PYTHONPATH=/app
ENV PYTHONUNBUFFERED=1

EXPOSE 8000 8501
