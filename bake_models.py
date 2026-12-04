"""Unduh model saat build image (WITH_ML=1) agar runtime OFFLINE.
- CLIP via HF hub -> cache HF_HOME (dijalankan dgn *_OFFLINE=0, lihat Dockerfile).
- openai-whisper via unduhan sendiri -> download_root khusus.

Ukuran whisper dibaca dari ASR_MODEL (Dockerfile ARG/ENV) -- SATU sumber
kebenaran dgn runtime asr.py (os.getenv("ASR_MODEL", ...)), supaya ukuran
yg di-bake ke image selalu cocok dgn yg dipakai container (dulu dua tempat
tak sinkron: hardcode "base" di sini vs override di runtime -- override
jadinya cuma trigger download dadakan tiap container baru, nol efek
permanen pasca VM-recycle)."""
import os

os.environ.setdefault("CLIP_MODEL", "openai/clip-vit-base-patch32")
WHISPER_DIR = os.getenv("WHISPER_DIR", "/app/models_cache/whisper")
ASR_MODEL = os.getenv("ASR_MODEL", "small")

import whisper  # noqa: E402
from transformers import CLIPModel, CLIPProcessor  # noqa: E402

whisper.load_model(ASR_MODEL, download_root=WHISPER_DIR)

clip = os.environ["CLIP_MODEL"]
CLIPModel.from_pretrained(clip)
CLIPProcessor.from_pretrained(clip)
print("models baked:", clip, "+ openai-whisper", ASR_MODEL)
