from __future__ import annotations

import os
import sys

# Label kandidat utk CLIP zero-shot (selaras dgn nilai yg dipakai viral_editor/planner).
# JANGAN ubah/tambah/hapus nilai di sini tanpa juga update stock_common.SEMANTIC_QUERY_MAP
# (akses-vps/viral-pipeline), footage_audit.py dan ir_to_vn.py -- ketiganya kunci interface
# ke string label ini persis.
SEMANTIC_LABELS = [
    "youtube talking head", "person talking", "reaction face", "gameplay footage",
    "product showcase", "food closeup", "outdoor scenery", "dancing", "text on screen",
    "tutorial screen recording", "street interview", "pet animal", "car vehicle",
]
EMOTION_LABELS = ["neutral face", "happy face", "surprised face", "angry face",
                  "sad face", "excited face"]
MEME_LABELS = ["reaction meme", "text meme", "not a meme"]

# Template prompt CLIP zero-shot -- metodologi official OpenAI CLIP zero-shot eval
# (label mentah vs ditempel ke kalimat natural). Hanya mengubah teks yg dilihat
# model; KEY yg dikembalikan classify_scene() tetap string label asli di atas
# (kontrak hilir tak berubah). DIPAKAI utk semantic+emotion saja -- uji nyata
# 2026-12-09 (6 frame stok Pexels, lihat memory project_viral_analyzer utk tabel
# lengkap) nunjukkan utk MEME_LABELS (cuma 3 kelas) template justru MENAIKKAN
# confidence 3 jawaban SALAH "reaction meme" pada foto non-meme biasa (0.43->0.55,
# 0.61->0.71, 0.57->0.75) sementara jawaban benar "not a meme" turun/flat -- bias
# sistematis ke kelas itu, bukan perbaikan. meme tetap pakai label mentah.
_PROMPT_TEMPLATE = "a photo of {}."
_USE_TEMPLATE = {"semantic": True, "emotion": True, "meme": False}

# Ambang confidence (softmax top-1) per label-set -- di bawah ambang -> "unknown"
# (sudah first-class value di hilir, lihat stock_common.SEMANTIC_QUERY_MAP /
# footage_audit.py). Baseline tebak-acak = 1/N kelas (semantic 1/13=.077,
# emotion 1/6=.167, meme 1/3=.333). SANITY-CHECK (BUKAN kalibrasi penuh) 2026-12-09
# thd 6 frame stok nyata (Pexels, landscape only, 1 per label semantic berbeda --
# tabel lengkap di memory project_viral_analyzer): nilai berikut dipilih di atas
# baseline acak dgn margin, TAPI sampel itu cuma menyentuh 1 nilai confidence utk
# emotion (0.30, pas di tepi ambang) dan TAK PERNAH mendekati ambang semantic/meme
# (confidence benar yg teramati selalu jauh di atas 0.22/0.45) -- jadi ambang ini
# adalah default masuk-akal yg tak merusak sampel kecil itu, BUKAN hasil kalibrasi
# sistematis (beda dari pola whisper _RUN_MIN_LEN yg dikalibrasi penuh thd data
# nyata). CATATAN: ambang ini cuma menyaring jawaban "model ragu" (distribusi
# nyaris rata), BUKAN jawaban "model yakin tapi salah" -- itu limitasi akurasi
# model sendiri (lihat GOTCHA ViT-B/32 confidently-wrong di memory), tak bisa
# difilter ambang berapa pun.
_SEM_MIN_CONF = float(os.getenv("CLIP_SEM_MIN_CONF", "0.22"))
_EMO_MIN_CONF = float(os.getenv("CLIP_EMO_MIN_CONF", "0.30"))
_MEME_MIN_CONF = float(os.getenv("CLIP_MEME_MIN_CONF", "0.45"))

_clip = None
_proc = None
_load_failed = False
_had_classify_error = False
_text_cache: dict = {}


def _load_clip():
    global _clip, _proc, _load_failed
    if _clip is not None:
        return _clip, _proc
    if _load_failed:
        return None, None
    try:
        import torch  # noqa: F401
        from transformers import CLIPModel, CLIPProcessor

        name = os.getenv("CLIP_MODEL", "openai/clip-vit-base-patch32")
        _clip = CLIPModel.from_pretrained(name)
        _clip.eval()
        _proc = CLIPProcessor.from_pretrained(name)
        return _clip, _proc
    except Exception as e:
        _load_failed = True
        print(f"[semantic] CLIP load gagal ({e!r}) -- semantic/emotion/meme akan "
              f"'unknown' terus utk sisa proses ini.", file=sys.stderr)
        return None, None


def available() -> bool:
    m, _ = _load_clip()
    return m is not None


def had_classify_error() -> bool:
    """True kalau ADA panggilan classify_scene() yg benar2 gagal (exception
    runtime, mis. OOM/corrupt frame) sejak start proses -- beda dari 'unknown'
    normal (confidence rendah/wajah absen/model absen), yg bukan kegagalan.
    Dicek pipeline.py sekali per analyze() utk masuk warnings (bedakan nol dari
    gagal mengukur)."""
    return _had_classify_error


def _text_features(name: str, labels: list[str]):
    """Embedding teks (ter-normalisasi) per label-set -- statis (tak tergantung
    frame), dihitung sekali lalu di-cache per proses worker."""
    if name in _text_cache:
        return _text_cache[name]
    import torch

    model, proc = _load_clip()
    use_tmpl = _USE_TEMPLATE.get(name, True)
    prompts = [_PROMPT_TEMPLATE.format(l) for l in labels] if use_tmpl else list(labels)
    inputs = proc(text=prompts, return_tensors="pt", padding=True)
    with torch.no_grad():
        emb = model.get_text_features(**inputs)
    emb = emb / emb.norm(p=2, dim=-1, keepdim=True)
    _text_cache[name] = emb
    return emb


def _zero_shot_all(image_bgr, label_sets: dict[str, list[str]]) -> dict[str, tuple[str, float]]:
    """Encode gambar SEKALI lalu bandingkan ke tiap label-set -- sebelumnya tiap
    label-set (semantic/emotion/meme) memicu forward-pass CLIP penuh terpisah
    thd frame yg SAMA (3x kerja identik per scene, bagian termahal di pipeline
    ini). Matematis sepadan persis dgn cara lama (diverifikasi 0 selisih argmax
    thd 6 frame nyata, lihat memory project_viral_analyzer)."""
    import numpy as np
    import torch
    from PIL import Image

    model, proc = _load_clip()
    if model is None:
        return {name: ("unknown", 0.0) for name in label_sets}

    rgb = image_bgr[:, :, ::-1]
    img = Image.fromarray(np.ascontiguousarray(rgb))
    img_inputs = proc(images=img, return_tensors="pt")
    with torch.no_grad():
        img_emb = model.get_image_features(**img_inputs)
        img_emb = img_emb / img_emb.norm(p=2, dim=-1, keepdim=True)
        logit_scale = model.logit_scale.exp()

        out = {}
        for name, labels in label_sets.items():
            txt_emb = _text_features(name, labels)
            logits = logit_scale * img_emb @ txt_emb.T
            probs = logits.softmax(dim=-1)[0]
            idx = int(probs.argmax())
            out[name] = (labels[idx], float(probs[idx]))
    return out


def classify_scene(image_bgr, has_face: bool = True) -> dict:
    """Kembalikan {semantic, emotion, meme} via CLIP zero-shot.
    'unknown' kalau: model absen, ATAU confidence top-1 di bawah ambang per
    label-set, ATAU (utk emotion) tak ada wajah terdeteksi di scene (emosi
    tanpa wajah = noise, bukan sinyal -- lihat caller faces.analyze_framing)."""
    global _had_classify_error
    if image_bgr is None or not available():
        return {"semantic": "unknown", "emotion": "unknown", "meme": "unknown"}
    try:
        res = _zero_shot_all(image_bgr, {
            "semantic": SEMANTIC_LABELS,
            "emotion": EMOTION_LABELS,
            "meme": MEME_LABELS,
        })
        sem_label, sem_conf = res["semantic"]
        emo_label, emo_conf = res["emotion"]
        meme_label, meme_conf = res["meme"]
        return {
            "semantic": sem_label if sem_conf >= _SEM_MIN_CONF else "unknown",
            "emotion": emo_label if (has_face and emo_conf >= _EMO_MIN_CONF) else "unknown",
            "meme": meme_label if meme_conf >= _MEME_MIN_CONF else "unknown",
        }
    except Exception as e:
        _had_classify_error = True
        print(f"[semantic] classify_scene gagal: {e!r}", file=sys.stderr)
        return {"semantic": "unknown", "emotion": "unknown", "meme": "unknown"}
