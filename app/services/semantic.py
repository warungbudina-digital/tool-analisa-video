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

# best_matching_word(): kandidat per scene BERUBAH-UBAH (bukan label tetap
# 13/6/3) -- softmax CLIP MEMAKSA total=1 walau SEMUA kandidat sama-sama tak
# nyambung sama gambar (makin parah kalau cuma 1 kandidat: softmax(1 angka)
# selalu =1.0, "yakin penuh" padahal tak berarti apa-apa -- ditemukan advisor
# SEBELUM dites, bukan cuma margin thd runner-up spt versi draft awal, itu pun
# masih bisa gagal krn logit_scale.exp() CLIP (~100x) membesarkan selisih
# cosine sekecil apa pun). Fix: tempel ANCHOR netral ("a photo", "something")
# ke kandidat sebelum softmax -- kalau pemenangnya ANCHOR (bukan kandidat
# asli), itu tanda tak ada kandidat yg benar2 menonjol dibanding "foto apa
# saja", baru dianggap None. BELUM dikalibrasi numerik sistematis, cuma dites
# thd beberapa frame+kalimat (lihat memory project_viral_analyzer).
_NEUTRAL_ANCHORS = ["a photo", "something", "an abstract scene", "nothing in particular"]

_clip = None
_proc = None
_load_failed = False
_had_classify_error = False
_had_keyword_error = False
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


def had_keyword_error() -> bool:
    """Sama spt had_classify_error() tapi utk best_matching_word() -- exception
    runtime di situ TADINYA cuma di-log ke stderr (silently jadi None, sama
    persis dgn "tak ada kandidat yg cukup yakin"), sekarang flag terpisah biar
    pipeline.py bisa bedakan."""
    return _had_keyword_error


def reset_error_flags() -> None:
    """WAJIB dipanggil pipeline.py di AWAL tiap analyze() -- worker proses
    BANYAK request, flag global yg tak direset bikin 1 kegagalan lampau nempel
    jadi warning di SEMUA response sesudahnya walau request itu sendiri sukses
    penuh (bug nyata di had_classify_error() -- baru ketahuan pas tambah
    had_keyword_error() yg sama polanya)."""
    global _had_classify_error, _had_keyword_error
    _had_classify_error = False
    _had_keyword_error = False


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


def encode_image(image_bgr):
    """Embedding gambar (ter-normalisasi L2), PUBLIK -- caller (pipeline.py)
    encode frame SEKALI lalu oper hasilnya ke classify_scene()/
    best_matching_word() via img_emb=, supaya 1 frame tak di-encode ulang utk
    tiap jalur CLIP yg beda (dulu bug: _encode_image lama diklaim 'sekali per
    frame' tapi classify_scene() & best_matching_word() tetap encode sendiri2).
    None kalau model tak tersedia ATAU encode gagal (frame korup/OOM) --
    try/except WAJIB di sini (bukan di caller) krn pipeline.py manggil fungsi
    ini LANGSUNG tanpa try sendiri; encode gagal tak boleh gagalkan seluruh
    request /analyze (lihat had_classify_error, dibedakan dari 'unknown' biasa)."""
    global _had_classify_error
    model, proc = _load_clip()
    if model is None:
        return None
    try:
        import numpy as np
        import torch
        from PIL import Image

        rgb = image_bgr[:, :, ::-1]
        img = Image.fromarray(np.ascontiguousarray(rgb))
        img_inputs = proc(images=img, return_tensors="pt")
        with torch.no_grad():
            img_emb = model.get_image_features(**img_inputs)
        return img_emb / img_emb.norm(p=2, dim=-1, keepdim=True)
    except Exception as e:
        _had_classify_error = True
        print(f"[semantic] encode_image gagal: {e!r}", file=sys.stderr)
        return None


def _zero_shot_all(img_emb, label_sets: dict[str, list[str]]) -> dict[str, tuple[str, float]]:
    """Bandingkan 1 embedding gambar (SUDAH di-encode caller) ke tiap label-set
    TETAP (semantic/emotion/meme) -- matematis sepadan persis dgn cara lama
    (diverifikasi 0 selisih argmax thd 6 frame nyata, lihat memory
    project_viral_analyzer)."""
    import torch

    model, _ = _load_clip()
    logit_scale = model.logit_scale.exp()
    with torch.no_grad():
        out = {}
        for name, labels in label_sets.items():
            txt_emb = _text_features(name, labels)
            logits = logit_scale * img_emb @ txt_emb.T
            probs = logits.softmax(dim=-1)[0]
            idx = int(probs.argmax())
            out[name] = (labels[idx], float(probs[idx]))
    return out


def best_matching_word(candidates: list[str], image_bgr=None, *,
                        img_emb=None) -> tuple[str, float] | None:
    """Dari daftar kata KANDIDAT DINAMIS (mis. kata benda dari subtitle scene
    ini -- lihat keyword_highlight.py), kembalikan kata yg paling cocok SECARA
    VISUAL dgn frame ini menurut CLIP, atau None kalau tak ada yg cukup jelas.
    BEDA dari classify_scene(): bukan label tetap, teks apa adanya TANPA
    template -- tak di-cache krn kandidat beda tiap scene.
    Terima SALAH SATU: img_emb (sudah di-encode caller, lihat encode_image())
    ATAU image_bgr mentah (encode sendiri, dipakai caller lain spt test
    mandiri). Pipeline.py WAJIB pakai img_emb (dibagi dgn classify_scene()).

    Gerbang 'tak cukup yakin' PAKAI ANCHOR netral (_NEUTRAL_ANCHORS), BUKAN
    cuma ambang/margin thd runner-up -- draft awal (margin vs runner-up) GAGAL
    di 2 kasus (ditemukan advisor SEBELUM dites): (a) kandidat cuma 1 kata ->
    softmax 1 angka SELALU =1.0, "yakin penuh" tanpa makna; (b) logit_scale
    CLIP (~100x) membesarkan selisih cosine sekecil apapun jadi margin
    softmax yg KELIHATAN besar walau 2 kandidat sama2 tak relevan. Dgn anchor:
    kandidat HARUS menang lawan "ya ini cuma foto biasa" dulu, bukan cuma
    menang lawan kandidat lain yg sama2 tak nyambung.

    GOTCHA TERUKUR (2026-12-09, lihat memory project_viral_analyzer utk data
    lengkap): anchor-gate menolak kasus EKSTRIM (1 kandidat / semua kandidat
    seri), TAPI kalau SEMUA kandidat dlm 1 kalimat sama2 abstrak/tak ada wujud
    visual (mis. "ekonomi dunia resesi" thd frame yg sama sekali tak
    berhubungan), salah satu masih bisa "menang" lawan anchor dgn confidence
    sedang (~0.27-0.30) -- diuji: cosine mentahnya (0.21) PERSIS tumpang-tindih
    dgn cosine kandidat yg BENAR relevan (0.21-0.24, termasuk EN), jadi TAK
    ADA ambang (cosine mentah atau softmax) yg bisa pisahkan 2 kasus ini --
    ini batas akurasi CLIP sendiri (cosine zero-shot memang terkompresi ke
    pita sempit terlepas dari relevansi sebenarnya), BUKAN bug yg bisa
    diperbaiki tuning ambang. Makanya fungsi ini cocok dipakai sbg SARAN
    (confidence ikut dikembalikan ke caller), BUKAN keputusan final -- sesuai
    permintaan awal fitur ini (menandai, bukan memutuskan)."""
    global _had_keyword_error
    if not candidates or not available():
        return None
    if img_emb is None:
        if image_bgr is None:
            return None
        img_emb = encode_image(image_bgr)
        if img_emb is None:
            return None
    try:
        import torch

        model, proc = _load_clip()
        pool = list(candidates) + _NEUTRAL_ANCHORS
        with torch.no_grad():
            inputs = proc(text=pool, return_tensors="pt", padding=True)
            txt_emb = model.get_text_features(**inputs)
            txt_emb = txt_emb / txt_emb.norm(p=2, dim=-1, keepdim=True)
            logits = model.logit_scale.exp() * img_emb @ txt_emb.T
            probs = logits.softmax(dim=-1)[0]
        idx = int(probs.argmax())
        if idx >= len(candidates):  # anchor menang -> nol kandidat yg menonjol
            return None
        return candidates[idx], float(probs[idx])
    except Exception as e:
        _had_keyword_error = True
        print(f"[semantic] best_matching_word gagal: {e!r}", file=sys.stderr)
        return None


def classify_scene(image_bgr=None, *, img_emb=None, has_face: bool = True) -> dict:
    """Kembalikan {semantic, emotion, meme} via CLIP zero-shot.
    'unknown' kalau: model absen, ATAU confidence top-1 di bawah ambang per
    label-set, ATAU (utk emotion) tak ada wajah terdeteksi di scene (emosi
    tanpa wajah = noise, bukan sinyal -- lihat caller faces.analyze_framing).
    Terima SALAH SATU img_emb (sudah di-encode, lihat encode_image()) ATAU
    image_bgr mentah -- pipeline.py WAJIB pakai img_emb (dibagi dgn
    best_matching_word(), 1x encode per frame bukan 2x)."""
    global _had_classify_error
    if not available():
        return {"semantic": "unknown", "emotion": "unknown", "meme": "unknown"}
    if img_emb is None:
        if image_bgr is None:
            return {"semantic": "unknown", "emotion": "unknown", "meme": "unknown"}
        img_emb = encode_image(image_bgr)
        if img_emb is None:
            return {"semantic": "unknown", "emotion": "unknown", "meme": "unknown"}
    try:
        res = _zero_shot_all(img_emb, {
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
