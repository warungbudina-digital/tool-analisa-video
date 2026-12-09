from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI, HTTPException

from app.models import (AnalyzeRequest, AnalyzeResponse, RescoreKeywordsRequest,
                         RescoreKeywordsResponse, RescoreKeywordsResult)
from app.services import asr, keyword_highlight, semantic
from app.services.frames import grab_frames
from app.services.pipeline import ANALYZER_VERSION, analyze

# Direktori input yang diizinkan (mount volume). Cegah path traversal (pelajaran viral_editor).
INPUT_DIR = Path(os.getenv("VIRAL_ANALYZER_INPUT_DIR", "/data/input")).resolve()

app = FastAPI(title="viral-analyzer", version=ANALYZER_VERSION)


def _safe_path(p: str) -> Path:
    rp = Path(p).resolve()
    if rp != INPUT_DIR and INPUT_DIR not in rp.parents:
        raise HTTPException(status_code=400, detail={"error": "path_outside_input_dir",
                                                     "input_dir": str(INPUT_DIR)})
    if not rp.exists() or not rp.is_file():
        raise HTTPException(status_code=404, detail={"error": "video_not_found", "path": str(rp)})
    return rp


@app.get("/healthz")
def healthz():
    return {
        "ok": True,
        "service": "viral-analyzer",
        "version": ANALYZER_VERSION,
        "input_dir": str(INPUT_DIR),
        "asr": asr.available(),
        "semantic": semantic.available(),
    }


@app.post("/analyze", response_model=AnalyzeResponse)
def do_analyze(req: AnalyzeRequest):
    path = _safe_path(req.video_path)
    try:
        return analyze(str(path), run_asr=req.run_asr, run_semantic=req.run_semantic, language=req.language)
    except Exception as exc:
        raise HTTPException(status_code=500,
                            detail={"error": "analyze_failed", "message": str(exc)})


@app.post("/rescore_keywords", response_model=RescoreKeywordsResponse)
def do_rescore_keywords(req: RescoreKeywordsRequest):
    """Dipanggil ir_to_vn.py SETELAH subtitle ditulis ulang Gemini -- kandidat
    kata di highlighted_word (dari /analyze) dihitung thd transkrip SEBELUM
    rewrite, jadi perlu di-skor ULANG thd teks final memakai frame yg SAMA.
    Video_path WAJIB masih di /data/input (orchestrator.py panggil endpoint
    ini SEBELUM cleanup(), lihat komentar RescoreKeywordsRequest)."""
    path = _safe_path(req.video_path)
    semantic.reset_error_flags()
    results = []
    for sc in req.scenes:
        mid = grab_frames(str(path), [(sc.start + sc.end) / 2.0], max_w=480)
        if not mid:
            results.append(RescoreKeywordsResult())
            continue
        img_emb = semantic.encode_image(mid[0][2])
        hit = keyword_highlight.highlight_for_scene(img_emb, sc.text)
        if hit:
            results.append(RescoreKeywordsResult(highlighted_word=hit[0], highlighted_word_conf=hit[1]))
        else:
            results.append(RescoreKeywordsResult())
    warnings = []
    if semantic.had_classify_error():
        warnings.append("rescore_encode_failed")
    if semantic.had_keyword_error():
        warnings.append("rescore_keyword_failed")
    return RescoreKeywordsResponse(results=results, warnings=warnings)
