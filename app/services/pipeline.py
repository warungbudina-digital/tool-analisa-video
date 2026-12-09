from __future__ import annotations

import os
import time

from app.models import (AnalyzeResponse, FramingData, LightingData, SceneAnalysis,
                         SubtitleSegment, SubtitleStyle, ViralAnalysis)
from app.services import (asr, audio, faces, hook as hook_mod, keyword_highlight,
                          lighting, motion, probe, scene, semantic)
from app.services.frames import grab_frames

ANALYZER_VERSION = "0.1.0"


def _ms(t0: float) -> int:
    return int((time.perf_counter() - t0) * 1000)


def _overlapping_subtitle_text(segments: list[SubtitleSegment], start: float, end: float) -> str:
    """Gabungkan teks subtitle yg rentang waktunya tumpang-tindih dgn [start,end]
    scene ini -- subtitle_segments dihitung sekali utk seluruh video (independen
    dari scene-detection), jadi perlu dicocokkan via overlap waktu, bukan indeks."""
    return " ".join(s.text for s in segments if s.start < end and s.end > start)


def _aspect_ratio(w: int, h: int) -> str:
    """Label rasio dari dimensi. Kosong kalau tak diketahui."""
    if not w or not h:
        return ""
    r = w / h
    if r < 0.85:
        return "9:16"   # vertikal (reel/shorts)
    if r < 1.15:
        return "1:1"    # persegi
    return "16:9"       # lanskap


def analyze(video_path: str, run_asr: bool | None = None,
            run_semantic: bool | None = None, language: str | None = None) -> AnalyzeResponse:
    warnings: list[str] = []
    timings: dict[str, int] = {}
    semantic.reset_error_flags()  # worker lintas-request -- lihat semantic.reset_error_flags

    t = time.perf_counter()
    meta = probe.probe(video_path)
    timings["probe"] = _ms(t)

    t = time.perf_counter()
    aud = audio.analyze_audio(video_path, meta.has_audio)
    timings["audio"] = _ms(t)
    if meta.has_audio and aud.bpm is None:
        warnings.append("audio_analysis_incomplete")
    rms_max = max(aud.rms_values) if aud.rms_values else 0.0

    t = time.perf_counter()
    scenes = scene.detect_scenes(video_path, meta.duration)
    timings["scene_detect"] = _ms(t)

    do_asr = asr.available() if run_asr is None else (run_asr and asr.available())
    do_sem = semantic.available() if run_semantic is None else (run_semantic and semantic.available())
    if run_asr and not asr.available():
        warnings.append("asr_requested_but_unavailable")
    if run_semantic and not semantic.available():
        warnings.append("semantic_requested_but_unavailable")

    # ASR dipindah ke SINI (sebelum scenes_loop, dulu sesudah) supaya subtitle_segments
    # sudah ada saat scene diproses -- dibutuhkan utk keyword_highlight (cari kata
    # subtitle yg overlap scene ini). Hasil akhir identik, cuma urutan eksekusi
    # berubah (timings_ms tetap mengukur hal yg sama, cuma posisi key beda).
    subtitle_segments: list[SubtitleSegment] = []
    subtitle_style = SubtitleStyle()
    language_used = None
    if do_asr and meta.has_audio:
        t = time.perf_counter()
        subtitle_segments, subtitle_style, language_used = asr.transcribe(video_path, language=language)
        timings["asr"] = _ms(t)
    elif do_asr and not meta.has_audio:
        warnings.append("asr_skipped_no_audio")

    # Butuh CLIP (do_sem) UTK scoring + subtitle NYATA (bukan cuma do_asr -- video
    # tanpa audio/subtitle kosong tetap do_asr=True tapi nol teks utk dicocokkan).
    do_keyword = do_sem and bool(subtitle_segments)

    t = time.perf_counter()
    scene_out: list[SceneAnalysis] = []
    prev_end = 0.0
    for i, sc in enumerate(scenes):
        mot = motion.analyze_motion(video_path, sc.start, sc.end)
        trans = "cut" if i == 0 else motion.transition_before(video_path, prev_end, sc.start)
        fr = faces.analyze_framing(video_path, sc.start, sc.end)
        lig = lighting.analyze_lighting(video_path, sc.start, sc.end)
        rms = audio.mean_rms(sc.start, sc.end, aud.rms_times, aud.rms_values)

        sem = {"semantic": "unknown", "emotion": "unknown", "meme": "unknown"}
        hl_word, hl_conf = None, None
        if do_sem:
            mid = grab_frames(video_path, [(sc.start + sc.end) / 2.0], max_w=480)
            if mid:
                img_emb = semantic.encode_image(mid[0][2])  # 1x encode, dibagi 2 jalur di bawah
                sem = semantic.classify_scene(img_emb=img_emb, has_face=bool(fr["faces"]))
                if do_keyword:
                    text = _overlapping_subtitle_text(subtitle_segments, sc.start, sc.end)
                    hit = keyword_highlight.highlight_for_scene(img_emb, text)
                    if hit:
                        hl_word, hl_conf = hit

        hook = hook_mod.hook_strength(
            index=i, duration=sc.duration, motion=mot["motion"], rms=rms,
            has_face=bool(fr["faces"]), rms_max=rms_max,
        )

        scene_out.append(SceneAnalysis(
            start=sc.start, end=sc.end, duration=sc.duration,
            semantic=sem["semantic"], emotion=sem["emotion"], meme=sem["meme"],
            motion=mot["motion"], camera_movement=mot["camera_movement"], transition=trans,
            beat_sync=audio.beat_sync_for(sc.start, sc.end, aud.beat_times),
            framing=FramingData(faces=fr["faces"], speaker_position=fr["speaker_position"]),
            lighting=LightingData(**lig),
            hook_strength=hook,
            highlighted_word=hl_word,
            highlighted_word_conf=hl_conf,
        ))
        prev_end = sc.end
    timings["scenes_loop"] = _ms(t)
    if do_sem and semantic.had_classify_error():
        warnings.append("semantic_classify_failed")
    if do_keyword and semantic.had_keyword_error():
        warnings.append("keyword_highlight_failed")

    analysis = ViralAnalysis(
        video=os.path.basename(video_path),
        width=meta.width,
        height=meta.height,
        fps=meta.fps,
        duration_sec=meta.duration,
        aspect_ratio=_aspect_ratio(meta.width, meta.height),
        bpm=aud.bpm,
        subtitle_style=subtitle_style,
        subtitle_segments=subtitle_segments,
        scene_analysis=scene_out,
    )

    status = "ok"
    if not do_asr and not do_sem:
        status = "deterministic_only"  # V1: field semantic/emotion/subtitle di-skip
    return AnalyzeResponse(status=status, analyzer_version=ANALYZER_VERSION,
                           analysis=analysis, timings_ms=timings, warnings=warnings,
                           language_used=language_used)
