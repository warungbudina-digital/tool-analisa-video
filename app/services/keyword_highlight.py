from __future__ import annotations

import re

from app.services import semantic

# Stopword ID+EN gabungan -- heuristik ringan (bukan NLP/POS-tagger, stdlib-only
# sesuai pola proyek ini), tujuannya cuma BUANG kata fungsi (ganti/kata kerja
# bantu/partikel) supaya kandidat yg disodorkan ke CLIP condong ke kata benda/
# kata konkret yg mungkin punya wujud visual. Tak lengkap/sempurna -- cukup utk
# menyaring kandidat sebelum discoring CLIP, BUKAN filter linguistik presisi.
_STOPWORDS_ID = {
    "yang", "ini", "itu", "dan", "atau", "tapi", "tetapi", "dengan", "untuk",
    "dari", "ke", "di", "pada", "adalah", "akan", "sudah", "belum", "tidak",
    "bukan", "juga", "saja", "aja", "lah", "kah", "nya", "kita", "kami",
    "saya", "aku", "kamu", "anda", "dia", "mereka", "begitu", "seperti",
    "karena", "sebab", "jadi", "maka", "kalau", "jika", "apa", "siapa",
    "kenapa", "mengapa", "bagaimana", "dimana", "kapan", "sangat", "sekali",
    "banget", "lagi", "masih", "harus", "bisa", "dapat", "mau", "ingin",
    "ya", "iya", "nah", "oh", "wah", "eh", "kan", "deh", "dong", "sih",
    "satu", "dua", "tiga", "para", "oleh", "atas", "bawah", "antara",
    "dalam", "luar", "semua", "setiap", "ada", "tak", "tanpa", "serta",
    "agar", "supaya", "hingga", "sampai", "ketika", "saat", "waktu",
    "orang", "hal", "cara", "banyak", "sedikit", "lebih", "paling", "sama",
    "sekali", "sungguh", "amat", "terlalu",
    # kosakata framing-pihak-ketiga ir_to_vn.py (rewrite_segments_gemini
    # mengubah klaim orang-pertama jadi "menurut video ini...", "sumber ini
    # menyebut...") -- bukan stopword linguistik biasa, tapi kalau tak
    # disaring kata2 ini JADI kandidat di HAMPIR SEMUA scene pasca-rewrite
    # (nol wujud visual, bukan representasi konten asli).
    "video", "menurut", "sumber", "menyebut", "tersebut", "pembuat",
    "kreator", "konten", "channel",
}
_STOPWORDS_EN = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "this", "that", "these", "those", "i", "you", "he", "she", "it", "we",
    "they", "and", "or", "but", "of", "to", "in", "on", "at", "for", "with",
    "from", "by", "as", "so", "because", "if", "very", "really", "just",
    "also", "not", "no", "yes", "do", "does", "did", "have", "has", "had",
    "will", "would", "can", "could", "should", "my", "your", "his", "her",
    "our", "their", "what", "who", "why", "how", "where", "when", "there",
    "here", "then", "than", "all", "some", "one", "two", "get", "got",
}
_STOPWORDS = _STOPWORDS_ID | _STOPWORDS_EN

_WORD_RE = re.compile(r"[a-zA-Z]+")


def extract_candidates(text: str, max_candidates: int = 8, min_len: int = 3) -> list[str]:
    """Kata kandidat (dedup, urut kemunculan) dari teks subtitle -- buang
    stopword + kata pendek. CLIP scoring-nya murah, tapi tetap dibatasi
    max_candidates supaya biaya per-scene tak melonjak kalau kalimatnya panjang."""
    out: list[str] = []
    for w in _WORD_RE.findall(text.lower()):
        if len(w) < min_len or w in _STOPWORDS:
            continue
        if w not in out:
            out.append(w)
        if len(out) >= max_candidates:
            break
    return out


def highlight_for_scene(img_emb, subtitle_text: str,
                         max_candidates: int = 8) -> tuple[str, float] | None:
    """Kata dari subtitle_text yg paling cocok visual dgn frame (img_emb =
    hasil semantic.encode_image(), dibagi dgn classify_scene() -- lihat
    pipeline.py), atau None kalau tak ada subtitle/kandidat/tak ada yg cukup
    menonjol (lihat semantic.best_matching_word utk gerbang anchor)."""
    if not subtitle_text:
        return None
    candidates = extract_candidates(subtitle_text, max_candidates=max_candidates)
    if not candidates:
        return None
    return semantic.best_matching_word(candidates, img_emb=img_emb)
