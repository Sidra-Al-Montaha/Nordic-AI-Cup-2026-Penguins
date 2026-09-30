"""
Medical appointment - pipeline completa.

Idea guida: la domanda "e' vera?" e la domanda "dove e' scritto?" hanno la stessa
risposta, quindi un unico meccanismo (trova il passaggio, giudicalo) produce sia
il booleano sia lo span.

Pipeline per conversazione:
  1. ASR unica con word-timestamp  -> unita' a livello di frase
  2. finestre scorrevoli di 1..K frasi -> candidati
  3. retrieval a embedding (bi-encoder) -> top-N candidati per domanda
  4. NLI (entailment - contradiction) su piu' parafrasi della domanda
  5. guardia numerica: dosi/durate/frequenze discordanti -> no
  6. ritaglio dello span sulla sotto-finestra che ha vinto

Tutti i parametri di decisione stanno in PARAMS e sono tarabili con tune.py.
"""

import logging
import os
import re
import tempfile
import time
from dataclasses import dataclass, field
from typing import Iterable, Optional, Sequence

import numpy as np
import torch
from dtos import ASRQuestionRequestDto, ASRQuestionResponseDto
from faster_whisper import WhisperModel
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from utils import audio_duration_seconds, decode_audio

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Parametri
# --------------------------------------------------------------------------- #


@dataclass
class Params:
    # --- retrieval ---
    max_window: int = 4          # quante frasi consecutive al massimo per candidato
    max_window_seconds: float = 30.0
    top_n: int = 5               # candidati passati all'NLI
    theta: float = 0.1
    sim_floor: float = 0.3      # < 0 = piu' permissivo verso il "si'"
    numeric_guard: bool = True
    numeric_tolerance: float = 0.5

    # --- span ---
    refine_span: bool = True     # ritaglia la sotto-finestra migliore
    min_span_seconds: float = 0.5
    span_pad_seconds: float = 0.0

    # --- budget ---
    soft_deadline_seconds: float = 52.0  # oltre questo si tira a indovinare


PARAMS = Params()


# --------------------------------------------------------------------------- #
# Caricamento e warm-up all'import (non c'e' periodo di grazia sulla prima call)
# --------------------------------------------------------------------------- #

HAS_CUDA = torch.cuda.is_available()
DEVICE = "cuda" if HAS_CUDA else "cpu"

ASR_MODEL_NAME = os.environ.get("ASR_MODEL", "distil-large-v3" if HAS_CUDA else "small.en")
EMBED_MODEL_NAME = os.environ.get("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
NLI_MODEL_NAME = os.environ.get("NLI_MODEL", "microsoft/deberta-large-mnli")

# Lessico che aiuta Whisper su farmaci, unita' e numeri: e' li' che si giocano
# gli hard negative.
INITIAL_PROMPT = (
    "Doctor and patient consultation. Dosages in milligrams, micrograms and "
    "millilitres, tablets taken once, twice or three times daily, courses "
    "lasting days or weeks, blood pressure, cholesterol, HbA1c, vaccination, "
    "amoxicillin, ibuprofen, metformin, prednisolone, follow-up appointment."
)

logger.info("Caricamento ASR %s su %s...", ASR_MODEL_NAME, DEVICE)
asr_model = WhisperModel(
    ASR_MODEL_NAME,
    device=DEVICE,
    compute_type="float16" if HAS_CUDA else "int8",
)

logger.info("Caricamento embedder %s...", EMBED_MODEL_NAME)
embedder = SentenceTransformer(EMBED_MODEL_NAME, device=DEVICE)

logger.info("Caricamento NLI %s...", NLI_MODEL_NAME)
nli_tokenizer = AutoTokenizer.from_pretrained(NLI_MODEL_NAME)
nli_model = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL_NAME)
nli_model.to(DEVICE).eval()
if HAS_CUDA:
    nli_model.half()


def _label_index(fragment: str) -> int:
    """Trova l'indice della classe NLI il cui nome contiene `fragment`."""
    for idx, name in nli_model.config.id2label.items():
        if fragment in name.lower():
            return int(idx)
    raise RuntimeError(f"Etichetta NLI '{fragment}' non trovata in {nli_model.config.id2label}")


ENTAIL_IDX = _label_index("entail")
CONTRA_IDX = _label_index("contradict")


# --------------------------------------------------------------------------- #
# Unita' di trascrizione
# --------------------------------------------------------------------------- #


@dataclass
class Unit:
    """Una frase con i suoi tempi reali, presi dai word-timestamp."""

    text: str
    start: float
    end: float


_SENTENCE_END = re.compile(r"[.!?]$")


def transcribe_units(audio_bytes: bytes) -> list[Unit]:
    """Trascrive e restituisce unita' a livello di frase con timestamp stretti.

    I timestamp dei segmenti Whisper sono troppo grossolani per la tIoU: si usano
    i word-timestamp per tagliare sulle frasi e per far partire/finire lo span
    sulla parola giusta.
    """
    with tempfile.NamedTemporaryFile(suffix=".mp3") as tmp:
        tmp.write(audio_bytes)
        tmp.flush()
        segments, _ = asr_model.transcribe(
            tmp.name,
            language="en",
            word_timestamps=True,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 400},
            condition_on_previous_text=False,  # evita i loop di ripetizione
            beam_size=5,
            initial_prompt=INITIAL_PROMPT,
        )
        segments = list(segments)

    units: list[Unit] = []
    buf_words: list[str] = []
    buf_start: Optional[float] = None
    buf_end: Optional[float] = None

    def flush() -> None:
        nonlocal buf_words, buf_start, buf_end
        if buf_words and buf_start is not None and buf_end is not None:
            text = " ".join(w.strip() for w in buf_words).strip()
            if text:
                units.append(Unit(text=text, start=float(buf_start), end=float(buf_end)))
        buf_words, buf_start, buf_end = [], None, None

    for seg in segments:
        words = getattr(seg, "words", None)
        if not words:
            # Fallback: nessun word-timestamp, si usa il segmento intero.
            flush()
            text = (seg.text or "").strip()
            if text:
                units.append(Unit(text=text, start=float(seg.start), end=float(seg.end)))
            continue

        for w in words:
            token = (w.word or "").strip()
            if not token:
                continue
            if buf_start is None:
                buf_start = w.start
            buf_end = w.end
            buf_words.append(token)

            too_long = (buf_end - buf_start) > 12.0 or len(buf_words) > 45
            if _SENTENCE_END.search(token) or too_long:
                flush()

    flush()
    return units


@dataclass
class Window:
    """Un candidato: una o piu' unita' consecutive."""

    text: str
    start: float
    end: float
    first: int
    last: int
    units: Sequence[Unit] = field(default_factory=tuple)


def build_windows(units: Sequence[Unit], params: Params) -> list[Window]:
    windows: list[Window] = []
    for i in range(len(units)):
        for k in range(1, params.max_window + 1):
            j = i + k - 1
            if j >= len(units):
                break
            chunk = units[i : j + 1]
            start, end = chunk[0].start, chunk[-1].end
            if end - start > params.max_window_seconds:
                break
            windows.append(
                Window(
                    text=" ".join(u.text for u in chunk),
                    start=start,
                    end=end,
                    first=i,
                    last=j,
                    units=tuple(chunk),
                )
            )
    return windows


# --------------------------------------------------------------------------- #
# Da domanda a ipotesi NLI
# --------------------------------------------------------------------------- #

_TAG_SUFFIX = re.compile(
    r",\s*(right|correct|yes|no|isn't it|is it|wasn't it|was it|didn't (he|she|it|they)|"
    r"did (he|she|it|they)|doesn't it|does it|won't (he|she|it|they)|will (he|she|it|they)|"
    r"haven't (he|she|it|they)|hasn't it|aren't (they|we|you)|weren't (they|we|you))\s*\??$",
    re.IGNORECASE,
)

_BE_AUX = {"is", "are", "was", "were"}
_MODALS = {"should", "will", "would", "can", "could", "might", "must", "shall", "may"}
_DO_AUX = {"do", "does", "did"}
_HAVE_AUX = {"has", "have", "had"}


def question_to_hypotheses(question: str) -> list[str]:
    """Produce 1-3 parafrasi dichiarative della domanda.

    Non e' un parser: e' un insieme di regole per i pattern che ricorrono in
    questo dataset. Si tengono piu' varianti e si prende il punteggio migliore,
    cosi' una riscrittura sbagliata non affonda la domanda.
    """
    q = question.strip()
    tag = _TAG_SUFFIX.search(q)
    if tag:
        # Tag question: la parte prima della virgola e' gia' dichiarativa.
        base = q[: tag.start()].strip().rstrip(",")
        return _dedupe([base, q.rstrip("?")])

    plain = q.rstrip("?").strip()
    tokens = plain.split()
    if not tokens:
        return [plain]

    head = tokens[0].lower()
    rest = tokens[1:]
    variants: list[str] = []

    if head in _MODALS and rest:
        # "Should the daily dose be 100 mg" -> "the daily dose is 100 mg"
        body = list(rest)
        for idx, tok in enumerate(body):
            if tok.lower() == "be":
                body[idx] = "is"
                break
        variants.append(" ".join(body))
        # "Will the treatment last two weeks" -> "the treatment will last two weeks"
        if len(rest) >= 2:
            variants.append(_insert_after_subject(rest, head))

    elif head in _BE_AUX and rest:
        # "Is the medicine to be taken after a meal" -> "the medicine is to be taken..."
        variants.append(_insert_after_subject(rest, head))

    elif head in _DO_AUX and rest:
        # "Did the doctor prescribe X" -> "the doctor prescribed X" (approssimato)
        variants.append(" ".join(rest))

    elif head in _HAVE_AUX and rest:
        variants.append(_insert_after_subject(rest, head))

    variants.append(plain)
    return _dedupe(variants)


_SUBJECT_STOP = {
    "is", "are", "was", "were", "be", "been", "to", "of", "in", "on", "at", "for",
    "with", "after", "before", "during", "and", "or", "that", "which",
}


def _insert_after_subject(rest: Sequence[str], aux: str) -> str:
    """Inserisce l'ausiliare dopo il soggetto, stimato in modo grezzo.

    Il soggetto e' la sequenza iniziale fino al primo token "post-soggetto"
    (preposizione, verbo di appoggio, congiunzione), con un tetto di 5 token.
    """
    cut = min(len(rest), 5)
    for idx, tok in enumerate(rest):
        if idx == 0:
            continue
        if tok.lower() in _SUBJECT_STOP:
            cut = idx
            break
    subject = list(rest[:cut])
    tail = list(rest[cut:])
    return " ".join(subject + [aux] + tail).strip()


def _dedupe(items: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        norm = " ".join(item.split())
        key = norm.lower()
        if norm and key not in seen:
            seen.add(key)
            out.append(norm)
    return out


# --------------------------------------------------------------------------- #
# Guardia numerica
# --------------------------------------------------------------------------- #

_NUM_WORDS = {
    "zero": 0, "one": 1, "a": 1, "an": 1, "two": 2, "three": 3, "four": 4,
    "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
    "seventy": 70, "eighty": 80, "ninety": 90, "hundred": 100, "thousand": 1000,
    "half": 0.5, "once": 1, "twice": 2,
}

_UNIT_ALIASES = {
    "cm": "cm", "centimetre": "cm", "centimetres": "cm", "centimeter": "cm", "centimeters": "cm",
    "mm": "mm", "millimetre": "mm", "millimetres": "mm",
    "kg": "kg", "kilogram": "kg", "kilograms": "kg",
    "mg": "mg", "milligram": "mg", "milligrams": "mg",
    "mcg": "mcg", "microgram": "mcg", "micrograms": "mcg", "ug": "mcg",
    "g": "g", "gram": "g", "grams": "g",
    "ml": "ml", "millilitre": "ml", "millilitres": "ml", "milliliter": "ml", "milliliters": "ml",
    "day": "day", "days": "day",
    "week": "week", "weeks": "week",
    "month": "month", "months": "month",
    "year": "year", "years": "year",
    "hour": "hour", "hours": "hour",
    "time": "time", "times": "time",
    "tablet": "tablet", "tablets": "tablet", "pill": "tablet", "pills": "tablet",
    "drop": "drop", "drops": "drop",
    "percent": "percent", "%": "percent",
}

_QUANT_RE = re.compile(
    r"(?P<num>\d+(?:[.,]\d+)?|[a-z]+)[\s-]*(?P<unit>%|[a-z]+)",
    re.IGNORECASE,
)


def extract_quantities(text: str) -> dict[str, set[float]]:
    """Restituisce {unita' canonica: {valori}} trovate nel testo."""
    found: dict[str, set[float]] = {}
    lowered = text.lower().replace("-", " ")

    # "twice daily" / "once a day": frequenza senza unita' esplicita
    for word, value in (("once", 1.0), ("twice", 2.0)):
        if re.search(rf"\b{word}\b\s+(a|per|every)?\s*(day|daily)", lowered):
            found.setdefault("time", set()).add(value)

    for match in _QUANT_RE.finditer(lowered):
        raw_num = match.group("num")
        raw_unit = match.group("unit")
        unit = _UNIT_ALIASES.get(raw_unit)
        if unit is None:
            continue
        try:
            value = float(raw_num.replace(",", "."))
        except ValueError:
            value = _NUM_WORDS.get(raw_num, None)
            if value is None:
                continue
        found.setdefault(unit, set()).add(float(value))
    return found


def numeric_conflict(question: str, context: str, tolerance: float) -> bool:
    """True se la domanda cita una quantita' che il contesto contraddice.

    Gli NLI sbagliano sistematicamente sui numeri, ed e' esattamente dove vivono
    gli hard negative. La guardia scatta solo quando il contesto parla della
    stessa unita': se non ne parla affatto, non si conclude nulla.
    """
    q_quant = extract_quantities(question)
    if not q_quant:
        return False
    c_quant = extract_quantities(context)

    for unit, q_values in q_quant.items():
        c_values = c_quant.get(unit)
        if not c_values:
            continue
        for qv in q_values:
            if any(abs(qv - cv) <= tolerance for cv in c_values):
                break
        else:
            return True
    return False


# --------------------------------------------------------------------------- #
# NLI
# --------------------------------------------------------------------------- #


@torch.inference_mode()
def nli_scores(pairs: Sequence[tuple[str, str]], batch_size: int = 16) -> np.ndarray:
    """P(entailment) - P(contradiction) per ogni coppia (premessa, ipotesi)."""
    if not pairs:
        return np.zeros(0, dtype=np.float32)

    out: list[np.ndarray] = []
    for i in range(0, len(pairs), batch_size):
        chunk = pairs[i : i + batch_size]
        encoded = nli_tokenizer(
            [p for p, _ in chunk],
            [h for _, h in chunk],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=384,
        ).to(DEVICE)
        logits = nli_model(**encoded).logits.float()
        probs = torch.softmax(logits, dim=-1)
        margin = probs[:, ENTAIL_IDX] - probs[:, CONTRA_IDX]
        out.append(margin.cpu().numpy())
    return np.concatenate(out)


# --------------------------------------------------------------------------- #
# Risposta a una conversazione
# --------------------------------------------------------------------------- #


@dataclass
class Answer:
    value: bool
    start: Optional[float]
    end: Optional[float]
    # diagnostica, usata da tune.py
    similarity: float = 0.0
    margin: float = 0.0
    reason: str = ""


def _embed(texts: Sequence[str], is_query: bool) -> np.ndarray:
    prefix = "Represent this sentence for searching relevant passages: " if is_query else ""
    vectors = embedder.encode(
        [prefix + t for t in texts],
        convert_to_numpy=True,
        normalize_embeddings=True,
        batch_size=64,
        show_progress_bar=False,
    )
    return vectors


def answer_questions(
    units: Sequence[Unit],
    questions: Sequence[str],
    params: Params = PARAMS,
    deadline: Optional[float] = None,
) -> list[Answer]:
    """Risponde a tutte le domande contro un'unica trascrizione."""
    if not units:
        return [Answer(True, None, None, reason="no_transcript") for _ in questions]

    windows = build_windows(units, params)
    if not windows:
        return [Answer(True, None, None, reason="no_windows") for _ in questions]

    win_vecs = _embed([w.text for w in windows], is_query=False)
    q_vecs = _embed(list(questions), is_query=True)
    sims = q_vecs @ win_vecs.T  # (n_questions, n_windows), gia' normalizzati

    answers: list[Answer] = []
    for qi, question in enumerate(questions):
        if deadline is not None and time.monotonic() > deadline:
            answers.append(Answer(True, None, None, reason="deadline"))
            continue
        try:
            answers.append(_answer_one(question, windows, sims[qi], params))
        except Exception:
            logger.exception("Errore sulla domanda: %s", question)
            answers.append(Answer(True, None, None, reason="error"))
    return answers


def _answer_one(
    question: str,
    windows: Sequence[Window],
    sim_row: np.ndarray,
    params: Params,
) -> Answer:
    top_idx = np.argsort(-sim_row)[: params.top_n]
    best_sim = float(sim_row[top_idx[0]])

    if best_sim < params.sim_floor:
        # Nessun passaggio somiglia nemmeno vagamente: off_topic.
        return Answer(False, None, None, similarity=best_sim, reason="off_topic")

    hypotheses = question_to_hypotheses(question)
    pairs: list[tuple[str, str]] = []
    index: list[tuple[int, int]] = []
    for wi in top_idx:
        for hi, hyp in enumerate(hypotheses):
            pairs.append((windows[wi].text, hyp))
            index.append((int(wi), hi))

    margins = nli_scores(pairs)
    best = int(np.argmax(margins))
    best_window = windows[index[best][0]]
    best_hyp = hypotheses[index[best][1]]
    best_margin = float(margins[best])

    if params.numeric_guard and numeric_conflict(
        question, best_window.text, params.numeric_tolerance
    ):
        return Answer(
            False, None, None, similarity=best_sim, margin=best_margin,
            reason="numeric_conflict",
        )

    if best_margin < params.theta:
        return Answer(
            False, None, None, similarity=best_sim, margin=best_margin,
            reason="nli_negative",
        )

    start, end = _refine_span(best_window, best_hyp, params)
    return Answer(True, start, end, similarity=best_sim, margin=best_margin, reason="yes")


def _refine_span(window: Window, hypothesis: str, params: Params) -> tuple[float, float]:
    """Restringe lo span alla sotto-finestra che sostiene davvero l'ipotesi.

    La finestra larga serve a decidere; restituirla intera e' il modo piu' rapido
    di buttare via la tIoU, perche' il denominatore cresce e il numeratore no.
    """
    units = list(window.units)
    start, end = window.start, window.end

    if params.refine_span and len(units) > 1:
        candidates: list[tuple[int, int]] = []
        for i in range(len(units)):
            for j in range(i, len(units)):
                candidates.append((i, j))
        pairs = [(" ".join(u.text for u in units[i : j + 1]), hypothesis) for i, j in candidates]
        margins = nli_scores(pairs)
        # A parita' sostanziale di supporto si preferisce lo span piu' corto.
        best_value = float(np.max(margins))
        tolerance = 0.15
        best_pick = None
        best_len = None
        for (i, j), margin in zip(candidates, margins):
            if margin >= best_value - tolerance:
                span_len = units[j].end - units[i].start
                if best_len is None or span_len < best_len:
                    best_len, best_pick = span_len, (i, j)
        if best_pick is not None:
            i, j = best_pick
            start, end = units[i].start, units[j].end

    start = max(0.0, start - params.span_pad_seconds)
    end = end + params.span_pad_seconds

    if end - start < params.min_span_seconds:
        centre = (start + end) / 2.0
        half = params.min_span_seconds / 2.0
        start = max(0.0, centre - half)
        end = centre + half

    return round(float(start), 2), round(float(end), 2)


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #


def predict(request: ASRQuestionRequestDto) -> ASRQuestionResponseDto:
    started = time.monotonic()
    deadline = started + PARAMS.soft_deadline_seconds

    n = len(request.questions)
    try:
        audio_bytes = decode_audio(request.audio_base64)
        duration = audio_duration_seconds(audio_bytes)
        logger.info(
            "%s (%.1f s, %.1f MB): %d domande",
            request.audio_filename,
            duration if duration is not None else float("nan"),
            len(audio_bytes) / 1e6,
            n,
        )
    except Exception:
        logger.exception("Audio non decodificabile: rispondo a caso.")
        return ASRQuestionResponseDto(
            answers=[True] * n, evidence_start=[None] * n, evidence_end=[None] * n
        )

    try:
        units = transcribe_units(audio_bytes)
        logger.info("Trascritte %d unita' in %.1f s", len(units), time.monotonic() - started)
    except Exception:
        logger.exception("Trascrizione fallita: rispondo a caso.")
        units = []

    try:
        answers = answer_questions(units, list(request.questions), PARAMS, deadline)
    except Exception:
        logger.exception("Fase di risposta fallita: rispondo a caso.")
        answers = [Answer(True, None, None) for _ in range(n)]

    # Le tre liste devono avere esattamente la lunghezza giusta: una lunghezza
    # sbagliata costa l'intera conversazione, risposte comprese.
    while len(answers) < n:
        answers.append(Answer(True, None, None))
    answers = answers[:n]

    logger.info(
        "%s completata in %.1f s (%d si')",
        request.audio_filename,
        time.monotonic() - started,
        sum(1 for a in answers if a.value),
    )

    return ASRQuestionResponseDto(
        answers=[bool(a.value) for a in answers],
        evidence_start=[a.start for a in answers],
        evidence_end=[a.end for a in answers],
    )


# --------------------------------------------------------------------------- #
# Tuning offline (non tocca l'endpoint: gira solo con `python example.py ...`)
#
#   python example.py --spans        # durata degli span annotati
#   python example.py --transcribe   # popola la cache ASR (lento, una volta)
#   python example.py --report       # score con i parametri correnti
#   python example.py --grid --only theta sim_floor
#
# api.py fa `from example import predict`, quindi nulla di qui sotto viene
# eseguito in produzione.
# --------------------------------------------------------------------------- #

import argparse
import csv
import itertools
import json
from dataclasses import asdict, replace
from pathlib import Path

DATA_DIR = Path("data")
CSV_PATH = DATA_DIR / "question_train.csv"
AUDIO_DIR = DATA_DIR / "audio"
CACHE_PATH = Path("cache/transcripts.json")

ACCURACY_WEIGHT = 0.4
TIOU_WEIGHT = 0.6

GRID = {
    "theta": [-0.5, -0.3, -0.2, -0.1, 0.0, 0.1, 0.3],
    "sim_floor": [0.20, 0.25, 0.30, 0.35, 0.40],
    "max_window": [2, 3, 4],
    "top_n": [3, 5],
    "numeric_guard": [True, False],
    "min_span_seconds": [0.5, 1.0, 1.5, 2.5],
}

def _load_rows() -> list[dict]:
    with CSV_PATH.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for row in rows:
        row["label"] = int(row["label"])
        for key in ("evidence_start", "evidence_end"):
            value = (row.get(key) or "").strip()
            row[key] = float(value) if value else None
    return rows


def _group_by_conversation(rows: list[dict]) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = {}
    for row in rows:
        grouped.setdefault(row["transcript_id"], []).append(row)
    return grouped


def _build_cache() -> None:
    grouped = _group_by_conversation(_load_rows())
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    cache: dict[str, list[dict]] = {}
    if CACHE_PATH.exists():
        cache = json.loads(CACHE_PATH.read_text(encoding="utf-8"))

    for idx, transcript_id in enumerate(sorted(grouped), start=1):
        if transcript_id in cache:
            continue
        audio_path = AUDIO_DIR / f"conversation_{transcript_id}.mp3"
        if not audio_path.exists():
            print(f"  manca {audio_path}")
            continue
        t0 = time.monotonic()
        units = transcribe_units(audio_path.read_bytes())
        cache[transcript_id] = [asdict(u) for u in units]
        CACHE_PATH.write_text(json.dumps(cache), encoding="utf-8")
        print(
            f"[{idx}/{len(grouped)}] {transcript_id}: {len(units)} unita' "
            f"in {time.monotonic() - t0:.1f} s"
        )
    print(f"Cache in {CACHE_PATH} ({len(cache)} conversazioni)")


def _load_cache() -> dict[str, list[Unit]]:
    if not CACHE_PATH.exists():
        raise SystemExit("Cache assente: lancia prima `python example.py --transcribe`")
    raw = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
    return {key: [Unit(**u) for u in units] for key, units in raw.items()}


def _tiou(pred: tuple[Optional[float], Optional[float]], gold: tuple[float, float]) -> float:
    ps, pe = pred
    if ps is None or pe is None or pe <= ps:
        return 0.0
    gs, ge = gold
    overlap = max(0.0, min(pe, ge) - max(ps, gs))
    union = max(pe, ge) - min(ps, gs)
    return overlap / union if union > 0 else 0.0


def _evaluate(params: Params, cache, grouped, verbose: bool = False) -> dict:
    correct = total = 0
    per_type: dict[str, list[int]] = {}
    tious: list[float] = []
    answered_yes: list[float] = []
    missing_spans = 0

    for transcript_id, rows in sorted(grouped.items()):
        units = cache.get(transcript_id)
        if units is None:
            continue
        answers = answer_questions(units, [r["question"] for r in rows], params)

        for row, ans in zip(rows, answers):
            gold_yes = row["label"] == 1
            ok = ans.value == gold_yes
            correct += int(ok)
            total += 1
            bucket = per_type.setdefault(row["question_type"], [0, 0])
            bucket[0] += int(ok)
            bucket[1] += 1

            if gold_yes and row["evidence_start"] is not None:
                score = 0.0
                if ans.value and ans.start is not None:
                    score = _tiou(
                        (ans.start, ans.end),
                        (row["evidence_start"], row["evidence_end"]),
                    )
                    answered_yes.append(score)
                else:
                    missing_spans += 1
                tious.append(score)

            if verbose and not ok:
                print(
                    f"  X {row['question_type']:<14} {row['question'][:66]!r} "
                    f"sim={ans.similarity:.2f} margin={ans.margin:.2f} {ans.reason}"
                )

    accuracy = correct / total if total else 0.0
    mean_tiou = sum(tious) / len(tious) if tious else 0.0
    return {
        "accuracy": accuracy,
        "mean_tiou": mean_tiou,
        "score": ACCURACY_WEIGHT * accuracy + TIOU_WEIGHT * mean_tiou,
        "per_type": {k: v[0] / v[1] for k, v in per_type.items()},
        "per_type_counts": per_type,
        "missing_spans": missing_spans,
        "tiou_when_yes": sum(answered_yes) / len(answered_yes) if answered_yes else 0.0,
        "n_annotated": len(tious),
    }


def _print_report(result: dict) -> None:
    print("\nAccuracy by question type")
    for name in ("positive", "hard_negative", "off_topic"):
        if name in result["per_type_counts"]:
            ok, n = result["per_type_counts"][name]
            print(f"  {name:<20} {ok / n:.3f}  ({ok}/{n})")
    print("\nEvidence localization")
    print(f"  mean tIoU              {result['mean_tiou']:.3f}  (over {result['n_annotated']})")
    print(f"  no span returned       {result['missing_spans']}")
    print(f"  tIoU when answered yes {result['tiou_when_yes']:.3f}")
    print(f"\nAccuracy:  {result['accuracy']:.3f}")
    print(f"Mean tIoU: {result['mean_tiou']:.3f}")
    print(f"Score:     {result['score']:.3f}")


def _span_stats() -> None:
    rows = [
        r for r in _load_rows()
        if r["evidence_start"] is not None and r["evidence_end"] is not None
    ]
    durations = sorted(r["evidence_end"] - r["evidence_start"] for r in rows)
    if not durations:
        print("Nessuna annotazione trovata.")
        return

    def pct(p: float) -> float:
        return durations[min(len(durations) - 1, int(p * len(durations)))]

    print(f"Span annotati: {len(durations)}")
    print(f"  min      {durations[0]:.2f} s")
    print(f"  p10      {pct(0.10):.2f} s")
    print(f"  mediana  {pct(0.50):.2f} s")
    print(f"  p90      {pct(0.90):.2f} s")
    print(f"  max      {durations[-1]:.2f} s")
    print(f"  media    {sum(durations) / len(durations):.2f} s")


def _grid_search(cache, grouped, keys: Optional[list[str]] = None) -> None:
    keys = keys or list(GRID)
    combos = list(itertools.product(*(GRID[k] for k in keys)))
    print(f"{len(combos)} combinazioni\n")

    results = []
    for values in combos:
        params = replace(PARAMS, **dict(zip(keys, values)))
        res = _evaluate(params, cache, grouped)
        results.append((res["score"], dict(zip(keys, values)), res))
        label = " ".join(f"{k}={v}" for k, v in zip(keys, values))
        print(
            f"score={res['score']:.3f}  acc={res['accuracy']:.3f}  "
            f"tIoU={res['mean_tiou']:.3f}  |  {label}"
        )

    results.sort(key=lambda r: -r[0])
    print("\n--- migliori 5 ---")
    for score, combo, res in results[:5]:
        print(f"{score:.3f}  {combo}")
        print(f"       {', '.join(f'{k}={v:.3f}' for k, v in res['per_type'].items())}")


def _main() -> None:
    parser = argparse.ArgumentParser(description="Tuning offline della pipeline")
    parser.add_argument("--transcribe", action="store_true")
    parser.add_argument("--grid", action="store_true")
    parser.add_argument("--spans", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--only", nargs="*")
    args = parser.parse_args()

    if args.spans:
        _span_stats()
        return
    if args.transcribe:
        _build_cache()
        return

    grouped = _group_by_conversation(_load_rows())
    cache = _load_cache()
    if args.grid:
        _grid_search(cache, grouped, args.only)
    else:
        _print_report(_evaluate(PARAMS, cache, grouped, verbose=args.verbose))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    _main()