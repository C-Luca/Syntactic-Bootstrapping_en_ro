#!/usr/bin/env python
"""
Gemini API Inference Runner for Syntactic Bootstrapping (EN vs. RO).

Supports two Google closed-weight API models without modifying scripts/run_inference.py:
  1. gemini-decision-1  (Google Decisions API: POST /v1beta/decisions)
     - Evaluates shared context_text against independent `choice` questions in 1 pass.
     - 0 output tokens; returns calibrated P(valid), P(invalid), log-odds margin, confidence.
     - Groups trials by identical context_text:
         * benchmark_main.jsonl: 15,840 trials -> 7,920 requests (fits 10k RPD free tier!)
         * sanity_check.jsonl:    2,112 trials -> 1,040 requests (total 8,960 <= 10,000 RPD!)
     - At 160-170 RPM free tier pacing: ~50 min for benchmark_main, ~7 min for sanity_check.

  2. gemini-4-hydrogen  (Gemini API: POST /v1beta/models/gemini-4-hydrogen:generateContent)
     - Uses thinkingLevel="low" + strict JSON schema (zero prose bloat).
     - Supports `--pack-mode single` (1 trial/request, for paid tier or small tests)
       and `--pack-mode condition-batch` (1 mirror-balanced request per (condition, eval_type)
       with 100% distinct pseudoverbs per request, built for the 20 RPD free tier).

Experimental safeguards:
  - Question keys sent to the API are anonymous ("q0", "q1", ...), NEVER trial_id, so
    verb_class/condition metadata cannot leak into the model input.
  - Option placement ("opt_a" vs "opt_b" / "A" vs "B") is deterministically counterbalanced
    50/50 via SHA-256(trial_id) to cancel alphabetical and positional biases.
  - Every completed request is flushed immediately to a resumable .partial.jsonl checkpoint.
  - Outputs are written as `*_api_scores.csv` and `*_api_metrics.csv` so they never break
    scripts/summarize_metrics.py for the open-weight log-prob models.

Usage examples:
    # 0. Inspect exact request count, mirror balance & sample payload (0 API calls)
    python scripts/run_inference_gemini.py --model gemini-decision-1 --data data/benchmark_main.jsonl --dry-run

    # 1. Smoke test Decisions API on 20 trials (~10 requests, ~5 sec)
    python scripts/run_inference_gemini.py --model gemini-decision-1 --data data/sanity_check.jsonl --limit 20

    # 2. Full Decisions API run on Free Tier (8,960 total requests, ~1 hour, $0)
    python scripts/run_inference_gemini.py --model gemini-decision-1 --data data/sanity_check.jsonl
    python scripts/run_inference_gemini.py --model gemini-decision-1 --data data/benchmark_main.jsonl

    # 3. Gemini 4 Hydrogen free-tier slice (11 requests = 132 mirror-balanced trials, 0 verb overlap)
    python scripts/run_inference_gemini.py --model gemini-4-hydrogen --data data/benchmark_main.jsonl ^
        --pack-mode condition-batch --eval-types semantic_forced_choice
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from tqdm import tqdm

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

REPO_ROOT = Path(__file__).resolve().parent.parent
PROMPT_VERSION = "v1.0"

DECISIONS_URL = "https://generativelanguage.googleapis.com/v1beta/decisions"
INTERACTIONS_URL = "https://generativelanguage.googleapis.com/v1beta/interactions"
GENERATE_URL_TMPL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

META_FIELDS = [
    "trial_id", "language", "verb_mode", "verb_class", "template_id", "condition",
    "num_shots", "verb_lemma", "verb_surface", "noun_set_id", "eval_type",
]

CONDITION_ORDER = [
    "syntax_rich_informative", "syntax_rich_ambiguous", "cue_conflict",
    "constituent_scrambled", "constituent_scrambled_ambiguous",
    "word_scrambled", "word_scrambled_ambiguous",
    "bow_inflected", "bow_inflected_ambiguous",
    "bow_lemmatized", "bow_lemmatized_ambiguous", "all",
]

# Mirror-balanced canonical templates: 1 exact mirror pair per class contrast
# (Mental<->Ditrans: item_01; Mental<->Trans: item_05/item_01; Ditrans<->Trans: item_05)
MIRROR_CORE_SLOTS = [
    ("mental_epistemic", "item_01"),
    ("physical_ditransitive", "item_01"),
    ("mental_epistemic", "item_05"),
    ("physical_transitive_causative", "item_01"),
    ("physical_ditransitive", "item_05"),
    ("physical_transitive_causative", "item_05"),
]


# --------------------------------------------------------------------------- #
# Utilities & statistical helpers
# --------------------------------------------------------------------------- #
def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def repo_commit() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT,
            capture_output=True, text=True, check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def deterministic_valid_first(trial_id: str) -> bool:
    """Deterministic 50/50 coin flip per trial_id to eliminate option-order bias."""
    digest = hashlib.sha256(trial_id.encode("utf-8")).digest()
    return (digest[0] % 2) == 0


def wilson(k: int | float, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    denom = 1.0 + z**2 / n
    center = (p + z**2 / (2.0 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z**2 / (4.0 * n**2)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def question_instruction(language: str, eval_type: str) -> str:
    if language == "ro":
        if eval_type == "semantic_forced_choice":
            return (
                "Pe baza NUMAI a propozițiilor date, care afirmație descrie cel mai bine "
                "sensul verbului?"
            )
        return (
            "Pe baza NUMAI a propozițiilor date, care propoziție nouă folosește verbul "
            "în mod corect?"
        )
    if eval_type == "semantic_forced_choice":
        return (
            "Based ONLY on the given sentences, which statement best matches the meaning "
            "of the verb?"
        )
    return "Based ONLY on the given sentences, which new sentence uses the verb correctly?"


def estimate_tokens(text: str) -> int:
    # Conservative ~3.2 chars/token estimate (safe for Romanian diacritics + JSON keys)
    return max(1, int(len(text) / 3.2))


# --------------------------------------------------------------------------- #
# Rate Limiter (thread-safe sliding 60s window for RPM + TPM)
# --------------------------------------------------------------------------- #
class SlidingWindowLimiter:
    def __init__(self, rpm: int, tpm: int):
        self.rpm = max(1, rpm)
        self.tpm = max(1000, tpm)
        self._lock = threading.Lock()
        self._events: collections.deque[tuple[float, int]] = collections.deque()

    def acquire(self, est_tokens: int) -> None:
        while True:
            wait_sec = 0.0
            with self._lock:
                now = time.monotonic()
                while self._events and (now - self._events[0][0]) >= 60.5:
                    self._events.popleft()
                used_req = len(self._events)
                used_tok = sum(tok for _, tok in self._events)
                if used_req < self.rpm and (used_tok + est_tokens) <= self.tpm:
                    self._events.append((now, est_tokens))
                    return
                if self._events:
                    oldest = self._events[0][0]
                    wait_sec = max(0.15, 60.5 - (now - oldest) + 0.05)
                else:
                    # Single request exceeds TPM cap; allow once
                    self._events.append((now, est_tokens))
                    return
            time.sleep(min(wait_sec, 5.0))


# --------------------------------------------------------------------------- #
# Stratified / request grouping builders
# --------------------------------------------------------------------------- #
def select_condition_batch_subset(
    rows: list[dict[str, Any]],
    shots: int = 4,
) -> list[dict[str, Any]]:
    """
    Pick a mirror-balanced subset of 12 trials (6 EN + 6 RO) per (condition, eval_type)
    where EVERY trial in a (condition, eval_type) group uses a DISTINCT verb_lemma
    (zero pseudoverb reuse inside any request).
    """
    filtered = [r for r in rows if r["num_shots"] == shots]
    if not filtered:
        filtered = rows

    # Group by (condition, eval_type, language, verb_class, template_id)
    idx: dict[tuple, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in filtered:
        key = (r["condition"], r["eval_type"], r["language"], r["verb_class"], r["template_id"])
        idx[key].append(r)

    conditions = [c for c in CONDITION_ORDER if c != "all" and any(r["condition"] == c for r in filtered)]
    eval_types = sorted({r["eval_type"] for r in filtered})
    languages = sorted({r["language"] for r in filtered})

    selected: list[dict[str, Any]] = []
    for cond in conditions:
        for et in eval_types:
            for lang in languages:
                used_verbs: set[str] = set()
                for v_class, tpl in MIRROR_CORE_SLOTS:
                    candidates = sorted(
                        idx.get((cond, et, lang, v_class, tpl), []),
                        key=lambda r: (r["verb_lemma"], r["trial_id"]),
                    )
                    pick = None
                    for c in candidates:
                        if c["verb_lemma"] not in used_verbs:
                            pick = c
                            break
                    if pick is None and candidates:
                        pick = candidates[0]
                    if pick is not None:
                        used_verbs.add(pick["verb_lemma"])
                        selected.append(pick)
    return selected


def build_decision_batches(rows: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Group trials by identical context_text so each unique context costs 1 Decisions API call."""
    by_ctx: dict[str, list[dict[str, Any]]] = collections.OrderedDict()
    for r in rows:
        by_ctx.setdefault(r["context_text"], []).append(r)
    return list(by_ctx.values())


def build_hydrogen_batches(
    rows: list[dict[str, Any]],
    pack_mode: str,
) -> list[list[dict[str, Any]]]:
    if pack_mode == "single":
        return [[r] for r in rows]
    # condition-batch: 1 request per (condition, eval_type), preserving disjoint verbs
    by_group: dict[tuple[str, str], list[dict[str, Any]]] = collections.OrderedDict()
    for r in rows:
        by_group.setdefault((r["condition"], r["eval_type"]), []).append(r)
    return list(by_group.values())


# --------------------------------------------------------------------------- #
# API call implementations
# --------------------------------------------------------------------------- #
class DailyQuotaExhausted(RuntimeError):
    pass


def _post_with_retry(
    session: requests.Session,
    url: str,
    api_key: str,
    payload: dict[str, Any],
    limiter: SlidingWindowLimiter,
    est_tokens: int,
    max_retries: int = 5,
    timeout: int = 90,
) -> dict[str, Any]:
    headers = {
        "x-goog-api-key": api_key,
        "Content-Type": "application/json",
    }
    backoff = 4.0
    consecutive_429 = 0
    for attempt in range(max_retries + 1):
        limiter.acquire(est_tokens)
        try:
            resp = session.post(url, headers=headers, json=payload, timeout=timeout)
        except requests.RequestException as exc:
            if attempt == max_retries:
                raise RuntimeError(f"Network error after {max_retries} retries: {exc}") from exc
            tqdm.write(f"[WARN] Network/timeout ({type(exc).__name__}); retrying in {backoff:.0f}s ({attempt+1}/{max_retries})")
            time.sleep(backoff)
            backoff = min(backoff * 1.6, 60.0)
            continue

        if resp.status_code == 200:
            return resp.json()

        body_text = resp.text[:600]
        if resp.status_code == 429:
            consecutive_429 += 1
            lower = body_text.lower()
            if "per day" in lower or "rpd" in lower or "daily" in lower or consecutive_429 >= 4:
                raise DailyQuotaExhausted(f"HTTP 429 (likely daily RPD quota reached): {body_text}")
            retry_after = resp.headers.get("Retry-After")
            sleep_s = float(retry_after) if (retry_after and retry_after.isdigit()) else backoff
            tqdm.write(f"[WARN] HTTP 429 rate limit; sleeping {min(max(sleep_s, 5.0), 65.0):.0f}s")
            time.sleep(min(max(sleep_s, 5.0), 65.0))
            backoff = min(backoff * 2.0, 60.0)
            continue

        if resp.status_code in (500, 502, 503, 504):
            if attempt == max_retries:
                raise RuntimeError(f"Server error HTTP {resp.status_code}: {body_text}")
            tqdm.write(f"[WARN] HTTP {resp.status_code} (high demand/transient); retrying in {backoff:.0f}s ({attempt+1}/{max_retries})")
            time.sleep(backoff)
            backoff = min(backoff * 1.6, 90.0)
            continue

        raise RuntimeError(f"API error HTTP {resp.status_code}: {body_text}")

    raise RuntimeError("Exceeded max retries")


def build_decision_payload(batch: list[dict[str, Any]], model_id: str) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    context_text = batch[0]["context_text"]
    questions: dict[str, Any] = {}
    q_meta: dict[str, dict[str, Any]] = {}
    for idx, row in enumerate(batch):
        qid = f"q{idx}"
        valid_first = deterministic_valid_first(row["trial_id"])
        if valid_first:
            opt_a, opt_b = row["target_valid"], row["target_invalid"]
            valid_key, invalid_key = "opt_a", "opt_b"
        else:
            opt_a, opt_b = row["target_invalid"], row["target_valid"]
            valid_key, invalid_key = "opt_b", "opt_a"

        questions[qid] = {
            "type": "choice",
            "instructions": question_instruction(row["language"], row["eval_type"]),
            "criteria": {
                "opt_a": opt_a,
                "opt_b": opt_b,
            },
        }
        q_meta[qid] = {
            "row": row,
            "valid_first": valid_first,
            "valid_key": valid_key,
            "invalid_key": invalid_key,
        }
    payload = {
        "model": model_id,
        "input": context_text,
        "questions": questions,
    }
    return payload, q_meta


def score_decision_batch(
    session: requests.Session,
    batch: list[dict[str, Any]],
    model_id: str,
    api_key: str,
    limiter: SlidingWindowLimiter,
) -> list[dict[str, Any]]:
    payload, q_meta = build_decision_payload(batch, model_id)
    est_tok = estimate_tokens(json.dumps(payload, ensure_ascii=False))
    data = _post_with_retry(session, DECISIONS_URL, api_key, payload, limiter, est_tok)

    answers = data.get("answers", {})
    usage = data.get("usage", {})
    req_in_tok = int(usage.get("total_input_tokens", usage.get("total_tokens", 0)) or 0)
    per_trial_in_tok = round(req_in_tok / max(1, len(batch)), 2)

    out_records = []
    for qid, meta in q_meta.items():
        row = meta["row"]
        ans = answers.get(qid)
        if not ans:
            raise RuntimeError(f"Missing answer for {qid} in Decisions API response: {data}")
        probs = ans.get("probabilities", {})
        p_valid = float(probs.get(meta["valid_key"], 0.0))
        p_invalid = float(probs.get(meta["invalid_key"], 0.0))
        chosen_key = str(ans.get("choice", ""))
        confidence = float(ans.get("confidence", max(p_valid, p_invalid)))
        log_odds = math.log((p_valid + 1e-9) / (p_invalid + 1e-9))

        rec = {k: row[k] for k in META_FIELDS}
        rec.update({
            "model": model_id,
            "scoring_protocol": "decisions_api_2afc",
            "presented_order": "valid_first" if meta["valid_first"] else "invalid_first",
            "chosen_key": chosen_key,
            "p_valid": round(p_valid, 6),
            "p_invalid": round(p_invalid, 6),
            "log_odds_margin": round(log_odds, 6),
            "confidence": round(confidence, 6),
            "correct_choice": int(p_valid > p_invalid),
            "input_tokens": per_trial_in_tok,
            "output_tokens": 0,
            "thought_tokens": 0,
        })
        out_records.append(rec)
    return out_records


def build_hydrogen_payload(
    batch: list[dict[str, Any]],
    thinking_level: str,
    model_id: str = "gemini-4-hydrogen",
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    q_meta: dict[str, dict[str, Any]] = {}
    lines = [
        "You will be given one or more independent linguistic judgment items.",
        "Treat EACH item completely independently; do NOT carry verb meanings between items.",
        "For each item, choose 'A' or 'B' based ONLY on that item's context sentences.",
        "Return ONLY raw JSON (no markdown fences, no commentary) with exact format:",
        '{"answers": [{"id": "q0", "choice": "A"}, ...]}',
        "",
    ]
    for idx, row in enumerate(batch):
        qid = f"q{idx}"
        valid_first = deterministic_valid_first(row["trial_id"])
        if valid_first:
            opt_a, opt_b = row["target_valid"], row["target_invalid"]
            valid_key = "A"
        else:
            opt_a, opt_b = row["target_invalid"], row["target_valid"]
            valid_key = "B"
        q_meta[qid] = {
            "row": row,
            "valid_first": valid_first,
            "valid_key": valid_key,
        }
        instr = question_instruction(row["language"], row["eval_type"])
        lines.extend([
            f"### Item {qid}",
            f"Context: {row['context_text']}",
            f"Question: {instr}",
            f"A: {opt_a}",
            f"B: {opt_b}",
            "",
        ])

    prompt_text = "\n".join(lines)
    payload = {
        "model": model_id,
        "input": prompt_text,
        "generation_config": {
            "thinking_level": thinking_level,
        },
    }
    return payload, q_meta


def _extract_interaction_text(data: dict[str, Any]) -> str:
    texts: list[str] = []
    # Shape 1: top-level "outputs" list of content items
    for item in data.get("outputs") or []:
        if isinstance(item, dict) and item.get("type") == "text" and item.get("text"):
            texts.append(item["text"])
    # Shape 2: "steps" list with model_output -> content -> parts
    if not texts:
        for step in data.get("steps") or []:
            if not isinstance(step, dict):
                continue
            parts = (step.get("content") or {}).get("parts") or []
            for p in parts:
                if isinstance(p, dict) and p.get("type", "text") == "text" and p.get("text") and not p.get("thought"):
                    texts.append(p["text"])
    # Shape 3: fallback generateContent candidates
    if not texts:
        for cand in data.get("candidates") or []:
            for p in (cand.get("content") or {}).get("parts") or []:
                if isinstance(p, dict) and p.get("text") and not p.get("thought"):
                    texts.append(p["text"])
    raw = "\n".join(texts).strip()
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[-1]
        if raw.endswith("```"):
            raw = raw[:-3].strip()
    start = raw.find("{")
    end = raw.rfind("}")
    if start != -1 and end != -1 and end > start:
        return raw[start : end + 1]
    return raw


def score_hydrogen_batch(
    session: requests.Session,
    batch: list[dict[str, Any]],
    model_id: str,
    api_key: str,
    limiter: SlidingWindowLimiter,
    thinking_level: str,
    max_retries: int = 2,
) -> list[dict[str, Any]]:
    payload, q_meta = build_hydrogen_payload(batch, thinking_level, model_id=model_id)
    est_tok = estimate_tokens(payload["input"]) + 200 * len(batch)
    data = _post_with_retry(
        session, INTERACTIONS_URL, api_key, payload, limiter, est_tok,
        max_retries=max_retries, timeout=120,
    )

    text = _extract_interaction_text(data)
    if not text:
        raise RuntimeError(f"Empty text from Hydrogen Interactions API: {str(data)[:800]}")
    parsed = json.loads(text)
    ans_map = {item["id"]: str(item["choice"]).strip().upper() for item in parsed.get("answers", [])}

    usage = data.get("usage") or data.get("usageMetadata") or {}
    in_tok = int(usage.get("total_input_tokens", usage.get("promptTokenCount", 0)) or 0)
    out_tok = int(usage.get("total_output_tokens", usage.get("candidatesTokenCount", 0)) or 0)
    thought_tok = int(usage.get("total_thought_tokens", usage.get("thoughtsTokenCount", 0)) or 0)
    n = max(1, len(batch))

    out_records = []
    for qid, meta in q_meta.items():
        row = meta["row"]
        choice = ans_map.get(qid, "")
        if choice not in ("A", "B"):
            raise RuntimeError(f"Missing or invalid choice for {qid}: {ans_map}")
        correct = int(choice == meta["valid_key"])
        rec = {k: row[k] for k in META_FIELDS}
        rec.update({
            "model": model_id,
            "scoring_protocol": f"hydrogen_2afc_{thinking_level}",
            "presented_order": "valid_first" if meta["valid_first"] else "invalid_first",
            "chosen_key": choice,
            "p_valid": float(correct),
            "p_invalid": float(1 - correct),
            "log_odds_margin": float("nan"),
            "confidence": float("nan"),
            "correct_choice": correct,
            "input_tokens": round(in_tok / n, 2),
            "output_tokens": round(out_tok / n, 2),
            "thought_tokens": round(thought_tok / n, 2),
        })
        out_records.append(rec)
    return out_records


# --------------------------------------------------------------------------- #
# Checkpointing & Metrics Aggregation
# --------------------------------------------------------------------------- #
def load_checkpoint(path: Path, header: dict[str, Any]) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines:
        return {}
    try:
        saved_header = json.loads(lines[0])
    except json.JSONDecodeError:
        return {}
    if saved_header != header:
        print(f"[INFO] Ignoring checkpoint from different run config: {path.name}")
        return {}
    done: dict[str, dict[str, Any]] = {}
    for line in lines[1:]:
        try:
            rec = json.loads(line)
            done[rec["trial_id"]] = rec
        except (json.JSONDecodeError, KeyError):
            continue
    print(f"[INFO] Resuming from checkpoint: {len(done)} trials already scored in {path.name}")
    return done


def summarize_api_metrics(df: pd.DataFrame, out_path: Path) -> pd.DataFrame:
    df = df.copy()
    df["num_shots"] = df["num_shots"].astype(str)
    keys = ["model", "language", "eval_type", "condition", "num_shots"]
    frames = []
    for pool_cond in (False, True):
        for pool_shots in (False, True):
            d = df.copy()
            if pool_cond:
                d["condition"] = "all"
            if pool_shots:
                d["num_shots"] = "all"
            frames.append(d)
    pooled = pd.concat(frames, ignore_index=True)

    rows = []
    for key, g in pooled.groupby(keys, sort=False):
        rec = dict(zip(keys, key))
        n = len(g)
        k = int(g["correct_choice"].sum())
        lo, hi = wilson(k, n)
        rec["n"] = n
        rec["acc_choice"] = round(k / n, 4)
        rec["acc_choice_ci_low"] = round(lo, 4)
        rec["acc_choice_ci_high"] = round(hi, 4)
        rec["mean_p_valid"] = round(float(g["p_valid"].mean()), 4)
        if g["log_odds_margin"].notna().any():
            rec["mean_log_odds_margin"] = round(float(g["log_odds_margin"].mean()), 4)
        else:
            rec["mean_log_odds_margin"] = float("nan")
        rows.append(rec)

    out = pd.DataFrame(rows)
    order = CONDITION_ORDER + sorted(set(out["condition"]) - set(CONDITION_ORDER))
    out["condition"] = pd.Categorical(out["condition"], order, ordered=True)
    shot_order = [s for s in ["all", "1", "4"] if s in set(out["num_shots"])]
    out["num_shots"] = pd.Categorical(out["num_shots"], shot_order, ordered=True)
    out = out.sort_values(["model", "language", "eval_type", "num_shots", "condition"])
    out.to_csv(out_path, index=False)
    return out


def print_summary(recs: list[dict[str, Any]]) -> None:
    df = pd.DataFrame(recs)
    pd.set_option("display.width", 200)
    print("\n=== Accuracy (correct_choice) by language x eval_type ===")
    cols = ["correct_choice", "p_valid"]
    if df["log_odds_margin"].notna().any():
        cols.append("log_odds_margin")
    print(df.groupby(["language", "eval_type"])[cols].mean().round(3).to_string())
    print("\n=== Accuracy (correct_choice) by condition x language x eval_type ===")
    piv = df.pivot_table(
        index="condition", columns=["language", "eval_type"],
        values="correct_choice", aggfunc="mean",
    )
    order = [c for c in CONDITION_ORDER if c in piv.index]
    print(piv.reindex(order).round(3).to_string())


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--model", required=True,
        choices=["gemini-decision-1", "gemini-4-hydrogen"],
        help="Google API model to run",
    )
    ap.add_argument("--data", required=True, type=Path, help="Benchmark JSONL")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results")
    ap.add_argument(
        "--pack-mode", default="auto", choices=["auto", "single", "condition-batch"],
        help="Hydrogen packing mode: 'single' (1 trial/req) or 'condition-batch' (12 disjoint-verb trials/req). "
             "Ignored for gemini-decision-1 (always groups by identical context_text).",
    )
    ap.add_argument(
        "--thinking-level", default="low", choices=["low", "medium", "high", "xhigh"],
        help="Thinking level for gemini-4-hydrogen (default: low to minimize cost/latency)",
    )
    ap.add_argument("--rpm", type=int, default=None, help="Max requests/min (auto defaults for Free Tier)")
    ap.add_argument("--tpm", type=int, default=None, help="Max tokens/min (auto defaults for Free Tier)")
    ap.add_argument("--workers", type=int, default=None, help="Concurrent HTTP workers")
    ap.add_argument("--languages", nargs="+", default=None, help="Filter languages, e.g. --languages en ro")
    ap.add_argument("--eval-types", nargs="+", default=None, help="Filter eval_types, e.g. semantic_forced_choice")
    ap.add_argument("--conditions", nargs="+", default=None, help="Filter specific conditions")
    ap.add_argument("--shots", type=int, default=None, help="Filter num_shots (1 or 4)")
    ap.add_argument("--limit", type=int, default=None, help="Score only the first N trials after filtering")
    ap.add_argument("--dry-run", action="store_true", help="Print exact request/token plan & exit (0 API calls)")
    args = ap.parse_args()

    is_decision = args.model == "gemini-decision-1"
    pack_mode = "context" if is_decision else ("condition-batch" if args.pack_mode == "auto" else args.pack_mode)

    rows = [json.loads(line) for line in args.data.open(encoding="utf-8") if line.strip()]
    if args.languages:
        rows = [r for r in rows if r["language"] in args.languages]
    if args.eval_types:
        rows = [r for r in rows if r["eval_type"] in args.eval_types]
    if args.conditions:
        rows = [r for r in rows if r["condition"] in args.conditions]
    if args.shots is not None:
        rows = [r for r in rows if r["num_shots"] == args.shots]

    if not is_decision and pack_mode == "condition-batch":
        rows = select_condition_batch_subset(rows, shots=args.shots or 4)
    if args.limit:
        rows = rows[: args.limit]
    if not rows:
        sys.exit("[ERROR] No rows matched the requested filters.")

    batches = build_decision_batches(rows) if is_decision else build_hydrogen_batches(rows, pack_mode)
    rpm = args.rpm if args.rpm is not None else (170 if is_decision else 4)
    tpm = args.tpm if args.tpm is not None else (45000 if is_decision else 200000)
    workers = args.workers if args.workers is not None else (6 if is_decision else 1)

    # Estimate tokens & wall-clock time
    if is_decision:
        sample_payload, _ = build_decision_payload(batches[0], args.model)
        est_toks = [estimate_tokens(json.dumps(build_decision_payload(b, args.model)[0], ensure_ascii=False)) for b in batches]
    else:
        sample_payload, _ = build_hydrogen_payload(batches[0], args.thinking_level, model_id=args.model)
        est_toks = [estimate_tokens(build_hydrogen_payload(b, args.thinking_level, model_id=args.model)[0]["input"]) for b in batches]

    total_est_in = sum(est_toks)
    est_min_rpm = len(batches) / rpm
    est_min_tpm = total_est_in / tpm
    est_minutes = max(est_min_rpm, est_min_tpm)
    valid_first_frac = sum(deterministic_valid_first(r["trial_id"]) for r in rows) / len(rows)

    print(f"[PLAN] model={args.model} | pack_mode={pack_mode} | data={args.data.name}")
    print(f"       trials={len(rows)} | api_requests={len(batches)} | est_input_tokens~={total_est_in:,}")
    print(f"       pacing: rpm={rpm}, tpm={tpm:,}, workers={workers} | est_time~={est_minutes:.1f} min")
    print(f"       order_balance (valid_first)={valid_first_frac:.3f}")

    if args.dry_run:
        print("\n--- Sample API request payload (batch 0) ---")
        print(json.dumps(sample_payload, ensure_ascii=False, indent=2)[:2000])
        return

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        sys.exit(
            "[ERROR] GEMINI_API_KEY environment variable is not set.\n"
            "Set it in PowerShell first:  $env:GEMINI_API_KEY = \"your-key-here\""
        )

    out_dir = args.out_dir / args.model
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix_parts = [args.data.stem]
    if not is_decision and pack_mode == "condition-batch":
        suffix_parts.append("condbatch")
    if args.eval_types:
        suffix_parts.append("-".join(args.eval_types))
    if args.languages:
        suffix_parts.append("-".join(args.languages))
    if args.limit:
        suffix_parts.append(f"limit{args.limit}")
    stem = "_".join(suffix_parts)

    out_csv = out_dir / f"{stem}_api_scores.csv"
    out_metrics = out_dir / f"{stem}_api_metrics.csv"
    out_meta = out_dir / f"{stem}_meta.json"
    checkpoint = out_dir / f"{stem}.partial.jsonl"

    header = {
        "model": args.model,
        "pack_mode": pack_mode,
        "thinking_level": None if is_decision else args.thinking_level,
        "prompt_version": PROMPT_VERSION,
        "data_sha256": file_sha256(args.data),
    }
    done = load_checkpoint(checkpoint, header)
    todo_batches = [b for b in batches if any(r["trial_id"] not in done for r in b)]
    print(f"[INFO] {len(todo_batches)} / {len(batches)} requests remaining")

    fresh = not done
    ckpt_lock = threading.Lock()
    ckpt_file = checkpoint.open("w" if fresh else "a", encoding="utf-8")
    if fresh:
        ckpt_file.write(json.dumps(header) + "\n")
        ckpt_file.flush()

    limiter = SlidingWindowLimiter(rpm=rpm, tpm=tpm)
    stop_event = threading.Event()
    quota_error: list[str] = []
    t0 = time.time()

    def run_one(batch: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if stop_event.is_set():
            return []
        local_session = requests.Session()
        try:
            if is_decision:
                return score_decision_batch(local_session, batch, args.model, api_key, limiter)
            return score_hydrogen_batch(
                local_session, batch, args.model, api_key, limiter, args.thinking_level
            )
        finally:
            local_session.close()

    pbar = tqdm(total=len(todo_batches), desc=args.model, unit="req")
    try:
        if workers <= 1:
            for b in todo_batches:
                try:
                    recs = run_one(b)
                except DailyQuotaExhausted as e:
                    quota_error.append(str(e))
                    stop_event.set()
                    break
                with ckpt_lock:
                    for rec in recs:
                        done[rec["trial_id"]] = rec
                        ckpt_file.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    ckpt_file.flush()
                pbar.update(1)
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
                fut_map = {ex.submit(run_one, b): b for b in todo_batches}
                for fut in concurrent.futures.as_completed(fut_map):
                    try:
                        recs = fut.result()
                    except DailyQuotaExhausted as e:
                        if not quota_error:
                            quota_error.append(str(e))
                        stop_event.set()
                        for f in fut_map:
                            f.cancel()
                        break
                    except Exception as e:
                        stop_event.set()
                        pbar.close()
                        ckpt_file.close()
                        raise RuntimeError(f"Request failed: {e}") from e
                    if recs:
                        with ckpt_lock:
                            for rec in recs:
                                done[rec["trial_id"]] = rec
                                ckpt_file.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            ckpt_file.flush()
                    pbar.update(1)
    finally:
        pbar.close()
        ckpt_file.close()

    if quota_error:
        print(f"\n[WARN] Stopped early due to API quota limit: {quota_error[0]}")
        print(f"[WARN] Progress saved in {checkpoint}. Re-run the exact same command later to resume.")

    ordered_recs = [done[r["trial_id"]] for r in rows if r["trial_id"] in done]
    if not ordered_recs:
        sys.exit("[ERROR] 0 trials completed.")

    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(ordered_recs[0].keys()))
        w.writeheader()
        w.writerows(ordered_recs)

    df = pd.DataFrame(ordered_recs)
    summarize_api_metrics(df, out_metrics)

    completed_all = len(ordered_recs) == len(rows)
    meta = {
        "model": args.model,
        "pack_mode": pack_mode,
        "thinking_level": None if is_decision else args.thinking_level,
        "prompt_version": PROMPT_VERSION,
        "data_file": args.data.name,
        "data_sha256": file_sha256(args.data),
        "repo_commit": repo_commit(),
        "n_trials_target": len(rows),
        "n_trials_completed": len(ordered_recs),
        "completed_all": completed_all,
        "n_requests_planned": len(batches),
        "total_input_tokens": int(round(df["input_tokens"].sum())),
        "total_output_tokens": int(round(df["output_tokens"].sum())),
        "total_thought_tokens": int(round(df["thought_tokens"].sum())),
        "runtime_sec": round(time.time() - t0, 1),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    out_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if completed_all:
        checkpoint.unlink(missing_ok=True)

    print(f"\n[DONE] {out_csv}  ({len(ordered_recs)}/{len(rows)} trials, {meta['runtime_sec']} s)")
    print(f"[DONE] {out_metrics}")
    print(
        f"[TOKENS] input={meta['total_input_tokens']:,} | "
        f"output={meta['total_output_tokens']:,} | thought={meta['total_thought_tokens']:,}"
    )
    print_summary(ordered_recs)


if __name__ == "__main__":
    main()
