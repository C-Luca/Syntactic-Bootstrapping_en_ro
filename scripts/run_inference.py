#!/usr/bin/env python
"""
Role 2 — Modeling & Inference.

Scores every trial of a benchmark JSONL with a causal (autoregressive) LM by
conditional log-probability, and writes one CSV row per trial for Role 3.

For each trial and each candidate target t in {target_valid, target_invalid}:

    lp_sum   = sum_k log P(t_k | PREFIX, context_text, " ", t_<k)
    lp_mean  = lp_sum / n_tokens(t)
    null_sum = sum_k log P(t_k | PREFIX, t_<k)        # same target tokens, no context
    pmi      = lp_sum - null_sum                       # how much the context raised P(t)

PREFIX is the model's BOS token (or EOS/<|endoftext|> if it has no BOS), so the
first target token in the no-context baseline is still conditioned on something.

The no-context baseline measures the model's a-priori preference for each target
string: `null_correct_*` is the accuracy it would get with no context at all, and
`correct_pmi` removes that preference trial by trial. Since dataset v2.0.0 the
mirror pairs make the no-context accuracy exactly 50% on benchmark_main, but
`correct_pmi` is still the more sensitive score (mirror pairs only cancel the
prior on average). The real-verb sanity set cannot be mirrored, so there the
prior still inflates raw accuracy.

Target tokens are taken from the tokenization of the full string
`context + " " + target` (character offsets decide which tokens are target),
and the no-context baseline scores exactly those same token ids, so lp_sum and
null_sum are always over identical tokens.

Usage:
    python scripts/run_inference.py --model eurollm-1.7b --data data/sanity_check.jsonl
    python scripts/run_inference.py --model Qwen/Qwen3.5-2B-Base --data data/benchmark_main.jsonl
    python scripts/run_inference.py --model eurollm-9b --dtype bfloat16 --data data/benchmark_main.jsonl
    python scripts/run_inference.py --model salamandra-2b --data data/sanity_check.jsonl --limit 40   # smoke test

Precision: fp32 (default) is exact. Models too large for fp32 in RAM (7-9B) were
run in bf16, which flipped ~1-3% of decisions vs fp32 in our checks.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS_CONFIG = REPO_ROOT / "configs" / "models.json"

META_FIELDS = [
    "trial_id", "language", "verb_mode", "verb_class", "template_id", "condition",
    "num_shots", "verb_lemma", "verb_surface", "noun_set_id", "eval_type",
]


# --------------------------------------------------------------------------- #
# Model loading
# --------------------------------------------------------------------------- #
def resolve_model(name: str) -> tuple[str, str]:
    """Return (short_key, hf_id). Accepts a registry key or a raw HF id."""
    registry = json.loads(MODELS_CONFIG.read_text(encoding="utf-8"))["models"]
    if name in registry:
        return name, registry[name]["hf_id"]
    for key, spec in registry.items():
        if spec["hf_id"] == name:
            return key, name
    return name.split("/")[-1].lower(), name


def load_model(hf_id: str, dtype: str, load_in_4bit: bool, load_in_8bit: bool,
               gpu_mem_gb: float | None = None):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(hf_id)
    if not tok.is_fast:
        sys.exit(f"[ERROR] {hf_id} has no fast tokenizer; offsets are required.")

    kwargs = {"device_map": "auto" if torch.cuda.is_available() else "cpu"}
    if torch.cuda.is_available():
        # Cap weights on the GPU so activations/logits still fit; layers that do not
        # fit are kept in CPU RAM by accelerate (slower, but numerically identical).
        if gpu_mem_gb is None:
            gpu_mem_gb = torch.cuda.get_device_properties(0).total_memory / 2**30 - 2.0
        kwargs["max_memory"] = {0: f"{gpu_mem_gb:.1f}GiB", "cpu": "48GiB"}
    if load_in_4bit or load_in_8bit:
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=load_in_4bit,
            load_in_8bit=load_in_8bit,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
        )
    else:
        kwargs["dtype"] = {"bfloat16": torch.bfloat16, "float16": torch.float16,
                           "float32": torch.float32}[dtype]

    try:
        model = AutoModelForCausalLM.from_pretrained(hf_id, **kwargs)
    except (ValueError, KeyError) as e:
        # Multimodal checkpoints (e.g. Qwen3.5, Gemma 4) may not map to a CausalLM
        # class; their image-text-to-text class accepts text-only input_ids.
        print(f"[INFO] AutoModelForCausalLM failed ({type(e).__name__}); "
              "falling back to AutoModelForImageTextToText (text-only use).")
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(hf_id, **kwargs)
    model.eval()
    return tok, model


def model_revision(hf_id: str) -> str | None:
    """Commit hash of the snapshot that was actually loaded (from the local HF cache)."""
    try:
        from huggingface_hub import scan_cache_dir
        for repo in scan_cache_dir().repos:
            if repo.repo_id == hf_id and repo.revisions:
                return max(repo.revisions, key=lambda r: r.last_modified).commit_hash
    except Exception:
        pass
    return None


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def repo_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def prefix_token_id(tok) -> int:
    if tok.bos_token_id is not None:
        return tok.bos_token_id
    if tok.eos_token_id is not None:
        return tok.eos_token_id
    sys.exit("[ERROR] Tokenizer has neither BOS nor EOS token.")


# --------------------------------------------------------------------------- #
# Sequence construction
# --------------------------------------------------------------------------- #
def split_context_target(tok, context: str, target: str) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Tokenize `context + " " + target` once; split ids at the context/target boundary."""
    text = f"{context} {target}" if context else target
    boundary = len(context)  # index of the joining space; it belongs to the target side
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ctx_ids, tgt_ids = [], []
    for tid, (_, end) in zip(enc["input_ids"], enc["offset_mapping"]):
        (tgt_ids if end > boundary else ctx_ids).append(tid)
    if not tgt_ids:
        raise RuntimeError(f"Empty target tokenization for: {target!r}")
    return tuple(ctx_ids), tuple(tgt_ids)


def build_requests(rows, tok, prefix_id: int):
    """
    Returns:
      per_row: one dict per row, {"valid"|"invalid": (full_ids, null_ids, n_target_tokens)}
      seqs:    {input_ids tuple: n_target_tokens} for every sequence to score.
    Sequences are keyed by their token ids, so identical ones are scored only once.
    """
    seqs: dict[tuple[int, ...], int] = {}
    per_row = []
    for r in rows:
        entry = {}
        for side in ("valid", "invalid"):
            ctx_ids, tgt_ids = split_context_target(tok, r["context_text"], r[f"target_{side}"])
            full = (prefix_id, *ctx_ids, *tgt_ids)
            null = (prefix_id, *tgt_ids)
            seqs[full] = len(tgt_ids)
            seqs[null] = len(tgt_ids)
            entry[side] = (full, null, len(tgt_ids))
        per_row.append(entry)
    return per_row, seqs


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #
@torch.inference_mode()
def score_batch(model, batch: list[tuple[tuple[int, ...], int]], pad_id: int, device) -> list[float]:
    max_len = max(len(ids) for ids, _ in batch)
    input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
    attn = torch.zeros((len(batch), max_len), dtype=torch.long)
    for i, (ids, _) in enumerate(batch):
        input_ids[i, : len(ids)] = torch.tensor(ids)
        attn[i, : len(ids)] = 1
    input_ids, attn = input_ids.to(device), attn.to(device)

    logits = model(input_ids=input_ids, attention_mask=attn).logits
    out = []
    for i, (ids, n_tgt) in enumerate(batch):
        L = len(ids)
        # logits at position p predict token p+1
        lg = logits[i, L - n_tgt - 1 : L - 1].float()
        lp = torch.log_softmax(lg, dim=-1)
        tgt = input_ids[i, L - n_tgt : L]
        out.append(lp.gather(-1, tgt.unsqueeze(-1)).sum().item())
    return out


def load_checkpoint(path: Path, header: dict) -> dict:
    """Scores saved by an interrupted run with the same model, precision and data."""
    if not path.exists():
        return {}
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines or json.loads(lines[0]) != header:
        print(f"[INFO] Ignoring checkpoint from a different run: {path.name}")
        return {}
    done = {}
    for line in lines[1:]:
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:  # the last line may be cut off by a crash
            continue
        done[tuple(int(x) for x in rec["k"].split())] = rec["s"]
    print(f"[INFO] Resuming: {len(done)} sequences already scored in {path.name}")
    return done


def score_all(model, seqs: dict, batch_size: int, pad_id: int,
              checkpoint: Path | None = None, header: dict | None = None) -> dict:
    """Score every sequence. With `checkpoint`, each batch is appended to that file
    as it finishes, and a restarted run skips sequences scored before the crash."""
    device = next(model.parameters()).device
    results: dict[tuple[int, ...], float] = load_checkpoint(checkpoint, header) if checkpoint else {}
    ckpt = None
    if checkpoint:
        fresh = not results
        ckpt = checkpoint.open("w" if fresh else "a", encoding="utf-8")
        if fresh:
            ckpt.write(json.dumps(header) + "\n")
    todo = {k: v for k, v in seqs.items() if k not in results}
    items = sorted(todo.items(), key=lambda kv: len(kv[0]), reverse=True)  # longest first: OOM shows up early
    bs = batch_size
    pbar = tqdm(total=len(items), desc="scoring", unit="seq")
    i = 0
    while i < len(items):
        batch = items[i : i + bs]
        try:
            scores = score_batch(model, batch, pad_id, device)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if bs == 1:
                raise
            bs = max(1, bs // 2)
            tqdm.write(f"[WARN] CUDA OOM — reducing batch size to {bs}")
            continue
        for (ids, _), s in zip(batch, scores):
            results[ids] = s
        if ckpt:
            ckpt.write("".join(json.dumps({"k": " ".join(map(str, ids)), "s": s}) + "\n"
                               for (ids, _), s in zip(batch, scores)))
            ckpt.flush()
        i += len(batch)
        pbar.update(len(batch))
    pbar.close()
    if ckpt:
        ckpt.close()
    return results


# --------------------------------------------------------------------------- #
# Output
# --------------------------------------------------------------------------- #
def assemble_rows(rows, per_row, scores, model_key, hf_id):
    out = []
    for r, e in zip(rows, per_row):
        rec = {k: r[k] for k in META_FIELDS}
        rec["model"] = model_key
        rec["model_hf_id"] = hf_id
        for side in ("valid", "invalid"):
            full, null, n = e[side]
            lp, nl = scores[full], scores[null]
            rec[f"n_tok_{side}"] = n
            rec[f"lp_{side}_sum"] = lp
            rec[f"lp_{side}_mean"] = lp / n
            rec[f"null_{side}_sum"] = nl
            rec[f"pmi_{side}"] = lp - nl
        rec["correct_sum"] = int(rec["lp_valid_sum"] > rec["lp_invalid_sum"])
        rec["correct_mean"] = int(rec["lp_valid_mean"] > rec["lp_invalid_mean"])
        rec["correct_pmi"] = int(rec["pmi_valid"] > rec["pmi_invalid"])
        rec["null_correct_sum"] = int(rec["null_valid_sum"] > rec["null_invalid_sum"])
        rec["null_correct_mean"] = int(rec["null_valid_sum"] / rec["n_tok_valid"]
                                       > rec["null_invalid_sum"] / rec["n_tok_invalid"])
        out.append(rec)
    return out


def print_summary(recs):
    import pandas as pd

    df = pd.DataFrame(recs)
    metrics = ["correct_sum", "correct_mean", "correct_pmi", "null_correct_mean"]
    pd.set_option("display.width", 200)
    print("\n=== Accuracy by language x eval_type ===")
    print(df.groupby(["language", "eval_type"])[metrics].mean().round(3).to_string())
    print("\n=== Accuracy (correct_mean) by condition x language x eval_type ===")
    print(df.pivot_table(index="condition", columns=["language", "eval_type"],
                         values="correct_mean", aggfunc="mean").round(3).to_string())
    print("\n=== Accuracy (correct_pmi) by condition x language x eval_type ===")
    print(df.pivot_table(index="condition", columns=["language", "eval_type"],
                         values="correct_pmi", aggfunc="mean").round(3).to_string())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="Registry key from configs/models.json or a HF model id")
    ap.add_argument("--data", required=True, type=Path, help="Benchmark JSONL")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--dtype", default="float32", choices=["bfloat16", "float16", "float32"],
                    help="float32 (default) is exact; bf16 flipped ~1-3%% of decisions vs fp32 in our checks")
    ap.add_argument("--gpu-mem-gb", type=float, default=None,
                    help="GPU memory budget for weights (default: total - 2 GB); the rest is offloaded to CPU")
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--load-in-8bit", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="Only score the first N rows (smoke test)")
    ap.add_argument("--languages", nargs="+", default=None, help="e.g. --languages ro")
    args = ap.parse_args()

    model_key, hf_id = resolve_model(args.model)
    rows = [json.loads(l) for l in args.data.open(encoding="utf-8") if l.strip()]
    if args.languages:
        rows = [r for r in rows if r["language"] in args.languages]
    if args.limit:
        rows = rows[: args.limit]
    print(f"[INFO] {len(rows)} trials from {args.data.name} | model {hf_id}")

    t0 = time.time()
    tok, model = load_model(hf_id, args.dtype, args.load_in_4bit, args.load_in_8bit, args.gpu_mem_gb)
    prefix_id = prefix_token_id(tok)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else prefix_id

    quant = "4bit" if args.load_in_4bit else "8bit" if args.load_in_8bit else args.dtype
    out_dir = args.out_dir / model_key
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.data.stem + (f"_limit{args.limit}" if args.limit else "") + \
        (f"_{'-'.join(args.languages)}" if args.languages else "")
    out_csv = out_dir / f"{stem}_scores.csv"
    checkpoint = out_dir / f"{stem}.partial.jsonl"
    header = {"hf_id": hf_id, "revision": model_revision(hf_id), "precision": quant,
              "data_sha256": file_sha256(args.data)}

    per_row, seqs = build_requests(rows, tok, prefix_id)
    print(f"[INFO] {len(seqs)} unique sequences to score (incl. no-context baselines)")
    scores = score_all(model, seqs, args.batch_size, pad_id, checkpoint, header)
    recs = assemble_rows(rows, per_row, scores, model_key, hf_id)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(recs[0].keys()))
        w.writeheader()
        w.writerows(recs)

    meta = {
        "model_key": model_key,
        "hf_id": hf_id,
        "model_revision": model_revision(hf_id),
        "precision": quant,
        "prefix_token": tok.convert_ids_to_tokens(prefix_id),
        "data_file": args.data.name,
        "data_sha256": file_sha256(args.data),
        "repo_commit": repo_commit(),
        "n_trials": len(recs),
        "n_unique_sequences": len(seqs),
        "runtime_sec": round(time.time() - t0, 1),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "torch": torch.__version__,
        "transformers": __import__("transformers").__version__,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else platform.processor(),
        "modules_offloaded_to_cpu": sum(
            1 for d in (getattr(model, "hf_device_map", None) or {}).values() if d in ("cpu", "disk")),
    }
    (out_dir / f"{stem}_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    checkpoint.unlink(missing_ok=True)  # the CSV now holds everything
    print(f"[DONE] {out_csv}  ({meta['runtime_sec']} s)")
    print_summary(recs)


if __name__ == "__main__":
    main()
