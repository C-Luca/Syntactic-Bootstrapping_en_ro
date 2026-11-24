#!/usr/bin/env python3
"""
Build `plugins/orthographic_romanian/orthographic_romanian.txt` from:
  1. RoLEX (Lőrincz, Irimia, Stan, & Barbu Mititelu, 2022, Natural Language
     Engineering; https://github.com/adrianastan/rolex) for manually validated
     Romanian word forms, morphosyntactic tags (MSD), and canonical syllabification.
  2. Romanian Wikipedia (`wikimedia/wikipedia`, snapshot `20231101.ro`) for clean
     diacritic-preserving word frequencies per million tokens.

Output format (Wuggy standard TSV, sorted by word and syllabification):
    <plain_word>\t<syllabified_word>\t<frequency_per_million>
"""

from __future__ import annotations

import argparse
import collections
import re
import sys
import tempfile
import urllib.request
from pathlib import Path
from typing import Dict, List, Set, Tuple

import pyarrow.parquet as pq

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PLUGIN_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PLUGIN_DIR.parent.parent))

from plugins.orthographic_romanian.orthographic_romanian import OfficialLanguagePlugin

ROLEX_URL = "https://raw.githubusercontent.com/adrianastan/rolex/main/rolex.v1.txt"
ROWIKI_SHARD_URLS = [
    "https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/20231101.ro/train-00000-of-00002.parquet",
    "https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/20231101.ro/train-00001-of-00002.parquet",
]

VOWEL_CHARS = set("aeiouăâî")
VALID_RO_WORD_RE = re.compile(r"^[a-zăâîșț]+$")
VALID_FINAL_I_CODA_RE = re.compile(r"^[bcdfghjklmnprstvwxzșț]+i$")

RO_DIAC_RE = re.compile(r"[ăâîșț]", re.IGNORECASE)
TAIL_SECTION_RE = re.compile(
    r"\n(?:Note|Referințe|Bibliografie|Legături externe|Vezi și|Discografie|Filmografie)\s*\n"
)
FOREIGN_STOP_RE = re.compile(
    r"\b(?:the|and|with|from|that|this|into|about|which|their|were|been|have|has|was|are|not|"
    r"but|you|your|his|her|its|our|who|what|when|where|how|all|any|can|had|did|does|will|would|"
    r"could|should|may|might|also|only|other|than|then|there|these|those|"
    r"der|die|das|und|mit|von|für|den|dem|des|ein|eine|"
    r"les|une|pour|avec|dans|sur|par|aux|est|sont|qui|que|"
    r"los|las|del|por|con|para|una|della|degli|delle|nel|nella|che|non|sono)\b",
    re.IGNORECASE,
)
QUOTED_RE = re.compile(r'["„“”«»][^"„“”«»]{1,120}["„“”«»]')
TITLE_CONN_RE = re.compile(
    r"\b[A-ZĂÂÎȘȚ][a-zăâîșț]+(?:\s+(?:of|for|and|in|on|at|to|de|la|du|le|si)\s+[A-ZĂÂÎȘȚ][a-zăâîșț]+)+"
)
SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
RAW_TOK_RE = re.compile(r"[A-Za-zăâîșțĂÂÎȘȚ]+")
RO_CORE = {
    "și", "în", "că", "să", "din", "care", "pentru", "este",
    "sunt", "fost", "într", "după", "între", "până", "când", "fără", "dacă",
}


def normalize_ro_text(text: str) -> str:
    return text.lower().replace("ş", "ș").replace("ţ", "ț")


def normalize_ro_preserve_case(text: str) -> str:
    return text.replace("ş", "ș").replace("ţ", "ț").replace("Ş", "Ș").replace("Ţ", "Ț")


def is_clitic_msd(msd: str) -> bool:
    """Return True if a MULTEXT-East Romanian MSD tag marks a clitic/bound form."""
    if not msd:
        return True
    pos = msd[0]
    if pos == "N":
        return len(msd) >= 7 and msd[6] == "y"
    if pos in ("A", "M"):
        return len(msd) >= 8 and msd[7] == "y"
    if pos == "V":
        return len(msd) >= 11 and msd[10] == "y"
    if pos in ("P", "D"):
        return len(msd) >= 9 and msd[8] == "y"
    if pos in ("C", "T"):
        return len(msd) >= 6 and msd[5] == "y"
    if pos == "S":
        return len(msd) >= 5 and msd[4] == "y"
    if pos in ("R", "Q"):
        return len(msd) >= 4 and msd[3] == "y"
    return "y" in msd


def download_if_missing(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"Using cached {dest.name} ({dest.stat().st_size / 1024 / 1024:.2f} MB)")
        return dest

    print(f"Downloading {url} -> {dest} ...")
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "Wuggy-Romanian-Builder/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as out:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
    tmp.replace(dest)
    print(f"Downloaded {dest.name} ({dest.stat().st_size / 1024 / 1024:.2f} MB)")
    return dest


def is_valid_syllabification(syll_h: str, plugin: OfficialLanguagePlugin) -> bool:
    """Ensure every syllable has a vocalic nucleus and no missing-dot vowel in its coda."""
    sylls = syll_h.split("-")
    for idx, s in enumerate(sylls):
        if not any(ch in VOWEL_CHARS for ch in s):
            return False
        m = plugin.oncpattern.match(s)
        if m is None:
            return False
        coda = m.group(3)
        if any(ch in VOWEL_CHARS for ch in coda):
            is_final_palatal_i = (
                idx == len(sylls) - 1 and bool(VALID_FINAL_I_CODA_RE.match(coda))
            )
            if not is_final_palatal_i:
                return False
    return True


def load_rolex_entries(
    rolex_path: Path, plugin: OfficialLanguagePlugin
) -> Tuple[Dict[str, Set[str]], Dict[str, int]]:
    """Parse RoLEX, excluding Np/Y/X/clitic tags and malformed syllable entries."""
    sylls_by_word: Dict[str, Set[str]] = collections.defaultdict(set)
    stats = collections.Counter()

    with open(rolex_path, "r", encoding="utf-8-sig") as f:
        for line in f:
            stats["raw_lines"] += 1
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) < 4:
                stats["malformed_lines"] += 1
                continue
            wf, _lemma, msd, syll = (
                parts[0].strip(),
                parts[1].strip(),
                parts[2].strip(),
                parts[3].strip(),
            )
            if msd.startswith("Np"):
                stats["skipped_proper_noun"] += 1
                continue
            if msd.startswith(("Y", "X")):
                stats["skipped_abbrev_or_residual"] += 1
                continue
            if is_clitic_msd(msd):
                stats["skipped_clitic"] += 1
                continue

            wfl = normalize_ro_text(wf)
            if wfl == "si" and msd == "Ds3fsos":
                stats["skipped_rolex_artifact"] += 1
                continue
            syll_h = normalize_ro_text(syll).replace(".", "-")
            if not VALID_RO_WORD_RE.match(wfl) or syll_h.replace("-", "") != wfl:
                stats["skipped_non_alpha_or_mismatch"] += 1
                continue
            if not is_valid_syllabification(syll_h, plugin):
                stats["skipped_invalid_syllabification"] += 1
                continue

            sylls_by_word[wfl].add(syll_h)
            stats["accepted_rows"] += 1

    return sylls_by_word, dict(stats)


def extract_clean_prose_tokens(text: str) -> List[str]:
    """Filter an article to well-accented Romanian prose sentences and return lowercase tokens."""
    cut = TAIL_SECTION_RE.split(text, maxsplit=1)[0]
    cut_norm = normalize_ro_preserve_case(cut)
    alpha_n = sum(ch.isalpha() for ch in cut_norm)
    if alpha_n < 200 or (len(RO_DIAC_RE.findall(cut_norm)) / alpha_n) < 0.055:
        return []

    out_tokens: List[str] = []
    for sent in SENT_SPLIT_RE.split(cut_norm):
        if len(sent) < 25 or FOREIGN_STOP_RE.search(sent):
            continue
        cleaned = TITLE_CONN_RE.sub(" ", QUOTED_RE.sub(" ", sent))
        raw_words = RAW_TOK_RE.findall(cleaned)
        if len(raw_words) < 5:
            continue
        if (sum(1 for w in raw_words if w[0].isupper()) / len(raw_words)) > 0.35:
            continue
        stoks = [w.lower() for w in raw_words if not (len(w) >= 2 and w.isupper())]
        if not (set(stoks) & RO_CORE):
            continue
        out_tokens.extend(stoks)
    return out_tokens


def count_rowiki_frequencies(
    shard_paths: List[Path], vocab: Set[str]
) -> Tuple[collections.Counter, int, int, int]:
    """Stream Romanian Wikipedia Parquet shards and count attested word occurrences in clean prose."""
    counts: collections.Counter = collections.Counter()
    total_tokens = 0
    total_articles = 0
    kept_articles = 0

    for shard in shard_paths:
        pf = pq.ParquetFile(shard)
        for batch in pf.iter_batches(columns=["text"], batch_size=2048):
            for text in batch.column(0).to_pylist():
                if not text:
                    continue
                total_articles += 1
                tokens = extract_clean_prose_tokens(text)
                if not tokens:
                    continue
                kept_articles += 1
                total_tokens += len(tokens)
                for tok in tokens:
                    if tok in vocab:
                        counts[tok] += 1

    return counts, total_tokens, total_articles, kept_articles


def build_lexicon(output_path: Path, cache_dir: Path) -> None:
    plugin = OfficialLanguagePlugin()

    rolex_path = download_if_missing(ROLEX_URL, cache_dir / "rolex.v1.txt")
    shard_paths = [
        download_if_missing(url, cache_dir / f"rowiki_{i}.parquet")
        for i, url in enumerate(ROWIKI_SHARD_URLS)
    ]

    sylls_by_word, rolex_stats = load_rolex_entries(rolex_path, plugin)
    print(f"RoLEX parsing stats: {rolex_stats}")
    print(
        f"Unique clean RoLEX words: {len(sylls_by_word):,}, "
        f"multi-syllabification words: {sum(1 for v in sylls_by_word.values() if len(v) > 1):,}"
    )

    counts, total_tokens, total_articles, kept_articles = count_rowiki_frequencies(
        shard_paths, set(sylls_by_word.keys())
    )
    print(
        f"Romanian Wikipedia scanned: {kept_articles:,}/{total_articles:,} well-accented articles kept, "
        f"{total_tokens:,} clean prose tokens, "
        f"{len(counts):,} attested RoLEX word forms."
    )

    lines: List[str] = []
    transform_errors = 0
    for word in sorted(sylls_by_word.keys()):
        raw_count = counts.get(word, 0)
        if raw_count < 1:
            continue
        sylls = sorted(sylls_by_word[word])
        freq_pm = (raw_count / total_tokens * 1_000_000.0) / len(sylls)
        for syll in sylls:
            try:
                plugin.transform(syll, frequency=freq_pm)
            except Exception:
                transform_errors += 1
                continue
            lines.append(f"{word}\t{syll}\t{freq_pm:.5f}\n")

    if transform_errors > 0:
        raise RuntimeError(f"Unexpected plugin.transform failures: {transform_errors}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.writelines(lines)

    print(
        f"Wrote {len(lines):,} entries to {output_path} "
        f"({output_path.stat().st_size / 1024 / 1024:.2f} MB, 0 transform errors)."
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build orthographic_romanian.txt from RoLEX + Romanian Wikipedia."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PLUGIN_DIR / "orthographic_romanian.txt",
        help="Output Wuggy lexicon TSV path.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(tempfile.gettempdir()) / "wuggy_ro_cache",
        help="External cache directory for RoLEX and rowiki Parquet shards.",
    )
    args = parser.parse_args()
    build_lexicon(args.output, args.cache_dir)


if __name__ == "__main__":
    main()
