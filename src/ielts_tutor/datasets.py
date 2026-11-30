"""Importers for external scored-essay datasets.

Imported data stays local (data/<exam>/scoring and data/<exam>/holdout are git-ignored):
the upstream licensing and score provenance of public IELTS datasets is often unclear.
"""

from __future__ import annotations

import random
import re
from collections import defaultdict
from pathlib import Path

from .rag.schema import ScoredSample

_MOJIBAKE = re.compile(r"[\xc2-\xf4][\x80-\xbf]+")
_VERSION_SUFFIX = re.compile(r"\s+v\.\d+\s*$")


def fix_mojibake(text: str) -> str:
    """Repair UTF-8 text that was decoded as Latin-1 (e.g. 'â\\x80\\x99' -> '’')."""

    def repair(m: re.Match) -> str:
        try:
            return m.group().encode("latin-1").decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            return m.group()

    return _MOJIBAKE.sub(repair, text)


def official_overall(scores: list[float]) -> float:
    """IELTS overall from criterion bands: mean rounded to the nearest half band
    (.25 rounds up to .5, .75 rounds up to the next whole band)."""
    mean = sum(scores) / len(scores)
    whole = int(mean)
    rest = mean - whole
    return whole + (0.0 if rest < 0.25 else 0.5 if rest < 0.75 else 1.0)


def load_btnotpt(directory: Path) -> tuple[list[ScoredSample], dict]:
    """Hugging Face `btnotpt/ielts_task_2` (train + test parquet files).

    Duplicated essays are merged; essays whose copies disagree on the overall band are
    dropped. Returns the samples and a small report.
    """
    import pyarrow.parquet as pq

    rows = []
    for name in ("train", "test"):
        path = directory / f"{name}.parquet"
        if path.exists():
            rows.extend(pq.read_table(path).to_pylist())

    by_essay: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        essay = fix_mojibake((r.get("essay") or "").strip())
        if essay and None not in (r.get(k) for k in ("TR", "CC", "LR", "GRA", "Overall")):
            by_essay[essay].append(r)

    samples, conflicts = [], 0
    for i, (essay, copies) in enumerate(sorted(by_essay.items())):
        if len({c["Overall"] for c in copies}) > 1:
            conflicts += 1
            continue
        r = copies[0]
        topic = _VERSION_SUFFIX.sub("", fix_mojibake(r.get("topic") or "")).strip()
        samples.append(
            ScoredSample(
                sample_id=f"btnotpt-{i:05d}",
                skill="writing",
                task="task2",
                prompt_text=topic or None,
                response_text=essay,
                scores={k: float(r[k]) for k in ("TR", "CC", "LR", "GRA")} | {"overall": float(r["Overall"])},
                rater="dataset",
                comments=fix_mojibake(r.get("feedback") or "") or None,
                source="hf:btnotpt/ielts_task_2",
            )
        )
    report = {
        "rows": len(rows),
        "unique_essays": len(by_essay),
        "dropped_conflicting": conflicts,
        "kept": len(samples),
    }
    return samples, report


def stratified_holdout(
    samples: list[ScoredSample], fraction: float = 0.15, seed: int = 13
) -> tuple[list[ScoredSample], list[ScoredSample]]:
    """Split by overall band so the held-out set keeps the band distribution."""
    rng = random.Random(seed)
    by_band: dict[float, list[ScoredSample]] = defaultdict(list)
    for s in samples:
        by_band[s.scores["overall"]].append(s)
    keep, hold = [], []
    for band in sorted(by_band):
        group = by_band[band][:]
        rng.shuffle(group)
        n_hold = round(len(group) * fraction)
        hold += group[:n_hold]
        keep += group[n_hold:]
    return keep, hold


def band_distribution(samples: list[ScoredSample]) -> dict[float, int]:
    counts: dict[float, int] = defaultdict(int)
    for s in samples:
        counts[s.scores["overall"]] += 1
    return dict(sorted(counts.items()))


def load_mazlumi(directory: Path, exclude_texts: list[str] = ()) -> tuple[list[ScoredSample], list[ScoredSample], dict]:
    """Kaggle `mazlumi/ielts-writing-scored-essays-dataset` (Hugging Face mirror
    `nlpatunt/D_Ielts_Writing_Dataset`): Task 1 and Task 2 essays with an overall band only.

    The mirror's train split is for fitting and its validation split is held out (its test
    split has no labels). Duplicates and essays that also appear in `exclude_texts` (the
    official examiner samples, so they stay a clean check) are dropped.
    """
    import csv

    def norm(s: str) -> str:
        return " ".join(re.findall(r"[a-z]+", s.lower()))[:300]

    excluded = {norm(x) for x in exclude_texts if x}
    seen: set[str] = set()
    out: dict[str, list[ScoredSample]] = {"train": [], "validation": []}
    dropped = {"duplicate": 0, "official": 0, "bad": 0}
    for split in out:
        path = directory / f"{split}.csv"
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                essay = fix_mojibake((r.get("Essay") or "").strip())
                try:
                    band = float(r["Overall_Score"])
                except (KeyError, ValueError):
                    dropped["bad"] += 1
                    continue
                task = {"1": "task1", "2": "task2"}.get((r.get("Task_Type") or "").strip())
                key = norm(essay)
                if not task or len(essay.split()) < 50 or not 0 <= band <= 9:
                    dropped["bad"] += 1
                    continue
                if key in excluded:
                    dropped["official"] += 1
                    continue
                if key in seen:
                    dropped["duplicate"] += 1
                    continue
                seen.add(key)
                comments = (r.get("Examiner_Comments") or "").strip()
                out[split].append(ScoredSample(
                    sample_id=f"mazlumi-{split[:3]}-{r.get('ID', len(seen))}",
                    skill="writing", task=task,
                    prompt_text=fix_mojibake((r.get("Question") or "").strip()) or None,
                    response_text=essay, scores={"overall": band}, rater="dataset",
                    comments=None if comments in ("", "None") else fix_mojibake(comments),
                    source="kaggle:mazlumi/ielts-writing-scored-essays-dataset",
                ))
    report = {"train": len(out["train"]), "held_out": len(out["validation"]), "dropped": dropped,
              "tasks": dict(sorted(defaultdict(int, {t: sum(s.task == t for s in out["train"] + out["validation"])
                                                       for t in ("task1", "task2")}).items()))}
    return out["train"], out["validation"], report
