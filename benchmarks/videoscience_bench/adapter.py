"""Prepare VideoScience-Bench inputs for both generators."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from benchmarks import REPO_ROOT
from benchmarks.common.media import aligned_resolution, t2v_canvas

VSB_HF_REPO = "lmgame/VideoScienceBench"
VSB_HF_REV = "a5e038f3b2a65843f935d883c6ba269d304ff769"
DEFAULT_DATA_DIR = REPO_ROOT / "work/benchmarks/videoscience_bench/data"
DEFAULT_MANIFEST_DIR = REPO_ROOT / "work/benchmarks/videoscience_bench/manifests"
DEFAULT_RESULTS_DIR = REPO_ROOT / "results/benchmarks/videoscience_bench"

WEIGHTS: dict[str, float] = {
    "prompt_consistency": 0.20,
    "expected_phenomenon": 0.30,
    "coherence": 0.20,
    "immutability": 0.15,
    "dynamism": 0.15,
}


def setup_videoscience_bench(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    limit_videos: int = 0,
) -> dict[str, Any]:
    from huggingface_hub import hf_hub_download

    os.environ.setdefault("HF_HOME", str(REPO_ROOT / "work/hf"))
    data_dir.mkdir(parents=True, exist_ok=True)
    dst = data_dir / "data_filtered.jsonl"
    if not dst.is_file():
        src = Path(
            hf_hub_download(VSB_HF_REPO, "data_filtered.jsonl", repo_type="dataset", revision=VSB_HF_REV)
        )
        dst.write_bytes(src.read_bytes())
    rows = [json.loads(line) for line in dst.read_text(encoding="utf-8").splitlines() if line.strip()]
    if limit_videos > 0:
        rows = rows[:limit_videos]
    return {"benchmark": "videoscience_bench", "data_dir": str(data_dir), "count": len(rows)}


def compute_videoscience_scores(rubric_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute VideoScience-Judge 1-4 weighted mean scores matching judge/vlm_as_a_judge.py."""
    if not rubric_rows:
        return {"count": 0, "overall": 0.0}
    totals = {k: 0.0 for k in WEIGHTS}
    overalls: list[float] = []
    for r in rubric_rows:
        ov = 0.0
        for k, w in WEIGHTS.items():
            val = r.get(k)
            if type(val) not in (int, float) or not 1 <= val <= 4:
                raise ValueError(f"Expected a VideoScience rubric score from 1 to 4 for {k}")
            totals[k] += val
            ov += w * val
        overalls.append(ov)
    n = len(rubric_rows)
    out: dict[str, Any] = {
        "count": n,
        "overall": round(sum(overalls) / n, 4),
    }
    for k in WEIGHTS:
        out[k] = round(totals[k] / n, 4)
    return out


def build_videoscience_manifest(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    split: str = "all",
    manifest_out: Path | None = None,
    limit: int = 0,
    target_frames: int = 124,
) -> Path:
    src = data_dir / "data_filtered.jsonl"
    if not src.is_file():
        raise FileNotFoundError(f"Missing {src}. Run bash benchmarks/videoscience_bench/setup.sh")
    raw = [json.loads(line) for line in src.read_text(encoding="utf-8").splitlines() if line.strip()]
    w, h = aligned_resolution(1280, 720)
    placeholder = t2v_canvas(data_dir, w, h, frames=8, value=0)
    eff_field = "" if split == "all" else split
    rows: list[dict[str, Any]] = []
    for r in raw:
        fld = str(r.get("field") or "Science").strip()
        if eff_field and eff_field.lower() != fld.lower():
            continue
        vid = str(r.get("vid") or len(rows))
        prompt = str(r.get("prompt") or "").strip()
        expected = str(r.get("expected phenomenon") or "").strip()
        kws = [str(k) for k in (r.get("keywords") or [])]
        phenomenon = ", ".join(kws[:3]) if kws else fld
        tid = f"vsb_{fld.lower()}_{vid}"
        rows.append(
            {
                "case": tid,
                "task_id": tid,
                "video_id": vid,
                "benchmark": "VideoScienceBench",
                "track": fld,
                "subcategory": phenomenon,
                "phenomenon": phenomenon,
                "task_mode": "t2v",
                "target_frames": int(target_frames),
                "video_path": str(placeholder.resolve()),
                "gt_video": "",
                "gen_prompt": prompt,
                "instruction": prompt,
                "expected_phenomenon": expected,
                "keywords": kws,
                "vcap_edit_instruction": (
                    "Preserve the initial experimental setup and camera framing, and enforce scientifically "
                    f"accurate mechanisms, physical/chemical state changes, and spatiotemporal continuity for: {prompt}"
                ),
                "start_offset": 0,
                "width": w,
                "height": h,
                "src_width": w,
                "src_height": h,
                "src_frames": int(target_frames),
                "src_fps": 24.0,
            }
        )
        if limit > 0 and len(rows) >= limit:
            break
    out = manifest_out or (
        DEFAULT_MANIFEST_DIR / f"videoscience_{eff_field or 'all'}{f'_limit{limit}' if limit else ''}.jsonl"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    return out
