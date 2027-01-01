"""Run the pinned VideoScience-Bench official evaluator (judge/vlm_as_a_judge.py) and summarize scores."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from benchmarks.common.native_eval import (
    Evaluation,
    NativeSpec,
    load,
    require,
    save,
)
from benchmarks.videoscience_bench.adapter import (
    DEFAULT_DATA_DIR,
    DEFAULT_RESULTS_DIR,
    build_videoscience_manifest,
    compute_videoscience_scores,
)


def _provider_and_model() -> tuple[str, str]:
    provider = os.getenv("VIDEOSCIENCE_PROVIDER", "openai").strip().lower()
    default_model = {
        "openai": "gpt-5.4",
        "gemini": "gemini-2.5-pro",
        "anthropic": "claude-3-7-sonnet",
    }.get(provider, "gpt-5.4")
    model = os.getenv("VIDEOSCIENCE_MODEL", default_model).strip()
    return provider, model


def _require_provider_key() -> None:
    provider, _ = _provider_and_model()
    if provider == "openai":
        require("OPENAI_API_KEY")
    elif provider == "gemini":
        require("GEMINI_API_KEY")
    elif provider == "anthropic":
        require("ANTHROPIC_API_KEY")
    else:
        raise ValueError(
            f"Unsupported VIDEOSCIENCE_PROVIDER={provider!r} (expected openai|gemini|anthropic)"
        )


def evaluate(e: Evaluation) -> None:
    import time
    from concurrent.futures import ThreadPoolExecutor

    assert e.repo is not None
    _require_provider_key()
    provider, model = _provider_and_model()
    judge_script = e.repo / "judge/vlm_as_a_judge.py"
    max_frames = int(os.getenv("VIDEOSCIENCE_MAX_FRAMES", "24"))
    workers = max(1, int(os.getenv("VIDEOSCIENCE_WORKERS", "8")))

    per_case_dir = e.out / "judgments"
    per_case_dir.mkdir(parents=True, exist_ok=True)

    def _judge_one(row: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        cid = str(row["case"])
        vid_path = e.predictions[cid]
        json_out = per_case_dir / f"{cid}.json"
        md_out = per_case_dir / f"{cid}.md"
        phenomenon = str(
            row.get("expected_phenomenon")
            or row.get("phenomenon")
            or row.get("subcategory")
            or row.get("track")
            or "Science"
        ).strip()
        desc = str(row.get("instruction") or row.get("gen_prompt") or "").strip()
        if not json_out.is_file():
            last_err: Exception | None = None
            for attempt in range(3):
                try:
                    e.run(
                        judge_script,
                        "--provider",
                        provider,
                        "--model",
                        model,
                        "--video",
                        str(vid_path.resolve()),
                        "--phenomenon",
                        phenomenon,
                        "--description",
                        desc,
                        "--max_frames",
                        str(max_frames),
                        "--json_out",
                        str(json_out),
                        "--md_out",
                        str(md_out),
                        cwd=e.repo,
                    )
                    last_err = None
                    break
                except Exception as exc:
                    last_err = exc
                    time.sleep(2.0 * (attempt + 1))
            if last_err is not None:
                raise last_err
        res = load(json_out)
        rubric = res.get("rubric") or {}
        return rubric, {
            "case": cid,
            "field": row.get("track"),
            "overall": res.get("scores", {}).get("overall"),
            "rubric": rubric,
            "json_out": str(json_out),
        }

    with ThreadPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(_judge_one, e.rows))
    rubric_rows = [r for r, _ in results]
    per_case = [p for _, p in results]

    agg = compute_videoscience_scores(rubric_rows)
    save(
        e.out / "videoscience_summary.json",
        {
            "provider": provider,
            "model": model,
            "max_frames": max_frames,
            "aggregate": agg,
            "per_case": per_case,
        },
    )


def summarize(out: Path) -> dict[str, Any]:
    f = out / "videoscience_summary.json"
    if not f.is_file():
        return {}
    data = json.loads(f.read_text(encoding="utf-8"))
    agg = data.get("aggregate") or {}
    return {
        "summary_json": str(f),
        "provider": data.get("provider"),
        "model": data.get("model"),
        **agg,
    }


SPEC = NativeSpec(
    key="videoscience_bench",
    expected_count=160,
    default_data_dir=DEFAULT_DATA_DIR,
    default_results_dir=DEFAULT_RESULTS_DIR,
    default_split="all",
    split_counts={"physics": 135, "chemistry": 25},
    judge=_provider_and_model()[1],
    build_manifest=lambda data, repo, out, split, limit: build_videoscience_manifest(
        data_dir=data, manifest_out=out, split=split, limit=limit
    ),
    preflight=lambda repo, data, rows, py: _require_provider_key(),
    evaluate=evaluate,
    summarize=summarize,
)
