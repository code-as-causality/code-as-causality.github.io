"""Run the pinned phyworldbench_antiphysics evaluator and validate its reports."""

from __future__ import annotations

import re
import runpy
from pathlib import Path
from typing import Any

from benchmarks.common.native_eval import (
    Evaluation,
    NativeSpec,
    configured_script,
    link,
    load,
    read,
    require,
)
from benchmarks.phyworldbench_antiphysics.adapter import (
    DEFAULT_DATA_DIR,
    DEFAULT_RESULTS_DIR,
    build_phyworldbench_antiphysics_manifest,
)


def evaluate(e: Evaluation) -> None:
    assert e.repo is not None
    require("AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_API_KEY", "AZURE_OPENAI_API_VERSION")
    name = "prompts-with-standard-and-index.json"
    link(e.repo / name, e.out / name)
    for row in e.rows:
        link(e.predictions[row["case"]], e.out / "videos" / (row["video_id"] + ".mp4"))
    e.run(
        e.repo / "sample_video_frames.py",
        "--source_folder",
        "videos",
        "--k",
        8,
        cwd=e.out,
    )
    script = configured_script(
        e.repo / "evaluate_videos.py",
        e.out / "evaluate_videos.py",
        {
            '"APIBASE"': 'os.environ["AZURE_OPENAI_ENDPOINT"].rstrip("/")',
            '"APIKEY"': 'os.environ["AZURE_OPENAI_API_KEY"]',
            "'APIVERSION'": 'os.environ["AZURE_OPENAI_API_VERSION"]',
            "'DEPLOYMENTNAME'": 'os.getenv("AZURE_GPT4O_DEPLOYMENT","gpt-4o")',
        },
    )
    e.run(script, "--gpt_model", "gpt-4o", "--total_frames", 8, cwd=e.out)
    analysis = e.repo / "analyze_results.py"
    parse = runpy.run_path(str(analysis))["parse_response"]
    for row in e.rows:
        folder = e.out / "automatic_results/gpt-4o/frame-8/is_two_step_False"
        result = load(folder / f"one_step_automatic_result_{row['video_id']}.json")
        response = parse(result["response"])
        count = len(result["data"]["Key_Standards"])
        required = ["Objects", "Event"] + [f"Standard_{i + 1}" for i in range(count)]
        if any(response.get(k) not in ("Yes", "No") for k in required):
            raise ValueError(f"Invalid CAP response for {row['case']}")
    with (e.out / "analysis.txt").open("w", encoding="utf-8") as fh:
        e.run(analysis, cwd=e.out, stdout=fh)


def summarize(out: Path) -> dict[str, Any]:
    f = out / "analysis.txt"
    if not f.is_file():
        return {}
    text = read(f)
    res: dict[str, Any] = {"analysis_txt": str(f)}
    for label, key in (
        ("Percentage of Objects and Events being Yes", "objects_events_pct"),
        ("Percentage of All Standards being Yes", "all_standards_pct"),
        ("Percentage of Everything being Yes", "cap_everything_yes_pct"),
    ):
        m = re.search(rf"{re.escape(label)}:\s*([0-9.]+)%", text)
        if not m or not 0 <= float(m.group(1)) <= 100:
            raise ValueError(f"Missing or invalid {key} in {f}")
        res[key] = float(m.group(1))
    return res


SPEC = NativeSpec(
    key="phyworldbench_antiphysics",
    expected_count=105,
    default_data_dir=DEFAULT_DATA_DIR,
    default_results_dir=DEFAULT_RESULTS_DIR,
    default_split="all",
    judge="gpt-4o",
    build_manifest=lambda data, repo, out, split, limit: build_phyworldbench_antiphysics_manifest(
        data_dir=data, manifest_out=out, split=split, limit=limit
    ),
    preflight=lambda repo, data, rows, py: require(
        "AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_API_KEY", "AZURE_OPENAI_API_VERSION"
    ),
    evaluate=evaluate,
    summarize=summarize,
)
