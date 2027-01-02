"""Use ReVidgen's own preprocessing, rubric and aggregation with the local Codex judge."""

import ast
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

from vcap.codex import ask_json

AXES = (
    "action_execution",
    "task_completion",
    "object_consistency",
    "manipulator_consistency",
    "anomaly_check",
)


def upstream(repo):
    # The rest of this file imports an unrelated Qwen backend and reads CLI arguments.
    source = repo / "eval/5_tasks/common_manipulation.py"
    module = ast.parse(source.read_text())
    names = {"Video_preprocess", "compute_final_score", "create_prompt"}
    module.body = [
        n for n in module.body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in names
    ]
    env = {"cv2": cv2, "np": np, "os": os}
    exec(compile(module, str(source), "exec"), env)  # noqa: S102 — three definitions from the verified checkout
    return env


def validate(response):
    values = [response[k]["score"] for k in AXES]
    if any(type(v) is not int or v < 1 or v > 5 for v in values):
        raise ValueError("Expected five integer rubric scores from 1 to 5")
    total = response["total"]["score"]
    if type(total) not in (int, float) or not 1 <= total <= 5:
        raise ValueError("Missing or invalid total")
    return response


def main(repo, manifest, out):
    api = upstream(repo)
    prep = api["Video_preprocess"]()
    tasks = {r["name"]: r for r in json.loads(manifest.read_text())}
    scores = {}
    for uid, clip in json.loads((out / "clips.json").read_text()).items():
        task = tasks[uid]
        frames = prep.extract_frames(clip)
        if len(frames) != 16:
            raise ValueError(clip)
        grid = prep.merge_grid([frames[i] for i in np.linspace(0, 15, 6, dtype=int)])
        image = out / f"{uid}.jpg"
        if not cv2.imwrite(str(image), grid):
            raise OSError(image)
        prompt = api["create_prompt"](
            task["view"],
            task["prompt"],
            task["robotic manipulator"],
            task["manipulated object"],
        )
        response, meta = ask_json(
            prompt,
            [image],
            validate,
            model=os.environ["RBENCH_JUDGE_MODEL"],
            effort="medium",
            timeout_s=360,
        )
        raw = api["compute_final_score"](response)
        scores[uid] = {
            "raw": raw,
            "normalized": (raw - 1) / 4,
            "details": response,
            "judge": meta,
        }
        (out / "scores.json").write_text(json.dumps(scores, indent=2))
    report = {
        k: float(np.mean([(r["details"][k]["score"] - 1) / 4 for r in scores.values()])) for k in AXES
    }
    report.update(
        n=len(scores),
        Overall=float(np.mean([v["normalized"] for v in scores.values()])),
    )
    (out / "metrics.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
