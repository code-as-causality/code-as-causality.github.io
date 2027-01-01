"""Recompute the paper result from Sci-VBench's released per-video scores."""

import argparse
import json
from pathlib import Path

from benchmarks.common.native_eval import check_ids
from benchmarks.sci_vbench.adapter import DEFAULT_DATA_DIR
from benchmarks.sci_vbench.native import aggregate


def replay(rubrics, judge_file, vt_file, model):
    ids = [json.loads(line)["id"] for line in rubrics.read_text().splitlines() if line.strip()]
    selected = set(ids)

    def records(path):
        with path.open() as fh:
            for line in fh:
                row = json.loads(line)
                if row["model"] == model and row["video_id"] in selected:
                    yield row

    judge = [((r["video_id"], r["round"]), r) for r in records(judge_file)]
    vt = [(r["video_id"], r["VT"]) for r in records(vt_file)]
    check_ids([(key, n) for key in ids for n in (1, 2, 3)], [k for k, _ in judge])
    check_ids(ids, [k for k, _ in vt])
    rounds = dict(judge)
    return aggregate(ids, lambda key, n: rounds[key, n], dict(vt).__getitem__)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path, help="Directory with judge_scores.jsonl and vt_scores.jsonl")
    parser.add_argument("--rubrics", type=Path, default=DEFAULT_DATA_DIR / "testmini.jsonl")
    parser.add_argument("--model", default="MiniMax-H3")
    args = parser.parse_args()
    result = replay(
        args.rubrics, args.scores / "judge_scores.jsonl", args.scores / "vt_scores.jsonl", args.model
    )
    print(json.dumps({"videos": len(result["videos"]), **result["mean"]}, indent=2))
