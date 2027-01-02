"""Exercise the published benchmark commands and pairing guarantees without network access."""

from __future__ import annotations

import runpy
import sys
from pathlib import Path
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
from PIL import Image

from benchmarks import BENCHMARK_NAMES, REPO_ROOT
from benchmarks.common import cli, minimax_h3, native_eval, runner
from benchmarks.common.media import VideoMeta, aligned_resolution
from benchmarks.common.native_eval import verify_pair
from benchmarks.covebench.native import summarize
from benchmarks.phycove.adapter import build_phycove_manifest
from benchmarks.sci_vbench.native import aggregate, science_summary
from benchmarks.upstream import PINS
from benchmarks.vbvr_pro.adapter import build_vbvr_pro_manifest
from benchmarks.vbvr_pro.native import SPEC as VBVR
from benchmarks.videoscience_bench.adapter import WEIGHTS, compute_videoscience_scores

DEFAULTS = {
    "covebench": (626, "all", 20, 7591),
    "phycove": (25, "real", 20, 7591),
    "physics_iq": (198, "full", 20, 7591),
    "vbvr_pro": (500, "all", 20, 7591),
    "videoscience_bench": (160, "all", 20, 7591),
    "sci_vbench": (150, "testmini", 50, 20260803),
    "robojudge": (50, "full", 50, 7591),
    "rbench": (50, "full", 50, 7591),
    "phyworldbench_antiphysics": (105, "all", 20, 7591),
}


def test_evaluation_guide_and_registry_cover_the_same_nine_benchmarks():
    assert set(DEFAULTS) == set(BENCHMARK_NAMES) == set(PINS)
    assert sum(values[0] for values in DEFAULTS.values()) == 1864
    assert "](EVALUATION.md)" in (REPO_ROOT / "README.md").read_text()
    guide = (REPO_ROOT / "EVALUATION.md").read_text()
    for key, pin in PINS.items():
        assert len(pin["commit"]) == 40
        for action in ("setup", "run"):
            script = f"benchmarks/{key}/{action}.sh"
            assert (REPO_ROOT / script).is_file()
            assert f"bash {script}" in guide


@pytest.mark.parametrize("name", DEFAULTS)
def test_benchmark_entry_points(name, monkeypatch):
    for env in ("SEED", "H3_STEPS", "H3_PROMPT_MODE"):
        monkeypatch.delenv(env, raising=False)
    execute = Mock()
    monkeypatch.setattr(cli, "execute", execute)
    monkeypatch.setattr(sys, "argv", ["run", "--paired", "--dry-run"])
    runpy.run_module(f"benchmarks.{name}.run", run_name="__main__")
    spec, args = execute.call_args.args
    assert spec.key == name
    assert (spec.expected_count, args.split, args.h3_steps, args.seed) == DEFAULTS[name]
    assert args.paired and args.dry_run and args.h3_prompt_mode == "enhanced"


@pytest.mark.parametrize(
    "flags",
    [
        ["--limit", "-1"],
        ["--run-tag", "../overwritten"],
        ["--h3-predictions", "only_one"],
        ["--h3-predictions", "same", "--vcap-predictions", "same"],
        ["--generator", "external"],
        ["--h3-predictions", "first", "--vcap-predictions", "second", "--discard-render-cache"],
    ],
)
def test_invalid_paired_arguments_are_rejected(flags):
    with pytest.raises(SystemExit):
        cli.parse_args(VBVR, argv=["--paired", *flags])


def test_external_dry_run_requires_both_predictions_before_any_judge_call(tmp_path, monkeypatch):
    from dataclasses import replace

    left, right = tmp_path / "left", tmp_path / "right"
    left.mkdir()
    right.mkdir()
    (left / "sample.mp4").write_bytes(b"left")
    spec = replace(
        VBVR,
        expected_count=1,
        build_manifest=lambda d, r, out, s, n: native_eval.jsonl(out, [{"case": "sample"}]),
        evaluate=Mock(),
        preflight=Mock(),
    )
    monkeypatch.setattr(native_eval, "checkout", lambda key: tmp_path)
    args = cli.parse_args(
        spec,
        argv=[
            "--paired",
            "--dry-run",
            "--results-dir",
            str(tmp_path / "results"),
            "--h3-predictions",
            str(left),
            "--vcap-predictions",
            str(right),
        ],
    )
    with pytest.raises(FileNotFoundError, match="sample"):
        native_eval.execute(spec, args)
    alias = right / "sample.mp4"
    alias.symlink_to(left / "sample.mp4")
    with pytest.raises(ValueError, match="same prediction"):
        native_eval.execute(spec, args)
    alias.unlink()
    alias.write_bytes(b"right")
    native_eval.execute(spec, args)
    saved = list((tmp_path / "results/upstream").glob("*/predictions.json"))
    assert any(native_eval.load(path) == {"sample": str(alias)} for path in saved)
    spec.preflight.assert_not_called()
    spec.evaluate.assert_not_called()


def test_gpu_selection_respects_visibility(monkeypatch):
    monkeypatch.delenv("VCAP_GPUS", raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "5,3")
    assert runner.gpu_ids() == ["5", "3"]
    assert runner.physical_gpu("cuda:0") == "5"
    assert runner.physical_gpu("cuda:1") == "3"
    with pytest.raises(ValueError):
        runner.physical_gpu("cuda:2")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert runner.gpu_ids() == []


def test_physics_iq_rejects_incomplete_selections(tmp_path):
    from benchmarks.physics_iq.adapter import build_physics_iq_manifest

    with pytest.raises(ValueError, match="198"):
        build_physics_iq_manifest(tmp_path, tmp_path, tmp_path / "manifest", "full", 1)


def test_videoscience_weights_and_missing_rubric():
    rubric = dict.fromkeys(WEIGHTS, 1)
    rubric["expected_phenomenon"] = 4
    assert compute_videoscience_scores([rubric])["overall"] == 1.9
    del rubric["coherence"]
    with pytest.raises(ValueError, match="coherence"):
        compute_videoscience_scores([rubric])


@pytest.mark.parametrize("value", [None, float("nan"), 0, 6, True])
def test_invalid_judge_scores_are_never_averaged(value):
    with pytest.raises(ValueError, match="judge"):
        aggregate(["test"], lambda key, n: {"pg": value, "scc": 4, "sc": 2}, lambda key: 0.5)


def test_sci_three_rounds_and_vt(tmp_path):
    for p in ["parsed/model", "vt/model"]:
        (tmp_path / p).mkdir(parents=True)
    for i in (1, 2, 3):
        native_eval.save(
            tmp_path / f"parsed/model/x_round_{i}.json",
            {"scores": {"pg": i, "scc": 3, "sc": 4, "lpf": 1}},
        )
    native_eval.save(tmp_path / "vt/model/x.json", {"VT": 1.0})
    assert science_summary(tmp_path, ["x"])["mean"]["Overall"] == 3.5
    (tmp_path / "parsed/model/x_round_2.json").unlink()
    with pytest.raises(FileNotFoundError):
        science_summary(tmp_path, ["x"])


def test_pair_rejects_duplicate_or_mismatched_cases(tmp_path):
    dirs = [tmp_path / "left", tmp_path / "right"]
    for d, arm in zip(dirs, ["minimax_h3", "vcap"]):
        d.mkdir()
        native_eval.save(d / "complete.json", {"generator": arm, "cases": ["a", "b"], "judge": "q"})
        (d / "manifest.jsonl").write_text("inputs")
    assert verify_pair(*dirs)["cases"] == 2
    for change in (
        {"config_sha256": "different"},
        {"planner": {"model": "another"}},
        {"judge": "another"},
        {"cases": ["a", "a"]},
        {"cases": ["b"]},
    ):
        native_eval.save(
            dirs[1] / "complete.json",
            {"generator": "vcap", "cases": ["a", "b"], "judge": "q", **change},
        )
        with pytest.raises(ValueError):
            verify_pair(*dirs)


@pytest.mark.parametrize("mode", ["i2v", "t2v"])
def test_paired_rollout_is_exact_or_fails(tmp_path, monkeypatch, mode):
    monkeypatch.setattr(minimax_h3, "REPO_ROOT", tmp_path)
    args = {
        "rows": [
            {
                "case": "p",
                "task_mode": mode,
                "width": 64,
                "height": 48,
                "target_frames": 12,
                "instruction": "prompt",
            }
        ],
        "ports": [1],
        "run_label": "x",
        "baseline_dir": tmp_path,
    }
    with pytest.raises(ValueError, match="incompatible"):
        minimax_h3.prepare_i2v_rollouts_for_vcap(**args)
    p = tmp_path / "p.mp4"
    writer = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), 24, (64, 48))
    for _ in range(12):
        writer.write(np.zeros((48, 64, 3), np.uint8))
    writer.release()
    (row,) = minimax_h3.prepare_i2v_rollouts_for_vcap(**args)
    assert Path(row["video_path"]) == p
    assert row["num_frames"] == 12

    assert row["h3_stage1_rollout_path"] == str(p)
    args["rows"][0]["target_frames"] = 13
    with pytest.raises(ValueError, match="incompatible"):
        minimax_h3.prepare_i2v_rollouts_for_vcap(**args)


def test_replay_requires_exactly_three_judgments_and_one_vt(tmp_path):
    from benchmarks.sci_vbench.replay import replay

    rubric = native_eval.jsonl(tmp_path / "rubric", [{"id": "x"}])
    rows = [{"model": "h3", "video_id": "x", "round": i, "pg": i, "sc": 2, "scc": 2} for i in (1, 2, 3)]
    judge = native_eval.jsonl(tmp_path / "judge", rows)
    vt = native_eval.jsonl(tmp_path / "vt", [{"model": "h3", "video_id": "x", "VT": 0.25}])
    assert replay(rubric, judge, vt, "h3")["mean"]["Overall"] == 2.0
    for invalid in (rows[:2], rows + [rows[-1]]):
        native_eval.jsonl(judge, invalid)
        with pytest.raises(ValueError):
            replay(rubric, judge, vt, "h3")


def test_cove_summary_averages_all_eligible_tasks(tmp_path):
    work = tmp_path / "official-test"
    work.mkdir()
    (work / "objective.csv").write_text("AES,MF,SSIM\n1,,0\n3,5,\n5,1,1\n")
    (work / "subjective.csv").write_text("UAS,IFS\n75,80\n")
    result = summarize(tmp_path)
    assert result["objective"] == {"AES": 3, "MF": 3, "SSIM": 0.5}
    assert result["objective_counts"] == {"AES": 3, "MF": 2, "SSIM": 2}
    assert result["subjective"] == {"UAS": 75, "IFS": 80}


def test_vbvr_length_is_independent_of_solution(tmp_path, monkeypatch):
    monkeypatch.delenv("VCAP_RESOLUTION_MODE", raising=False)
    item = tmp_path / "VBVR-Pro-Bench-Video/In-Domain_50/demo/00000"
    item.mkdir(parents=True)
    (item / "prompt.txt").write_text("Solve.")
    Image.new("RGB", (1024, 1024)).save(item / "first_frame.png")
    from benchmarks.vbvr_pro import adapter

    def probe(path):
        assert path.name != "ground_truth.mp4"
        return VideoMeta(1024, 1024, 24, 24, 1)

    monkeypatch.setattr(adapter, "probe_video", probe)

    def row(**kwargs):
        return native_eval.load(
            build_vbvr_pro_manifest(data_dir=tmp_path, manifest_out=tmp_path / "m", **kwargs)
        )

    before = row()
    (item / "ground_truth.mp4").write_bytes(b"never open me")
    (item / "final_frame.png").touch()
    assert before == row()
    assert (before["target_frames"], before["width"], before["height"]) == (
        124,
        1024,
        1024,
    )
    assert row(target_frames=192)["target_frames"] == 192
    with pytest.raises(ValueError, match="H3 length"):
        row(target_frames=120)


def test_phycove_retains_generated_grid_only_for_h3(tmp_path, monkeypatch):
    monkeypatch.delenv("VCAP_RESOLUTION_MODE", raising=False)
    (tmp_path / "source.mp4").touch()
    edit = {
        "global_id": "scene/edit",
        "scene": "scene",
        "case_id": "edit",
        "source_video": "source.mp4",
        "edited_video": "gt.mp4",
    }
    native_eval.save(tmp_path / "benchmark_manifest.json", {"edits": [edit]})
    monkeypatch.setattr(
        "benchmarks.phycove.adapter.probe_video",
        lambda p: VideoMeta(1280, 720, 96, 24, 4),
    )
    row = native_eval.load(
        build_phycove_manifest(data_dir=tmp_path, split="sim", manifest_out=tmp_path / "m")
    )
    assert row["h3_keep_model_length"] and (row["width"], row["height"]) == (1344, 768)
    monkeypatch.setattr(
        "benchmarks.common.media.probe_video",
        lambda p: VideoMeta(1344, 768, 107, 24, 107 / 24),
    )
    native_eval._check_render(row, tmp_path / "out.mp4", "minimax_h3")
    with pytest.raises(ValueError, match="expected"):
        native_eval._check_render(row, tmp_path / "out.mp4", "vcap")


@pytest.mark.parametrize("key", ["rbench", "robojudge"])
@pytest.mark.parametrize("mode", [None, "native_768p", "native"])
def test_manipulation_resolution_in_selection_matches_manifest(key, mode, tmp_path, monkeypatch):
    import hashlib

    from benchmarks.embodied.native import spec_for
    from benchmarks.embodied.tasks import REVISIONS

    if mode:
        monkeypatch.setenv("VCAP_RESOLUTION_MODE", mode)
    else:
        monkeypatch.delenv("VCAP_RESOLUTION_MODE", raising=False)
    image = tmp_path / "imgs/object.jpg"
    image.parent.mkdir()
    Image.new("RGB", (1920, 1080)).save(image)
    digest = hashlib.sha256(image.read_bytes()).hexdigest()
    data = []
    for i in range(50):
        if key == "rbench":
            data.append(
                {
                    "name": f"common_manipulation_{i + 1:04d}",
                    "image_path": image.name,
                    "prompt": "Move.",
                    "robotic manipulator": "arm",
                }
            )
        else:
            data.append(
                {
                    "item_id": f"common50_{i:04d}",
                    "init_frame": "imgs/object.jpg",
                    "init_frame_sha256": digest,
                    "instruction": "Move.",
                    "embodiment": "arm",
                    "instruction_sha256": hashlib.sha256(b"Move.").hexdigest(),
                    "generation_prompt": "Move.",
                }
            )
    native_eval.save(tmp_path / REVISIONS[key][2], data)
    spec = spec_for(key)
    args = cli.parse_args(
        spec,
        argv=[
            "--data-dir",
            str(tmp_path),
            "--results-dir",
            str(tmp_path / "results"),
            "--limit",
            "1",
        ],
    )
    chosen = native_eval.select(spec, args, tmp_path, "vcap", key, None)
    assert chosen.metadata["resolution_mode"] == (mode or "640p")
    row = chosen.rows[0]
    expected = {None: (640, 352), "native_768p": (1280, 704), "native": (1920, 1056)}
    assert (row["width"], row["height"]) == expected[mode]


def test_invalid_resolution_is_rejected(monkeypatch):
    monkeypatch.setenv("VCAP_RESOLUTION_MODE", "native_786p")
    with pytest.raises(ValueError, match="resolution mode"):
        aligned_resolution(1920, 1080)


def test_rbench_override_reaches_scorer_and_metadata(tmp_path, monkeypatch):
    from benchmarks.embodied import native

    monkeypatch.setenv("RBENCH_JUDGE_MODEL", "alternate-judge")
    spec = native.spec_for("rbench")
    evaluation = Mock(key="rbench", out=tmp_path, repo=tmp_path, data=tmp_path, rows=[])
    monkeypatch.setattr(native, "load", lambda path: {})
    monkeypatch.setattr(native, "check_ids", Mock())
    spec.evaluate(evaluation)
    assert spec.judge.startswith("alternate-judge ")
    assert evaluation.run.call_args.kwargs["RBENCH_JUDGE_MODEL"] == "alternate-judge"


def test_robojudge_reports_missing_checkpoint_before_generation(tmp_path, monkeypatch):
    from benchmarks.robojudge.native import SPEC

    monkeypatch.setenv("ROBOJUDGE_CKPT", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="robojudge/setup.sh"):
        SPEC.preflight(tmp_path, tmp_path, [], sys.executable)


@pytest.mark.parametrize("name", ["judge.py", "descriptions.csv", "tasks.json", "rubric.txt"])
def test_pinned_evaluator_detects_modified_inputs(tmp_path, name):
    import subprocess

    from benchmarks.upstream import verify

    def git(*args):
        return subprocess.check_output(["git", "-C", tmp_path, *args], text=True).strip()

    git("init", "--quiet")
    tracked = tmp_path / name
    tracked.write_text("original")
    git("add", name)
    git(
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.org",
        "commit",
        "--no-gpg-sign",
        "-qm",
        "fixture",
    )
    rev = git("rev-parse", "HEAD")
    (tmp_path / "report.json").write_text("{}")
    verify(tmp_path, rev)
    with pytest.raises(ValueError, match="Expected"):
        verify(tmp_path, "0" * 40)
    tracked.write_text("changed")
    with pytest.raises(ValueError, match="Modified evaluator files"):
        verify(tmp_path, rev)
    git("add", name)
    with pytest.raises(ValueError, match="Modified evaluator files"):
        verify(tmp_path, rev)


def test_phyworld_summary_requires_all_three_metrics(tmp_path):
    from benchmarks.phyworldbench_antiphysics.native import summarize as summarize_cap

    analysis = tmp_path / "analysis.txt"
    report = (
        "Percentage of Objects and Events being Yes: 64.00%\n"
        "Percentage of All Standards being Yes: 50.00%\n"
    )
    analysis.write_text(report)
    with pytest.raises(ValueError, match="cap_everything_yes_pct"):
        summarize_cap(tmp_path)
    analysis.write_text(report + "Percentage of Everything being Yes: 33.33%\n")
    assert summarize_cap(tmp_path)["cap_everything_yes_pct"] == 33.33


def test_rbench_rejects_boolean_total():
    from benchmarks.embodied.rbench_score import AXES, validate

    scores = {axis: {"score": 3} for axis in AXES}
    with pytest.raises(ValueError, match="invalid total"):
        validate({**scores, "total": {"score": True}})
