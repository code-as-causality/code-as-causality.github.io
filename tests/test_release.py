"""Regression checks for the self-contained Code as Causality v20.49 pipeline."""

import json
from dataclasses import replace

import numpy as np
import pytest
import yaml

from vcap import fields, orchestrator, planner
from vcap.config import DEFAULT_CONFIG, Config, load_config


def clean_environment(monkeypatch):
    for name in (
        "CODEX_MODEL",
        "CODEX_EFFORT",
        "CODEX_WORKERS",
        "AUTHOR_WORKERS",
        "RUNS_ROOT",
        "SAM3_CACHE",
        "COMFY_INPUT",
    ):
        monkeypatch.delenv("VCAP_" + name, raising=False)


def test_default_config_does_not_depend_on_working_directory(tmp_path, monkeypatch):
    clean_environment(monkeypatch)
    monkeypatch.chdir(tmp_path)
    cfg = load_config()
    assert cfg == Config() == load_config("config.yaml")
    assert cfg.version == "v20.49"
    assert cfg.discrete_sampler_mode == "semantic_7x4"
    assert cfg.physics_respect_vacated_mask
    assert cfg.prompts.sha256() == "0e815e439480c71a7215a5fd1207fb361c4a303cc5f476d26aefd9f14afaafd8"


def test_bad_settings_are_rejected_before_planning(tmp_path, monkeypatch):
    clean_environment(monkeypatch)
    target = tmp_path / "invalid.yaml"
    for change in (
        {"version": "old"},
        {"prompts_from": "parent.yaml"},
        {"video": {"fps": 30}},
        {"editing": {"discrete_sampler_mode": "unknown"}},
        {"editing": {"post_render_critic": "no"}},
    ):
        data = yaml.safe_load(DEFAULT_CONFIG.read_text())
        data.update(change)
        target.write_text(yaml.safe_dump(data))
        with pytest.raises(ValueError):
            load_config(target)


def test_model_override_covers_perception_author_and_critic(monkeypatch):
    monkeypatch.setenv("VCAP_CODEX_MODEL", "fixture-model")
    cfg = load_config()
    assert cfg.codex_model == cfg.codex_perception_model == cfg.codex_critic_model == "fixture-model"


@pytest.mark.parametrize(("mode", "expected"), [("physics", 0.4), ("character", 1.0)])
def test_vacated_background_at_low_sigma(mode, expected):
    c = load_config()
    authored = np.full((64, 64), 0.4, dtype=np.float32)
    empty = np.zeros_like(authored, dtype=bool)
    spec = dict(edit_mode=mode, sigma_start=0.58, new_pixel_strength=1.0, edit=[], context=[])
    alpha, noise, identity = fields.regional_fields(
        {},
        spec,
        0,
        authored,
        empty,
        empty,
        8,
        1.0,
        physics_respect_vacated_mask=c.physics_respect_vacated_mask,
        progress_space_mask=c.progress_space_mask,
        unclamp_mid_write_mask=c.unclamp_mid_write_mask,
    )
    np.testing.assert_allclose(alpha, 1.0)
    np.testing.assert_allclose(noise, expected, atol=1e-6)
    np.testing.assert_allclose(identity, 0.0)


def test_critic_validates_changes_and_skips_identical_rerenders():
    spec = dict(
        edit_mode="physics",
        redraw_strength="polish_seams",
        source_retention="none",
        caption="A ball rolls.",
        src_caption="",
        perm_bg_redraw="none",
    )
    request = {"action": "rerender", "issue": "Adjust the seam.", "perm_bg_redraw": "soft"}
    response = planner.validate_post_render_critic_response(request, current_spec=spec, perm_bg_frac=0)
    assert response["action"] == "accept" and response["downgraded_noop"]
    changed = planner.validate_post_render_critic_response(request, current_spec=spec, perm_bg_frac=0.03)
    assert changed["action"] == "rerender" and changed["perm_bg_target_b"] == 0.65
    with pytest.raises(ValueError, match="Invalid pair"):
        planner.validate_post_render_critic_response(
            dict(request, source_retention="strong"), current_spec=spec
        )
    with pytest.raises(ValueError, match="complete revised"):
        planner.validate_post_render_critic_response(dict(request, action="revise_code"), current_spec=spec)


def test_critic_can_repair_failed_revisions(monkeypatch):
    repaired = "def edit_video(frames, masks): return frames.copy()"

    def respond(prompt, images, validate, **kwargs):
        assert "fixture traceback" in prompt and "move the cup" in prompt
        assert not images and kwargs["session_id"] == "critic"
        with pytest.raises(ValueError):
            validate({"code": " "})
        return validate({"code": repaired}), {}

    monkeypatch.setattr(planner.codex, "ask_json", respond)
    code, _ = planner.fix_revised_code(
        code="broken",
        error="fixture traceback",
        instruction="move the cup",
        names={"A0": "cup"},
        frame_shape=(4, 16, 16, 3),
        session_id="critic",
    )
    assert code == repaired


def test_pipeline_batches_preserve_order_and_failures(tmp_path, monkeypatch):
    cfg = replace(load_config(), runs_root=tmp_path)
    manifest = tmp_path / "input.jsonl"
    manifest.write_text("".join(f'{{"case": "{i}"}}\n' for i in range(5)))
    batches = []

    def process(rows, *args):
        cases = [r["case"] for r in rows]
        batches.append(cases)
        failed = {"1": "source read failed"} if "1" in cases else {}
        return len(rows) - len(failed), failed, {"total_s": 1.5}

    monkeypatch.setattr(orchestrator, "_run_batch", process)
    report = orchestrator.run_pipeline(manifest_path=manifest, run_label="test", cfg=cfg, ports=[1])
    assert batches == [["0", "1"], ["2", "3"], ["4"]]
    assert report["completed"] == 4 and report["failed"] == {"1": "source read failed"}
    assert report["timings"]["total_s"] == 4.5

    manifest.write_text(json.dumps({"case": "../other"}))
    with pytest.raises(ValueError, match="case ID"):
        orchestrator.run_pipeline(manifest_path=manifest, run_label="test", cfg=cfg)


@pytest.mark.parametrize("discard,preauthor", [(False, False), (True, False), (True, True)])
def test_optional_cache_cleanup_only_frees_new_completed_edits(tmp_path, monkeypatch, discard, preauthor):
    cfg = replace(load_config(), runs_root=tmp_path)
    manifest = tmp_path / "input.jsonl"
    cases = ("saved", "ok", "failed", "incomplete")
    manifest.write_text("".join(json.dumps({"case": key}) + "\n" for key in cases))
    results = tmp_path / "trial/results"
    (results / "saved").mkdir(parents=True)
    cache = ("compiled_fields.npz", "authored_pixels.npy")

    def batch(rows, *args):
        for row in rows:
            folder = results / row["case"]
            folder.mkdir(exist_ok=True)
            for name in (*cache, "video_cap_final.mp4", "edit_video.py"):
                (folder / name).write_bytes(b"original")
            if row["case"] != "incomplete":
                (folder / "summary.json").write_text("{}")
        return 3, {"failed": "failed render"}, {}

    monkeypatch.setattr(orchestrator, "_run_batch", batch)
    orchestrator.run_pipeline(
        manifest_path=manifest,
        run_label="trial",
        cfg=cfg,
        ports=[1, 2],
        preauthor_only=preauthor,
        discard_render_cache=discard,
    )
    for case in cases:
        folder = results / case
        keep = case != "ok" or preauthor or not discard
        for name in cache:
            assert (folder / name).is_file() == keep
        for name in ("video_cap_final.mp4", "edit_video.py"):
            assert (folder / name).read_bytes() == b"original"
