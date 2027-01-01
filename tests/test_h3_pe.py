"""Offline PE checks at the last point before ComfyUI receives each graph."""

from pathlib import Path
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from benchmarks.common import minimax_h3 as h3
from vcap import h3_pe as pe
from vcap import renderer
from vcap.config import Config

BASE = (
    "integrated_multimodal_description: [Shot 1] A blue pen rolls.\n"
    "overall_soundscape: A soft tap.\nnon_diegetic_music: N/A"
)
IMAGE = pe.FIRST + "\n\n" + BASE
EDIT = """subject_definitions:
<Video 1> is the original video.
<Subject 1> is the pen from <Picture 1> with motion from <Video 2>.
summary:
[video editing + reference generation] Replace the pen in <Video 1>.
retention_analysis:
<Video 1>: partially_preserved - keep the table and camera.
<Subject 1>: fully_preserved - keep the pen.
detailed_description:
Live action.
[Shot 1] The blue pen rolls.
overall_soundscape: A soft tap.
non_diegetic_music: N/A"""


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(pe, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(h3, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(pe, "guide", lambda name: name)
    monkeypatch.setattr(h3, "_upload_png", lambda *a, **kw: "in.png")
    monkeypatch.setattr(h3, "save_mp4_rgb", lambda rgb, path, *a, **kw: path.write_bytes(b"video"))
    monkeypatch.setattr(h3, "_stage_file", lambda *a: None)
    monkeypatch.setenv("VCAP_KEEP_H3_WARM", "1")
    return Config(comfy_input=tmp_path / "input")


def test_templates():
    assert pe.validate(IMAGE, "I2VA", ["<Picture 1>"], 5) == IMAGE
    assert pe.validate(EDIT, "Ref2VA", ["<Video 1>", "<Picture 1>", "<Video 2>"], 5) == EDIT
    with pytest.raises(ValueError, match="retention"):
        pe.validate(
            EDIT.replace("fully_preserved", "unknown"),
            "Ref2VA",
            ["<Video 1>", "<Picture 1>", "<Video 2>"],
            5,
        )
    for invalid in [
        BASE + "\noverall_soundscape: extra",
        BASE.replace("N/A", ""),
        BASE.replace("pen", "<Video 1>"),
        BASE.replace("pen", "<Subject 1>"),
        BASE.replace("rolls.", "rolls. [Shot 2] At 00:05.000, the camera cuts to a table."),
        BASE.replace("overall_soundscape", "summary"),
        IMAGE,
    ]:
        with pytest.raises(ValueError):
            pe.validate(invalid, "T2VA", [], 5)


def test_cache_and_strict_failure(tmp_path, monkeypatch, isolated):
    run = Mock(side_effect=[("invalid", {}), (IMAGE, {}), (IMAGE, {})])
    monkeypatch.setattr(pe.codex, "run_codex_once", run)
    frame = np.zeros((32, 32, 3), np.uint8)
    args = dict(media={"<Picture 1>": frame}, frames=120, width=32, height=32, cfg=isolated)
    _, first = pe.enhance("enhanced", "Roll.", **args)
    assert pe.enhance("enhanced", "Roll.", **args)[1]["key"] == first["key"]
    assert run.call_count == 2
    frame[0, 0] = 255
    assert pe.enhance("enhanced", "Roll.", **args)[1]["key"] != first["key"]
    run.side_effect = None
    run.return_value = ("wrong", {})
    with pytest.raises(ValueError):
        pe.enhance("enhanced", "Slide.", **args)
    assert pe.enhance("raw", "Slide.", **args)[0] == "Slide."
    assert run.call_count == 6


@pytest.mark.parametrize("kind,expected", [("i2v", IMAGE), ("t2v", BASE), ("v2v", EDIT)])
def test_manifest_and_graph(kind, expected, tmp_path, monkeypatch, isolated):
    run = Mock(return_value=(expected, {}))
    monkeypatch.setattr(pe.codex, "run_codex_once", run)
    frame = np.zeros((32, 32, 3), np.uint8)
    frames = np.repeat(frame[None], 120, axis=0)
    image = tmp_path / "test.png"
    cv2.imwrite(str(image), frame)
    row = dict(case="p", width=32, height=32, task_mode=kind, instruction="Roll.", target_frames=120)
    if kind == "i2v":
        row["cond_image_path"] = str(image)
    if kind == "v2v":
        movie = tmp_path / "in.mp4"
        movie.touch()
        row.update(video_path=str(movie), ref_image_path=str(image), ref_video_path=str(movie))
        monkeypatch.setattr(h3, "load_source_rgb", lambda *a, **kw: frames)
        monkeypatch.setattr(h3, "_aux_video", lambda *a: frames)
    captured = {}

    def submit(graph, *args, expected_n):
        captured.update(graph["106"]["inputs"])
        return np.zeros((expected_n, 32, 32, 3), np.uint8), {}

    monkeypatch.setattr(h3, "submit_and_decode", submit)
    movie = h3.run_minimax_h3_manifest(rows=[row], run_label="sample", ports=[1], cfg=isolated)["p"]
    assert captured["prompt"] == expected
    assert ("first_frame" in captured) == (kind == "i2v")
    assert (movie.parent / "prompt.txt").read_text().strip() == expected
    info = h3.read_paired_pe(movie, "enhanced")
    assert info["prompt_enhancement"]["prompt"] == expected
    assert not pe.matches(movie.parent, "raw")
    if kind == "v2v":
        assert "ref_videos.ref_video_1" in captured and "ref_images.ref_image_0" in captured
        assert len(run.call_args.args[1]) == 25
    else:
        monkeypatch.setattr(h3, "probe_video", lambda p: Mock(width=32, height=32, num_frames=120, fps=24))
        (staged,) = h3.prepare_i2v_rollouts_for_vcap(
            rows=[row], run_label="paired", ports=[1], baseline_dir=movie.parent.parent, cfg=isolated
        )
        assert staged["h3_stage1_pe"]["prompt"] == expected
        assert Path(staged["video_path"]) == movie
    assert run.call_count == 1


def test_vcap_graph(tmp_path, monkeypatch, isolated):
    src = np.full((5, 32, 32, 3), 90, np.uint8)
    spec = dict(
        start=0,
        end=4,
        lam=0.5,
        lam_end=0.1,
        sigma_start=0.6,
        beta=1,
        caption="Blue pen.",
        src_caption="Red pen.",
    )
    original = BASE.replace("blue", "red")
    run = Mock(side_effect=[(BASE, {}), (original, {})])
    monkeypatch.setattr(pe.codex, "run_codex_once", run)
    monkeypatch.setattr(renderer, "_supports_text_cond_cache", lambda *a: False)
    captured = {}

    def submit(graph, nodes, *a):
        captured.update(graph)
        return {k: src for k in nodes}, {}

    monkeypatch.setattr(renderer, "submit_and_decode_multi", submit)
    _, _, meta = renderer.render_h3_clip(
        case_id="case",
        src_rgb=src,
        draft_rgb=src.copy(),
        denoise_mask=np.ones(src.shape[:3]),
        spec=spec,
        work_dir=tmp_path / "run",
        cache_dir=tmp_path / "vae",
        port=18228,
        cfg=isolated,
        prompt_context={"mode": "enhanced", "instruction": "Make the pen blue."},
    )
    assert captured["111"]["inputs"]["prompt"] == BASE
    assert captured["110"]["inputs"]["prompt"] == original
    assert spec["caption"] == "Blue pen."
    assert meta["prompt_enhancement"]["target"]["prompt"] == BASE


def test_window_rewrite_and_critic_revision(monkeypatch, isolated):
    src = np.zeros((120, 32, 32, 3), np.uint8)
    spec = dict(caption="blue", lam=0.0, lam_end=0.0)
    ctx = dict(
        mode="enhanced",
        instruction="Recolor.",
        windows=[
            {"start": 0, "stop": 124, "prompt_enhancement": {"prompt": "Earlier window"}},
            {"start": 90, "stop": 210, "prompt_enhancement": {"prompt": "Later window"}},
        ],
    )
    run = Mock(return_value=(BASE, {}))
    monkeypatch.setattr(pe.codex, "run_codex_once", run)
    _, records = pe.edit_prompts(ctx, spec, src, src, None, 90, isolated)
    assert "Later window" in records["target"]["instruction"]
    assert "Earlier window" not in records["target"]["instruction"]
    assert "source" not in records
    _, revised = pe.edit_prompts(ctx, dict(spec, caption="red"), src, src, None, 90, isolated)
    assert revised["target"]["key"] != records["target"]["key"]
    assert run.call_count == 2
    assert pe.edit_prompts({"mode": "raw"}, spec, src, src, None, 90, isolated) == (spec, {})


def test_codex_only(monkeypatch, isolated):
    monkeypatch.delenv("H3_PROMPT_MODE", raising=False)
    assert pe.default_mode() == "enhanced"
    assert set(pe.MODES) == {"raw", "enhanced"}
    # With the public guides installed, the only inference call goes through Codex.
    monkeypatch.setattr(
        pe.requests.sessions.Session, "request", lambda *a, **kw: pytest.fail("Unexpected HTTP")
    )
    run = Mock(return_value=(BASE, {}))
    monkeypatch.setattr(pe.codex, "run_codex_once", run)
    prompt, receipt = pe.enhance(
        pe.default_mode(), "Roll.", cfg=isolated, frames=120, width=320, height=320
    )
    assert prompt == BASE and receipt["model"] == isolated.codex_model
    run.assert_called_once()
    monkeypatch.setenv("H3_PROMPT_MODE", "unsupported")
    with pytest.raises(ValueError, match="H3_PROMPT_MODE"):
        pe.default_mode()
