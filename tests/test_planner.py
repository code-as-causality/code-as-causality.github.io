"""Exercise perception, the handoff to the author, and the independent critic."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from vcap import config, planner


def test_three_session_architecture_and_handoff(monkeypatch, tmp_path: Path):
    from vcap import codex as vcap_codex

    defaults = config.load_config()
    assert defaults.version == "v20.49"
    assert defaults.share_perception_session is True
    assert defaults.handoff_segmentation_notes is True
    assert defaults.split_author_and_controls is True
    assert defaults.post_render_critic is True
    assert defaults.discrete_sampler_mode == "semantic_7x4"
    assert defaults.prompts.stage_uses("plan_and_author", "segmentation_notes_block")

    from dataclasses import replace

    cfg = replace(
        defaults,
        sam3_cache=tmp_path / "sam3_cache",
        codex_perception_effort="low",
        codex_critic_effort="high",
    )
    frames = np.full((8, 32, 48, 3), 100, dtype=np.uint8)
    calls: list[dict] = []

    def fake_ask_json(prompt, images, validate, **kwargs):
        calls.append({"prompt": prompt, "n_imgs": len(images), **kwargs})
        if len(calls) == 1:
            return validate({"concepts": ["person", "cast shadow"]}), {"session_id": "sess_A_123"}
        if len(calls) == 2:
            return validate(
                {
                    "ok": False,
                    "reason": "Cast shadow beside the subject was missed by text tracking.",
                    "extra_concepts": ["floor shadow"],
                    "point_prompts": [
                        {
                            "name": "cast shadow",
                            "frame_index": 2,
                            "points": [[0.4, 0.7]],
                            "point_labels": [1],
                        }
                    ],
                }
            ), {"session_id": "sess_A_123"}
        if len(calls) == 3:
            raise RuntimeError("simulated expired session resume")
        if len(calls) == 4:
            return validate(
                {
                    "ok": True,
                    "reason": "All objects cleanly segmented.",
                    "extra_concepts": [],
                    "point_prompts": [],
                }
            ), {}
        # Session C: post_render_critic
        return validate({"action": "accept", "issue": "Output is clean and photographic."}), {
            "session_id": "sess_C_999"
        }

    monkeypatch.setattr(vcap_codex, "ask_json", fake_ask_json)

    sink: dict = {}
    concepts = planner.queries(frames, "Remove the object.", cfg, session_sink=sink)
    assert concepts == ["person", "cast shadow"]
    assert sink["session_id"] == "sess_A_123"
    assert calls[0]["persist_session"] is True
    assert calls[0]["effort"] == "low"

    masks = {"A0": np.ones((8, 32, 48), dtype=bool)}
    names = {"A0": "person"}
    ref = planner.check_and_plan_sam3_refinement(
        frames, masks, names, "Remove the object.", tmp_path / "ref1", cfg, session_id=sink["session_id"]
    )
    assert ref["ok"] is False
    assert ref["session_resumed"] is True
    assert calls[1]["session_id"] == "sess_A_123"
    assert calls[1]["effort"] == "low"

    # Fallback when resume fails -> fresh call succeeds cleanly with session_resumed=False
    ref_fb = planner.check_and_plan_sam3_refinement(
        frames, masks, names, "Remove the object.", tmp_path / "ref2", cfg, session_id="expired_sid"
    )
    assert ref_fb["ok"] is True
    assert ref_fb["session_resumed"] is False
    assert calls[2]["session_id"] == "expired_sid"
    assert calls[3].get("session_id") is None

    handoff = planner.format_segmentation_notes(ref, {"A0": "person", "P9_1": "cast shadow"})
    assert "Cast shadow beside the subject was missed" in handoff
    assert "P9_1='cast shadow'" in handoff
    assert "'floor shadow'" in handoff

    # 3b. Verify Session B (plan_and_author) receives handoff text in a fresh session and logs 3-session receipt
    def fake_ask_json_author(prompt, images, validate, **kwargs):
        calls.append({"prompt": prompt, "n_imgs": len(images), **kwargs})
        if kwargs.get("persist_session"):
            return validate(
                {
                    "edit_mode": "character",
                    "code": (
                        "def edit_video(frames, masks):\n"
                        "    out = frames.copy()\n"
                        "    out[:, 4:20, 4:20] = 200\n"
                        "    wm = np.zeros(frames.shape[:3], dtype=np.float32)\n"
                        "    wm[:, 4:20, 4:20] = 1.0\n"
                        "    return out, wm\n"
                    ),
                }
            ), {"session_id": "sess_B_456"}
        return validate(
            {
                "ok": True,
                "issue": "Draft is clean.",
                "caption": "Empty background scene.",
                "src_caption": "Object in background scene.",
                "redraw_strength": "polish_minimal",
                "source_retention": "none",
                "perm_bg_redraw": "none",
            }
        ), {"session_id": "sess_B_456"}

    def fake_executor(code, fr, **kwargs):
        out = fr.copy()
        out[:, 4:20, 4:20] = 200
        wm = np.zeros(fr.shape[:3], dtype=np.float32)
        wm[:, 4:20, 4:20] = 1.0
        return out, wm

    monkeypatch.setattr(vcap_codex, "ask_json", fake_ask_json_author)
    spec_b, _, receipt_b, _ = planner.plan_and_author(
        frames,
        {"A0": np.ones((8, 32, 48), dtype=bool), "P9_1": np.ones((8, 32, 48), dtype=bool)},
        {"A0": "person", "P9_1": "cast shadow"},
        "Remove the object.",
        tmp_path / "author_b",
        cfg,
        executor=fake_executor,
        segmentation_notes=handoff,
    )
    assert handoff in calls[4]["prompt"]
    assert calls[4].get("session_id") is None
    assert calls[4]["persist_session"] is True
    assert calls[5].get("session_id") == "sess_B_456"
    assert receipt_b["session_architecture"] == "3-session"
    assert receipt_b["handoff_segmentation_notes"] is True
    assert spec_b["redraw_strength"] == "polish_minimal"

    monkeypatch.setattr(vcap_codex, "ask_json", fake_ask_json)
    critic_res, critic_meta = planner.post_render_critic(
        src_rgb=frames,
        draft_rgb=frames,
        final_rgb=frames,
        instruction="Remove the object.",
        spec={
            "start": 0,
            "end": 7,
            "edit_mode": "character",
            "redraw_strength": "polish_minimal",
            "source_retention": "none",
            "perm_bg_redraw": "none",
            "caption": "Empty background scene.",
            "src_caption": "Object in background scene.",
        },
        code="def edit_video(frames, masks): return frames",
        perm_bg_frac=0.0,
        out_dir=tmp_path / "critic",
        names={"A0": "person"},
        cfg=cfg,
    )
    assert critic_res["action"] == "accept"
    assert critic_meta["session_id"] == "sess_C_999"
    assert calls[-1].get("session_id") is None
    assert calls[-1]["persist_session"] is True
    assert calls[-1]["effort"] == "high"


def test_dense_per_timestamp_triplet_critic(monkeypatch, tmp_path: Path):
    import cv2

    from vcap import codex as vcap_codex

    defaults = config.load_config()
    assert defaults.version == "v20.49"
    assert defaults.post_critic_frame_stride == 4
    assert defaults.post_critic_max_timestamps == 0
    assert defaults.post_critic_layout == "per_timestamp_triplet"
    assert defaults.post_critic_inject_anomalies is True
    assert defaults.share_perception_session is True
    assert defaults.handoff_segmentation_notes is True
    assert defaults.prompts.stage_uses("post_render_critic", "view_desc")

    src = np.full((96, 16, 24, 3), 100, dtype=np.uint8)
    drf = np.full((96, 16, 24, 3), 100, dtype=np.uint8)
    fin = np.full((96, 16, 24, 3), 100, dtype=np.uint8)
    fin[19] = 240  # single-frame flicker jump (+140) at odd frame 19
    for k, val in enumerate([130, 160, 190, 220, 250, 220, 190, 160, 130], start=47):
        fin[k] = val  # smooth drift peaking at odd frame 51 (max step 30, max |FINAL-DRAFT| = 150)
    idxs_plain = planner.select_post_critic_timestamps(
        src, drf, fin, 0, 95, stride=4, inject_anomalies=False
    )
    assert len(idxs_plain) == 25 and idxs_plain[0] == 0 and idxs_plain[-1] == 95
    idxs_anom = planner.select_post_critic_timestamps(src, drf, fin, 0, 95, stride=4, inject_anomalies=True)
    assert 19 in idxs_anom and 51 in idxs_anom and len(idxs_anom) == 27

    src_l = np.full((12, 384, 640, 3), 40, dtype=np.uint8)
    drf_l = np.full((12, 384, 640, 3), 120, dtype=np.uint8)
    fin_l = np.full((12, 384, 640, 3), 210, dtype=np.uint8)
    paths_l, desc_l = planner.save_per_timestamp_triplet_post_critic_frames(
        src_l, drf_l, fin_l, [0, 4, 8, 11], tmp_path / "triplets_land"
    )
    assert len(paths_l) == 4
    assert "vertical 3-row" in desc_l
    im_l = cv2.imread(str(paths_l[0]))
    assert im_l.shape == (3 * 384 + 4, 640, 3)  # 1156 x 640 native 1:1
    assert abs(float(im_l[200, 320].mean()) - 40.0) < 3.0  # TOP = SRC
    assert abs(float(im_l[386 + 200, 320].mean()) - 120.0) < 3.0  # MIDDLE = DRAFT
    assert abs(float(im_l[772 + 200, 320].mean()) - 210.0) < 3.0  # BOTTOM = FINAL

    src_p = np.full((12, 640, 384, 3), 40, dtype=np.uint8)
    drf_p = np.full((12, 640, 384, 3), 120, dtype=np.uint8)
    fin_p = np.full((12, 640, 384, 3), 210, dtype=np.uint8)
    paths_p, desc_p = planner.save_per_timestamp_triplet_post_critic_frames(
        src_p, drf_p, fin_p, [0, 4, 8, 11], tmp_path / "triplets_port"
    )
    assert len(paths_p) == 4
    assert "horizontal 3-column" in desc_p
    im_p = cv2.imread(str(paths_p[0]))
    assert im_p.shape == (640, 3 * 384 + 4, 3)  # 640 x 1156 native 1:1
    assert abs(float(im_p[320, 200].mean()) - 40.0) < 3.0  # LEFT = SRC
    assert abs(float(im_p[320, 386 + 200].mean()) - 120.0) < 3.0  # MIDDLE = DRAFT
    assert abs(float(im_p[320, 772 + 200].mean()) - 210.0) < 3.0  # RIGHT = FINAL

    seen: list[dict] = []

    def fake_critic_ask(prompt, images, validate, **kwargs):
        seen.append({"prompt": prompt, "images": list(images), **kwargs})
        return validate({"action": "accept", "issue": "Consistent across all stride-4 frames."}), {
            "session_id": "sess_C_48"
        }

    monkeypatch.setattr(vcap_codex, "ask_json", fake_critic_ask)
    res, _ = planner.post_render_critic(
        src_rgb=src_l,
        draft_rgb=drf_l,
        final_rgb=fin_l,
        instruction="Test edit.",
        spec={
            "start": 0,
            "end": 11,
            "edit_mode": "character",
            "redraw_strength": "polish_minimal",
            "source_retention": "none",
            "perm_bg_redraw": "none",
            "caption": "Edited target scene.",
            "src_caption": "Original source scene.",
        },
        code="def edit_video(frames, masks): return frames",
        perm_bg_frac=0.0,
        out_dir=tmp_path / "critidefaults",
        names={"A0": "subject"},
        cfg=defaults,
    )
    assert res["action"] == "accept"
    assert len(seen) == 1
    assert len(seen[0]["images"]) == 4  # frames 0, 4, 8, 11 -> 4 per-timestamp triplets
    assert all(p.name.startswith("triplet_f") for p in seen[0]["images"])
    assert "vertical 3-row 1:1 native-resolution triplets" in seen[0]["prompt"]
