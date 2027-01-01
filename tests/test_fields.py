"""Regression tests for v20.49 spatial fields and background provenance."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from vcap import fields, planner, sandbox


def test_shadow_strength_and_vacated_background():
    T, H, W = 3, 64, 96
    src = np.full((T, H, W, 3), 160, dtype=np.uint8)
    drf = src.copy()
    wm = np.zeros((T, H, W), dtype=np.float32)
    drf[:, 16:36, 20:44] = [230, 230, 230]
    wm[:, 16:36, 20:44] = 1.0
    drf[:, 36:56, 20:76] = [90, 90, 90]
    wm[:, 36:56, 20:76] = 0.70
    drf[:, 16:36, 56:80] = [140, 140, 140]
    wm[:, 16:36, 56:80] = 0.40

    spec = {
        "edit_mode": "character",
        "edit": [],
        "context": [],
        "reference": [],
        "protect": [],
        "strengths": {},
        "new_pixel_strength": 1.0,
        "region_reason": "test",
        "start": 0,
        "end": T - 1,
        "boundary": "normal",
        "sigma_start": 0.85,
        "lam": 0.0,
        "lam_end": 0.0,
        "beta": 1.0,
    }
    _, denoise, identity, _ = fields.build(
        src,
        {},
        spec,
        draw_frame=lambda ti, _p: (drf[ti], wm[ti]),
        distance_buffer_px=24,
        sam_object_wrap=True,
        scale_adaptive_buffer=True,
        st3d_motion_buffer=True,
        progress_space_mask=True,
        unclamp_mid_write_mask=True,
    )
    assert float(denoise[1, 48, 64]) >= 0.60
    assert float(identity[1, 48, 64]) == 0.0
    assert 0.18 <= float(denoise[1, 26, 68]) <= 0.34


def test_apply_perm_bg_provenance_boost_preserves_temporal_donors():
    T, H, W = 2, 48, 64
    alpha = np.zeros((T, H, W), dtype=np.float32)
    alpha[:, 8:40, 8:56] = 1.0
    denoise = alpha.copy()
    perm = np.zeros((T, H, W), dtype=bool)
    perm[:, 12:36, 32:52] = True

    spec = {"sigma_start": 0.58, "lam": 0.0, "pure_removal": True}
    new_den, new_spec = fields.apply_perm_bg_provenance_boost(
        denoise, alpha, perm, spec, perm_bg_target_b=0.65, flow_shift=12.0
    )
    sig_eff = float(new_spec["sigma_start"])
    b_top = sig_eff / (12.0 + sig_eff * (1.0 - 12.0))
    assert b_top == pytest.approx(0.65, abs=0.005)
    b_temp = float(new_den[0, 24, 16]) * b_top
    b0_orig = 0.58 / (12.0 + 0.58 * (1.0 - 12.0))
    assert b_temp == pytest.approx(b0_orig, abs=0.005)
    b_perm = float(new_den[0, 24, 44]) * b_top
    assert b_perm == pytest.approx(0.65, abs=0.01)


def test_sandbox_perm_bg_out_separates_temporal_and_permanent_holes(tmp_path: Path):
    T, H, W = 6, 48, 64
    src = np.full((T, H, W, 3), 170, dtype=np.uint8)
    moving = np.zeros((T, H, W), dtype=bool)
    static_occ = np.zeros((T, H, W), dtype=bool)
    static_occ[:, 12:36, 40:56] = True
    for t in range(T):
        x0 = 4 + 4 * t
        moving[t, 12:28, x0 : x0 + 8] = True
    src[moving] = [30, 30, 220]
    src[static_occ] = [220, 30, 30]
    code = """
import numpy as np
def edit_video(frames, masks):
    hole = masks["A0"] | masks["B0"]
    clean = borrow_background(frames, hole, occluder_mask=hole, dilate_px=2)
    return clean, hole.astype(np.float32) * 0.40
"""
    perm_path = tmp_path / "perm_bg.npy"
    sandbox.run_edit_code(
        code,
        src,
        sam_tracks={"A0": moving, "B0": static_occ},
        sam_names={"A0": "moving", "B0": "static"},
        perm_bg_out=perm_path,
    )
    perm = np.load(perm_path)
    assert bool(perm[0, 24, 48]) is True
    assert bool(perm[0, 20, 6]) is False


def test_semantic_7x4_validation_and_derived_fields():
    # semantic_7x4 accepts all 7 tiers + perm_bg_redraw
    rs, sr, sig, lam = planner.validate_semantic_params("synthesize_strong", "none")
    assert (rs, sr, sig, lam) == ("synthesize_strong", "none", 0.975, 0.0)
    rs2, sr2, sig2, lam2 = planner.validate_semantic_params("synthesize_deep", "none")
    assert (rs2, sr2, sig2, lam2) == ("synthesize_deep", "none", 0.985, 0.0)

    rc = planner.validate_render_controls_response(
        {
            "ok": True,
            "issue": "Clean procedural foreground.",
            "caption": "A metallic vehicle drives smoothly along a sunlit city street.",
            "src_caption": "A compact hatchback drives smoothly along a sunlit city street.",
            "redraw_strength": "synthesize_strong",
            "source_retention": "none",
            "perm_bg_redraw": "soft",
        },
        edit_mode="character",
    )
    assert rc["sigma_start"] == pytest.approx(0.975)
    assert rc["perm_bg_redraw"] == "soft"
    assert rc["perm_bg_target_b"] == pytest.approx(0.65)

    spec = {
        "edit_mode": "character",
        "edit": [],
        "context": [],
        "reference": [],
        "protect": [],
        "redraw_strength": "polish_seams",
        "source_retention": "none",
        "perm_bg_redraw": "structured",
    }
    planner.derive_coupled_fields(spec)
    assert spec["sigma_start"] == pytest.approx(0.58)
    assert spec["perm_bg_target_b"] == pytest.approx(0.82)


def test_full_scene_swap_ghost_island_floor():
    # High-noise full-scene swap (sigma_start=0.985, >= 70% frame edited, draft != src everywhere):
    # an unlocked interior island with write_mask=0.0 must be floored >= 0.30 (no frozen gray ghost!),
    # while an explicit `protect` track must remain strictly locked (alpha=0, denoise=0).
    T, H, W = 4, 64, 96
    src = np.full((T, H, W, 3), 180, dtype=np.uint8)
    drf = np.full((T, H, W, 3), 40, dtype=np.uint8)  # full scene changed (e.g. camera pan + nighttime swap)
    wm = np.ones((T, H, W), dtype=np.float32)
    wm[:, 24:48, 40:56] = 0.0  # accidental 0.0 ghost-risk hole around kept moving subject
    masks = {"A0": np.zeros((T, H, W), dtype=bool)}
    masks["A0"][:, 24:48, 40:56] = True

    spec_unlocked = {
        "edit_mode": "character",
        "edit": [],
        "context": [],
        "reference": [],
        "protect": [],
        "start": 0,
        "end": T - 1,
        "boundary": "normal",
        "sigma_start": 0.985,
        "lam": 0.0,
        "lam_end": 0.0,
        "beta": 1.0,
        "strengths": {},
        "new_pixel_strength": 1.0,
    }
    _, den, _, alpha = fields.build(
        src,
        masks,
        spec_unlocked,
        draw_frame=lambda t, _p: (drf[t], wm[t]),
        progress_space_mask=True,
        unclamp_mid_write_mask=True,
        sam_object_wrap=True,
        distance_buffer_px=24,
        st3d_motion_buffer=True,
    )
    assert float(alpha[:, 30:42, 44:52].mean()) > 0.9
    assert float(den[:, 30:42, 44:52].min()) >= 0.30

    # With explicit `protect: ["A0"]`, the static protected object stays strictly locked (alpha=0, denoise=0)
    spec_locked = dict(spec_unlocked, protect=["A0"])
    _, den_l, _, alpha_l = fields.build(
        src,
        masks,
        spec_locked,
        draw_frame=lambda t, _p: (drf[t], wm[t]),
        progress_space_mask=True,
        unclamp_mid_write_mask=True,
        sam_object_wrap=True,
        distance_buffer_px=24,
        st3d_motion_buffer=True,
    )
    assert float(alpha_l[:, 24:48, 40:56].max()) == 0.0
    assert float(den_l[:, 24:48, 40:56].max()) == 0.0
