"""Unit tests for the Code as Causality codebase."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from benchmarks.common import native_eval
from vcap import (
    orchestrator,
    ownership,
    planner,
    sam3,
)
from vcap.config import load_config


def test_compiled_draft_sanity_guard():
    frames = np.full((4, 32, 32, 3), 30, dtype=np.uint8)
    raw = frames.copy()
    raw[:, 8:24, 8:24] = 180
    alpha = np.zeros((4, 32, 32), dtype=np.float32)
    alpha[:, 8:24, 8:24] = 1.0

    stats = planner.validate_compiled_draft_sanity(frames, raw, raw, alpha, 0, 3)
    assert stats["survival_ratio"] == pytest.approx(1.0)
    assert stats["edit_mae"] >= 100.0

    # Clipped/hollowed draft fails sanity check
    clipped = frames.copy()
    clipped[:, 8:10, 8:10] = 180
    with pytest.raises(ValueError, match="clipped"):
        planner.validate_compiled_draft_sanity(frames, raw, clipped, alpha, 0, 3)


def test_sam_pool_multi_worker_slots():
    pool = sam3.PersistentSamPool([0, 1], workers_per_gpu=2, max_workers=3)
    assert pool.num_workers == 3
    assert pool._worker_gpu_slots == [0, 1, 0]


def test_ownership_repair_removes_displaced_copy_and_preserves_source():
    src = np.full((3, 32, 32, 3), 20, dtype=np.uint8)
    draft = np.full((3, 32, 32, 3), 150, dtype=np.uint8)
    final = draft.copy()
    src_owner = np.zeros((3, 32, 32), dtype=bool)
    src_owner[:, 4:10, 4:10] = True
    gen_owner = np.zeros((3, 32, 32), dtype=bool)
    gen_owner[:, 18:24, 18:24] = True
    writable = ~src_owner
    final[gen_owner] = [240, 10, 10]
    final[src_owner] = src[src_owner]

    repaired, conflict = ownership.repair_conflicts(final, draft, writable, src_owner, gen_owner)
    assert np.array_equal(conflict, gen_owner)
    assert np.array_equal(repaired[src_owner], src[src_owner])
    assert np.allclose(repaired[gen_owner], 150, atol=1)


def test_audit_lossless_mask_mp4_zero_channel_leakage(tmp_path):
    from vcap.video_io import decode_video_rgb, save_lossless_mask_mp4

    # Odd pixel coordinates previously triggered up to 87/255 (0.34) G-channel lam leak under yuv420p
    m_u8 = np.zeros((6, 64, 64), dtype=np.uint8)
    m_u8[:, 15:47, 17:49] = 255
    lam_u8 = np.zeros((6, 64, 64), dtype=np.uint8)
    msk_rgb = np.stack([m_u8, lam_u8, np.zeros_like(m_u8)], axis=-1)

    mp4 = tmp_path / "msk_lossless.mp4"
    save_lossless_mask_mp4(msk_rgb, mp4, fps=24)
    dec = decode_video_rgb(mp4, expected_n=6)
    assert int(dec[..., 1].max()) == 0  # strictly zero lam cross-channel leakage!
    assert int(dec[..., 0][m_u8 == 0].max()) == 0  # strictly zero outward denoise bleed!
    assert int(dec[..., 0][m_u8 == 255].min()) == 255


def test_check_compiled_draft_sparse_localized_edit():
    # A small fast object (e.g. bouncing ball on post-impact frames) changes <10% of the full-duration
    # writable alpha volume, diluting global p90 to 0.00 despite high-contrast surviving pixels.
    frames = np.full((20, 64, 64, 3), 100, dtype=np.uint8)
    alpha = np.ones((20, 64, 64), dtype=np.float32)  # large writable union across all 20 frames
    draft = frames.copy()
    draft[15:19, 20:32, 20:32] = 180  # 4 * 144 = 576 pixels with delta=80 (<1% of alpha volume)
    metrics = planner.validate_compiled_draft_sanity(frames, draft, draft, alpha, 0, 19)
    assert metrics["survival_ratio"] == 1.0
    assert metrics["edit_p90"] == 0.0  # global p90 diluted, yet clear localized edit passes!

    # Truly faint wash across the writable region MUST still be rejected.
    faint = frames.copy()
    faint[15:19, 20:32, 20:32] = 110  # delta=10 (< 15.0)
    with pytest.raises(ValueError, match="too faint"):
        planner.validate_compiled_draft_sanity(frames, faint, faint, alpha, 0, 19)


def test_source_and_settings_in_compiled_cache(tmp_path, monkeypatch):
    cfg = replace(load_config(), runs_root=tmp_path)
    assert orchestrator._compile_signature(cfg) == orchestrator._compile_signature(
        replace(cfg, runs_root=tmp_path / "new")
    )
    assert orchestrator._compile_signature(cfg) != orchestrator._compile_signature(
        replace(cfg, flow_shift=98)
    )
    p = tmp_path / "demo/results/probe"
    p.mkdir(parents=True)
    video = np.zeros((5, 32, 32, 3), np.uint8)
    native_eval.save(
        p / "authored_bundle.json",
        {
            "case": "probe",
            "instruction": "x",
            "source_sha256": orchestrator.rgb_hash(video),
            "compile_signature": orchestrator._compile_signature(cfg),
        },
    )
    np.savez(
        p / "compiled_fields.npz",
        draft=video,
        alpha=video[..., 0],
        denoise=video[..., 0],
    )
    manifest = native_eval.jsonl(
        tmp_path / "m.jsonl",
        [
            {
                "case": "probe",
                "instruction": "x",
                "video_path": "v",
                "width": 32,
                "height": 32,
            }
        ],
    )
    monkeypatch.setattr(orchestrator, "load_source_rgb", lambda *a, **kw: video + 255)

    def reauthor(*args, **kwargs):
        raise RuntimeError("source has changed")

    monkeypatch.setattr(orchestrator.planner, "queries", reauthor)
    report = orchestrator.run_pipeline(
        manifest_path=manifest, run_label="demo", cfg=cfg, preauthor_only=True
    )
    assert "source has changed" in report["failed"]["probe"]
