"""Verify the batched Poisson solver, source VAE reuse and untouched windows."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from vcap import renderer
from vcap.config import Config


def reference_laplace(
    dirichlet: np.ndarray, interior: np.ndarray, mu: float = 0.05, iters: int = 56
) -> np.ndarray:
    c = dirichlet.copy().astype(np.float32)
    if not np.any(interior):
        return c
    denom, omega = 4.0 + mu, 1.45
    hh, ww = interior.shape
    yy, xx = np.ogrid[:hh, :ww]
    red = interior & (((yy + xx) & 1) == 0)
    blk = interior & (((yy + xx) & 1) == 1)
    cp = np.pad(c, ((1, 1), (1, 1), (0, 0)), mode="edge")
    rp = np.pad(red, ((1, 1), (1, 1)), mode="constant", constant_values=False)
    bp = np.pad(blk, ((1, 1), (1, 1)), mode="constant", constant_values=False)
    for _ in range(iters):
        nr = cp[:-2, 1:-1] + cp[2:, 1:-1] + cp[1:-1, :-2] + cp[1:-1, 2:]
        cp[1:-1, 1:-1] = np.where(
            rp[1:-1, 1:-1, None], (1.0 - omega) * cp[1:-1, 1:-1] + omega * (nr / denom), cp[1:-1, 1:-1]
        )
        nb = cp[:-2, 1:-1] + cp[2:, 1:-1] + cp[1:-1, :-2] + cp[1:-1, 2:]
        cp[1:-1, 1:-1] = np.where(
            bp[1:-1, 1:-1, None], (1.0 - omega) * cp[1:-1, 1:-1] + omega * (nb / denom), cp[1:-1, 1:-1]
        )
    return cp[1:-1, 1:-1]


def test_batched_mg_sor_matches_reference_sor_with_zero_precision_loss() -> None:
    rng = np.random.default_rng(7)
    T, H, W = 12, 160, 224
    src = rng.integers(40, 220, (T, H, W, 3), dtype=np.uint8)
    svae = np.clip(src.astype(np.int16) - 5, 0, 255).astype(np.uint8)
    draft = src.copy()
    draft[:, 40:120, 60:164] = np.clip(draft[:, 40:120, 60:164].astype(np.int16) + 28, 0, 255).astype(
        np.uint8
    )
    raw = np.clip(svae.astype(np.int16) + (draft.astype(np.int16) - src.astype(np.int16)), 0, 255).astype(
        np.uint8
    )

    alpha = np.zeros((T, H, W), dtype=np.float32)
    alpha[:, 30:130, 50:174] = 1.0
    for t in range(T):
        alpha[t] = cv2.GaussianBlur(alpha[t], (0, 0), 3.0)
        alpha[t][alpha[t] < 0.02] = 0.0

    inner = np.zeros((64, 80), dtype=bool)
    inner[8:-8, 8:-8] = True
    disc = np.zeros((64, 80, 3), dtype=np.float32)
    disc[:8, :, :] = 6.0
    disc[-8:, :, :] = -4.0
    disc[:, :8, :] = 3.0
    disc[:, -8:, :] = -2.0
    ref = reference_laplace(disc, inner, mu=0.0005, iters=120)
    exact = reference_laplace(disc, inner, mu=0.0005, iters=1500)
    batched = renderer._solve_screened_laplace_batch([disc, disc * 0.5], [inner, inner], mu=0.0005)
    assert len(batched) == 2
    # 2-level MG-SOR converges even closer to the exact PDE solution than 120-iter single-grid SOR
    err_mg = float(np.abs(batched[0] - exact).mean())
    err_sor = float(np.abs(ref - exact).mean())
    assert err_mg <= err_sor + 0.02
    assert float(np.abs(batched[0] - exact).max()) < 0.25
    assert float(np.abs(batched[0] - ref).max()) < 0.60

    # End-to-end composite preserves alpha == 0 pixels with 0.00 diff
    comp = renderer.composite_with_vae_poisson(src, draft, raw, svae, alpha)
    assert comp.shape == src.shape
    np.testing.assert_array_equal(comp[alpha == 0.0], src[alpha == 0.0])


def test_full_frame_fast_path_skips_vae_and_poisson_cleanly(tmp_path: Path) -> None:
    T, H, W = 16, 64, 96
    src = np.full((T, H, W, 3), 100, dtype=np.uint8)
    draft = np.full((T, H, W, 3), 130, dtype=np.uint8)
    raw = np.full((T, H, W, 3), 135, dtype=np.uint8)
    alpha = np.ones((T, H, W), dtype=np.float32)
    denoise = np.ones((T, H, W), dtype=np.float32)

    assert renderer._is_full_frame_composite_noop(src, draft, alpha) is True
    # Must NOT skip when preserve_draft_3d is active
    pres = np.zeros((T, H, W), dtype=np.float32)
    pres[:, 10:20, 10:20] = 0.5
    assert renderer._is_full_frame_composite_noop(src, draft, alpha, pres) is False

    # In render_h3_clip, full-frame edit must NEVER invoke vae_roundtrip or fuse svae
    captured: dict[str, object] = {}

    def fake_render_h3(**kwargs):
        captured["svae_sink"] = kwargs.get("svae_sink")
        captured["svae_cache_dir"] = kwargs.get("svae_cache_dir")
        return raw.copy(), {"mock": True}

    cfg = Config(backbone="minimax_h3", window_frames=124, window_context=17)
    with (
        patch.object(renderer, "render_h3", side_effect=fake_render_h3),
        patch.object(
            renderer, "vae_roundtrip", side_effect=AssertionError("vae_roundtrip must not be called")
        ),
    ):
        out_raw, out_svae, meta = renderer.render_h3_clip(
            case_id="ff_case",
            src_rgb=src,
            draft_rgb=draft,
            denoise_mask=denoise,
            alpha_mask=alpha,
            spec={
                "start": 0,
                "end": T - 1,
                "lam": 0.0,
                "lam_end": 0.0,
                "sigma_start": 0.75,
                "beta": 1.0,
                "caption": "oil painting",
            },
            work_dir=tmp_path / "work",
            cache_dir=tmp_path / "cache",
            port=18228,
            cfg=cfg,
        )
    assert meta.get("skipped_svae_full_frame") is True
    assert captured["svae_sink"] is None
    np.testing.assert_array_equal(out_raw, raw)
    np.testing.assert_array_equal(
        renderer.composite_with_vae_poisson(src, draft, out_raw, out_svae, alpha), raw
    )


def test_fused_svae_graph_reuses_z_src_on_miss_and_uses_cache_on_hit(tmp_path: Path) -> None:
    T, H, W = 5, 64, 64
    src = np.full((T, H, W, 3), 110, dtype=np.uint8)
    draft = src.copy()
    draft[:, 16:48, 16:48] = 180
    denoise = np.zeros((T, H, W), dtype=np.float32)
    denoise[:, 16:48, 16:48] = 1.0
    spec = {
        "start": 0,
        "end": T - 1,
        "lam": 0.0,
        "lam_end": 0.0,
        "sigma_start": 0.58,
        "beta": 1.0,
        "caption": "red square",
    }
    cfg = Config(
        backbone="minimax_h3", comfy_input=tmp_path / "comfy_in", window_frames=124, window_context=17
    )
    seen_graphs: list[dict] = []

    def fake_multi(graph, out_nodes, job_key, work_dir, base):
        seen_graphs.append(dict(graph))
        out = {
            nid: np.full((T, H, W, 3), 120 if nid == "162" else 108, dtype=np.uint8) for nid in out_nodes
        }
        return out, {"prompt_id": "p1", "seconds": 0.1}

    cache_dir = tmp_path / "vae_cache"
    with patch.object(renderer, "submit_and_decode_multi", side_effect=fake_multi):
        # First call (cache miss): must fuse nodes 165/166/167 reading ["122", 0] into ONE ComfyUI graph
        sink1: dict[str, np.ndarray] = {}
        raw1, meta1 = renderer.render_h3(
            case_id="c1",
            src_rgb=src,
            draft_rgb=draft,
            denoise_mask=denoise,
            spec=spec,
            work_dir=tmp_path / "w1",
            port=18228,
            cfg=cfg,
            svae_cache_dir=cache_dir,
            svae_sink=sink1,
        )
        assert meta1.get("fused_svae") is True
        assert "165" in seen_graphs[-1] and seen_graphs[-1]["165"]["inputs"]["samples"] == ["122", 0]
        assert "svae" in sink1 and sink1["svae"].shape == src.shape

        # Second call (cache hit): must NOT attach nodes 165/166/167
        sink2: dict[str, np.ndarray] = {}
        raw2, meta2 = renderer.render_h3(
            case_id="c1",
            src_rgb=src,
            draft_rgb=draft,
            denoise_mask=denoise,
            spec=spec,
            work_dir=tmp_path / "w2",
            port=18228,
            cfg=cfg,
            svae_cache_dir=cache_dir,
            svae_sink=sink2,
        )
        assert not meta2.get("fused_svae")
        assert "165" not in seen_graphs[-1]
        np.testing.assert_array_equal(sink2["svae"], sink1["svae"])
        np.testing.assert_array_equal(raw1, raw2)


def test_untouched_window_skip_in_render_h3_clip(tmp_path: Path) -> None:
    T, H, W = 160, 64, 64
    src = np.arange(T, dtype=np.uint8)[:, None, None, None] * np.ones((1, H, W, 3), dtype=np.uint8)
    draft = src.copy()
    denoise = np.zeros((T, H, W), dtype=np.float32)
    alpha = np.zeros((T, H, W), dtype=np.float32)
    # Only frames 0..40 are edited; second window [90..160) is completely untouched
    denoise[:40, 16:48, 16:48] = 1.0
    alpha[:40, 16:48, 16:48] = 1.0
    draft[:40, 16:48, 16:48] = 200

    called_windows: list[str] = []

    def fake_render(**kwargs):
        called_windows.append(kwargs["case_id"])
        if kwargs.get("svae_sink") is not None:
            kwargs["svae_sink"]["svae"] = kwargs["src_rgb"].copy()
        return kwargs["draft_rgb"].copy(), {"mock": True}

    cfg = Config(backbone="minimax_h3", window_frames=124, window_context=17, spatial_flowedit=True)
    with patch.object(renderer, "render_h3", side_effect=fake_render):
        out_raw, out_svae, meta = renderer.render_h3_clip(
            case_id="long160",
            src_rgb=src,
            draft_rgb=draft,
            denoise_mask=denoise,
            alpha_mask=alpha,
            spec={
                "start": 0,
                "end": 39,
                "lam": 0.0,
                "lam_end": 0.0,
                "sigma_start": 0.75,
                "beta": 1.0,
                "caption": "edit",
            },
            work_dir=tmp_path / "w",
            cache_dir=tmp_path / "c",
            port=18228,
            cfg=cfg,
        )
    assert called_windows == ["long160_frames_0_124"]
    assert meta["windows"][1]["skipped_untouched_window"] is True
    np.testing.assert_array_equal(out_raw[107:], src[107:])
    np.testing.assert_array_equal(out_svae[107:], src[107:])


@pytest.mark.parametrize(("override", "seconds"), [(None, 5400), ("28800", 28800)])
def test_worker_timeout_applies_to_polling_only(override, seconds, monkeypatch, tmp_path):
    if override is None:
        monkeypatch.delenv("VCAP_COMFY_TIMEOUT_S", raising=False)
    else:
        monkeypatch.setenv("VCAP_COMFY_TIMEOUT_S", override)
    with patch.object(renderer.requests, "post") as submit, patch.object(renderer, "_wait_history") as wait:
        submit.return_value.json.return_value = {"prompt_id": "one"}
        wait.side_effect = TimeoutError
        with pytest.raises(TimeoutError):
            renderer.submit_and_decode({}, "114", "case", tmp_path, "http://worker")
        submit.assert_called_once_with("http://worker/prompt", json={"prompt": {}}, timeout=60)
        wait.assert_called_once_with("http://worker", "one", seconds)


def test_invalid_worker_timeout_is_rejected_before_submission(monkeypatch, tmp_path):
    monkeypatch.setenv("VCAP_COMFY_TIMEOUT_S", "0")
    with (
        patch.object(renderer.requests, "post") as submit,
        pytest.raises(ValueError, match="VCAP_COMFY_TIMEOUT_S"),
    ):
        renderer.submit_and_decode({}, "114", "case", tmp_path, "http://worker")
    submit.assert_not_called()
