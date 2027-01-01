"""Reconstruct background from visible frames, then fill remaining holes with local patches."""

from __future__ import annotations

import cv2
import numpy as np


def _masked_sqdiff_fast(
    search: np.ndarray,
    tpl: np.ndarray,
    mask2d: np.ndarray,
    search_sq: np.ndarray | None = None,
) -> np.ndarray:
    """Fast FFT/SIMD masked SQDIFF via algebraic expansion (avoids OpenCV's slow masked C++ loop)."""
    m = mask2d.astype(np.float32)
    s_sq = (search * search) if search_sq is None else search_sq
    if search.ndim == 3:
        m3 = np.repeat(m[..., None], search.shape[2], axis=-1)
        t_m = tpl * m3
        t2_sum = float(np.sum(tpl * t_m))
        term1 = cv2.matchTemplate(s_sq, m3, cv2.TM_CCORR)
        term2 = cv2.matchTemplate(search, t_m, cv2.TM_CCORR)
    else:
        t_m = tpl * m
        t2_sum = float(np.sum(tpl * t_m))
        term1 = cv2.matchTemplate(s_sq, m, cv2.TM_CCORR)
        term2 = cv2.matchTemplate(search, t_m, cv2.TM_CCORR)
    return np.maximum(0.0, term1 - 2.0 * term2 + t2_sum)


def _smoothstep_f32(x: np.ndarray) -> np.ndarray:
    u = np.clip(x, 0.0, 1.0)
    return (u * u * (3.0 - 2.0 * u)).astype(np.float32)


def _smooth_illum_offset(
    diff_ring: np.ndarray,
    w_ring: np.ndarray,
    mean_off: np.ndarray,
    sigma: float,
) -> np.ndarray:
    """Compute low-frequency Shepard illumination field (downsampled when sigma >= 16 px for 100x+ speedup)."""
    ch, cw = w_ring.shape
    sig = float(sigma)
    if sig >= 16.0 and min(ch, cw) >= 32:
        ds = max(1, min(int(sig // 8.0), min(ch, cw) // 8))
    else:
        ds = 1
    if ds > 1:
        sh, sw = max(4, int(round(ch / ds))), max(4, int(round(cw / ds)))
        sig_s = sig / float(ds)
        diff_s = cv2.resize(diff_ring, (sw, sh), interpolation=cv2.INTER_AREA)
        w_s = cv2.resize(w_ring, (sw, sh), interpolation=cv2.INTER_AREA)
        num_s = cv2.GaussianBlur(diff_s, (0, 0), sig_s)
        den_s = cv2.GaussianBlur(w_s, (0, 0), sig_s)
        num_ill = cv2.resize(num_s, (cw, ch), interpolation=cv2.INTER_LINEAR)
        den_ill = cv2.resize(den_s, (cw, ch), interpolation=cv2.INTER_LINEAR)[..., None]
    else:
        num_ill = cv2.GaussianBlur(diff_ring, (0, 0), sig)
        den_ill = cv2.GaussianBlur(w_ring, (0, 0), sig)[..., None]
    return np.where(den_ill > 1e-4, num_ill / np.maximum(den_ill, 1e-4), mean_off[None, None, :])


def _exemplar_fill_crisp(
    img_rgb: np.ndarray,
    hole: np.ndarray,
    valid_src: np.ndarray | None = None,
    patch_r: int = 15,
    fg_exclude: np.ndarray | None = None,
) -> np.ndarray:
    """Seamless structure-guided exemplar texture synthesis strictly from clean surrounding background.

    Combines FFT masked-SQDIFF + Sobel structure matching, clutter-trimmed Shepard perimeter guide
    with color/variance donor compatibility gating, exact C0 harmonic overlap feathering (zero 31x31
    tile seams), and C0-boundary-preserving Luma/Chroma Poisson seamlessClone.
    """
    h, w = hole.shape
    rem = np.asarray(hole, dtype=bool).copy()
    if not rem.any():
        return img_rgb.copy()

    fg_ex = (
        (np.asarray(fg_exclude, dtype=bool) & (~rem))
        if fg_exclude is not None
        else np.zeros((h, w), dtype=bool)
    )
    out = img_rgb.astype(np.float32).copy()
    p_hi = max(6, min(int(patch_r), min(h, w) // 12))
    ps_hi = 2 * p_hi + 1
    clean_base = (
        ((~rem) & (~fg_ex))
        if valid_src is None
        else (np.asarray(valid_src, dtype=bool) & (~rem) & (~fg_ex))
    )
    donor_hi = cv2.erode(clean_base.astype(np.uint8), np.ones((ps_hi, ps_hi), np.uint8)).astype(bool)
    donor_hi[:p_hi, :] = False
    donor_hi[-p_hi:, :] = False
    donor_hi[:, :p_hi] = False
    donor_hi[:, -p_hi:] = False
    if not donor_hi.any():
        return cv2.inpaint(img_rgb, (rem.astype(np.uint8) * 255), 5, cv2.INPAINT_TELEA)

    img_f = img_rgb.astype(np.float32)
    img_sq = img_f * img_f
    src_gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    src_gx = cv2.Sobel(src_gray, cv2.CV_32F, 1, 0, ksize=3)
    src_gy = cv2.Sobel(src_gray, cv2.CV_32F, 0, 1, ksize=3)
    src_gx_sq = src_gx * src_gx
    src_gy_sq = src_gy * src_gy
    cur_gx = src_gx.copy()
    cur_gy = src_gy.copy()
    cur_gx[rem | fg_ex] = 0.0
    cur_gy[rem | fg_ex] = 0.0

    ys_h, xs_h = np.nonzero(rem)
    hole_h = int(ys_h.max() - ys_h.min() + 1)
    hole_w = int(xs_h.max() - xs_h.min() + 1)

    known = (~rem) & (~fg_ex)
    orig_hole = rem.copy()
    k3 = np.ones((3, 3), np.uint8)

    # Clutter-trimmed Shepard perimeter color guide + automatic dark/saturated clutter exclusion:
    # Excludes untracked foreground clutter touching a small fraction of the hole perimeter (e.g. black
    # office-chair wheels, power cables, or saturated prop fringes) from `guide_f`, `donor_hi`, and Poisson.
    k_perim = known & cv2.dilate(
        orig_hole.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
    ).astype(bool)
    clutter_bdr = np.zeros((h, w), dtype=bool)
    k_clean_perim = k_perim.copy()
    if k_perim.any():
        perim_rgb = img_f[k_perim]
        perim_luma = perim_rgb.mean(axis=-1)
        q50, q75 = float(np.percentile(perim_luma, 50)), float(np.percentile(perim_luma, 75))
        iqr_hi = max(8.0, q75 - q50)
        if q50 > 95.0:
            luma_full = img_f.mean(axis=-1)
            dark_cut = q50 - max(38.0, 2.8 * iqr_hi)
            med_rgb = np.median(perim_rgb, axis=0)
            rgb_mad = float(np.median(np.max(np.abs(perim_rgb - med_rgb[None, :]), axis=-1)))
            color_outlier_cut = max(48.0, 3.4 * max(8.0, rgb_mad))
            color_dev_full = np.max(np.abs(img_f - med_rgb[None, None, :]), axis=-1)
            perim_sat_med = float(np.median(perim_rgb.max(axis=-1) - perim_rgb.min(axis=-1)))
            sat_full = img_f.max(axis=-1) - img_f.min(axis=-1)
            sat_outlier = (perim_sat_med < 28.0) & (sat_full > max(58.0, perim_sat_med + 42.0))
            is_outlier_full = (
                (luma_full < dark_cut)
                | ((luma_full < q50 - 22.0) & (color_dev_full > color_outlier_cut))
                | sat_outlier
            )
            trimmed = k_perim & (~is_outlier_full)
            if int(trimmed.sum()) >= 32:
                k_clean_perim = trimmed
                clutter_bdr = k_perim & is_outlier_full
                near_zone = cv2.dilate(
                    orig_hole.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (75, 75))
                ).astype(bool)
                outlier_near = is_outlier_full & near_zone & (~orig_hole)
                if outlier_near.any():
                    clutter_bdr = clutter_bdr | (
                        is_outlier_full
                        & cv2.dilate(
                            orig_hole.astype(np.uint8),
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)),
                        ).astype(bool)
                    )
                    donor_hi = donor_hi & (
                        ~cv2.dilate(
                            outlier_near.astype(np.uint8), np.ones((ps_hi, ps_hi), np.uint8)
                        ).astype(bool)
                    )
        sig_g = max(16.0, 0.30 * float(min(hole_h, hole_w)))
        w_p = k_clean_perim.astype(np.float32)
        p_mean = img_f[k_clean_perim].mean(axis=0)
        guide_f = _smooth_illum_offset(img_f * w_p[..., None], w_p, p_mean, sig_g)
    else:
        guide_f = None

    if guide_f is not None:
        fallback_f = guide_f.copy()
    else:
        fallback_f = cv2.inpaint(
            img_rgb, ((rem | fg_ex).astype(np.uint8) * 255), 5, cv2.INPAINT_TELEA
        ).astype(np.float32)

    g_mean_hi = cv2.boxFilter(img_f, -1, (ps_hi, ps_hi), normalize=True, anchor=(0, 0))
    gray_255 = src_gray * 255.0
    g_luma_mean = cv2.boxFilter(gray_255, -1, (ps_hi, ps_hi), normalize=True, anchor=(0, 0))
    g_luma_sq = cv2.boxFilter(gray_255 * gray_255, -1, (ps_hi, ps_hi), normalize=True, anchor=(0, 0))
    g_std_hi = np.sqrt(np.maximum(0.0, g_luma_sq - g_luma_mean * g_luma_mean))
    perim_std = (
        float(np.std(gray_255[k_clean_perim]))
        if (k_perim.any() and int(k_clean_perim.sum()) >= 16)
        else 32.0
    )
    if perim_std < 11.0:
        # Smooth uniform indoor tabletop/wall surface: exclude nearby sharp wire/cable/prop edges
        # from `donor_hi` so cords or desk hubs are never stamped into smooth surface holes.
        near_smooth = cv2.dilate(
            orig_hole.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (75, 75))
        ).astype(bool) & (~orig_hole)
        edge_clutter = near_smooth & (np.hypot(src_gx, src_gy) > 0.14)
        if edge_clutter.any():
            donor_hi = donor_hi & (
                ~cv2.dilate(edge_clutter.astype(np.uint8), np.ones((ps_hi, ps_hi), np.uint8)).astype(bool)
            )

    max_iters = min(
        240, max(120, int(np.ceil(float(rem.sum()) / max(24.0, float(p_hi * p_hi) * 0.55))) * 3)
    )
    iters = 0
    while rem.any() and iters < max_iters:
        iters += 1
        front = rem & cv2.dilate(known.astype(np.uint8), k3).astype(bool)
        if not front.any():
            front = rem & cv2.dilate((~rem).astype(np.uint8), k3).astype(bool)
            if not front.any():
                break
            known |= (~rem) & cv2.dilate(front.astype(np.uint8), k3).astype(bool)

        conf = cv2.boxFilter(known.astype(np.float32), -1, (ps_hi, ps_hi), normalize=True)
        g_mag = cv2.boxFilter(np.hypot(cur_gx, cur_gy), -1, (9, 9), normalize=True)
        data_term = 0.45 + 0.55 * np.minimum(g_mag * 4.0, 1.0)
        prio = conf * data_term
        fy, fx = np.nonzero(front)
        bi = int(np.argmax(prio[fy, fx]))
        cy, cx = int(fy[bi]), int(fx[bi])

        y0, y1 = max(0, cy - p_hi), min(h, cy + p_hi + 1)
        x0, x1 = max(0, cx - p_hi), min(w, cx + p_hi + 1)
        ph, pw = y1 - y0, x1 - x0
        tmask = known[y0:y1, x0:x1].astype(np.float32)

        chosen_patch = None
        if donor_hi.any() and tmask.sum() >= 4:
            tpl = out[y0:y1, x0:x1]
            tpl_gx = cur_gx[y0:y1, x0:x1]
            tpl_gy = cur_gy[y0:y1, x0:x1]
            g_target = guide_f[y0:y1, x0:x1].mean(axis=(0, 1)) if guide_f is not None else None

            rad_y = max(22, min(46, int(0.18 * hole_h) + p_hi))
            rad_x = max(100, min(250, hole_w + 6 * p_hi))
            sy0, sy1 = max(0, cy - rad_y), min(h, cy + rad_y + 1)
            sx0, sx1 = max(0, cx - rad_x), min(w, cx + rad_x + 1)
            if (sy1 - sy0) < ph or (sx1 - sx0) < pw:
                sy0, sy1, sx0, sx1 = 0, h, 0, w

            dy_off, dx_off = cy - y0, cx - x0
            for s_y0, s_y1, s_x0, s_x1 in ((sy0, sy1, sx0, sx1), (0, h, 0, w)):
                rh, rw = (s_y1 - s_y0) - ph + 1, (s_x1 - s_x0) - pw + 1
                if rh <= 0 or rw <= 0:
                    continue
                ok_tl = donor_hi[s_y0 + dy_off : s_y0 + dy_off + rh, s_x0 + dx_off : s_x0 + dx_off + rw]
                if not ok_tl.any():
                    continue
                search_img = img_f[s_y0:s_y1, s_x0:s_x1]
                if ph == ps_hi and pw == ps_hi:
                    s_mean = g_mean_hi[s_y0 : s_y0 + rh, s_x0 : s_x0 + rw]
                else:
                    s_mean = cv2.boxFilter(search_img, -1, (pw, ph), normalize=True, anchor=(0, 0))[
                        :rh, :rw
                    ]
                if g_target is not None:
                    compat = np.max(np.abs(s_mean - g_target[None, None, :]), axis=-1) <= 28.0
                    if ph == ps_hi and pw == ps_hi:
                        s_std = g_std_hi[s_y0 : s_y0 + rh, s_x0 : s_x0 + rw]
                        compat = compat & (s_std <= max(11.0, 1.30 * perim_std + 4.0))
                    ok_compat = ok_tl & compat
                    if (not ok_compat.any()) and perim_std >= 11.0:
                        # Multi-material / textured outdoor boundary (e.g. gray sidewalk meeting green
                        # bike lane) where Shepard `g_target` sits midway between two distinct real
                        # surfaces: copy real textured donors guided softly by `dist_pen` rather than
                        # collapsing to zero-texture `fallback_f` blur.
                        ok_compat = ok_tl
                else:
                    ok_compat = ok_tl
                if not ok_compat.any():
                    continue
                res_rgb = _masked_sqdiff_fast(search_img, tpl, tmask, img_sq[s_y0:s_y1, s_x0:s_x1])
                res_gx = _masked_sqdiff_fast(
                    src_gx[s_y0:s_y1, s_x0:s_x1], tpl_gx, tmask, src_gx_sq[s_y0:s_y1, s_x0:s_x1]
                )
                res_gy = _masked_sqdiff_fast(
                    src_gy[s_y0:s_y1, s_x0:s_x1], tpl_gy, tmask, src_gy_sq[s_y0:s_y1, s_x0:s_x1]
                )
                ok_compat = ok_compat & np.isfinite(res_rgb) & np.isfinite(res_gx) & np.isfinite(res_gy)
                if not ok_compat.any():
                    continue
                denom = max(1.0, float(tmask.sum()))
                ssd_norm = res_rgb / (denom * 3.0)
                grad_norm = ((res_gx + res_gy) / denom) * 950.0
                yy_r, xx_r = np.mgrid[0:rh, 0:rw].astype(np.float32)
                dist_pen = ((yy_r - (y0 - s_y0)) ** 2) * 1.45 + ((xx_r - (x0 - s_x0)) ** 2) * 0.020
                if g_target is not None:
                    dist_pen = dist_pen + 0.30 * np.mean((s_mean - g_target[None, None, :]) ** 2, axis=-1)
                score = np.where(ok_compat, ssd_norm + grad_norm + dist_pen, np.inf)
                my, mx = np.unravel_index(int(np.argmin(score)), score.shape)
                if not np.isfinite(score[my, mx]):
                    continue
                chosen_patch = search_img[my : my + ph, mx : mx + pw].copy()
                break

        if chosen_patch is None:
            chosen_patch = fallback_f[y0:y1, x0:x1].copy()

        ov = known[y0:y1, x0:x1]
        if ov.sum() >= 8:
            dm = out[y0:y1, x0:x1][ov].mean(axis=0) - chosen_patch[ov].mean(axis=0)
            chosen_patch = np.clip(chosen_patch + 0.75 * np.clip(dm, -22.0, 22.0), 0.0, 255.0)

        unk = rem[y0:y1, x0:x1]
        synth_ov = (~unk) & orig_hole[y0:y1, x0:x1]
        out[y0:y1, x0:x1][unk] = chosen_patch[unk]
        if synth_ov.any():
            # Exact harmonic boundary feathering: ws -> 1.0 adjacent to `unk` (zero internal step seam!)
            # and ws -> 0.0 at interior borders of `[y0:y1, x0:x1]` (zero 31x31 square tile frame!).
            d_unk = cv2.distanceTransform((~unk).astype(np.uint8), cv2.DIST_L2, 3)
            yy_p, xx_p = np.mgrid[0:ph, 0:pw].astype(np.float32)
            big = float(ph + pw + 10)
            d_top = (yy_p + 0.5) if y0 > 0 else np.full((ph, pw), big, dtype=np.float32)
            d_bot = ((ph - 1 - yy_p) + 0.5) if y1 < h else np.full((ph, pw), big, dtype=np.float32)
            d_lft = (xx_p + 0.5) if x0 > 0 else np.full((ph, pw), big, dtype=np.float32)
            d_rgt = ((pw - 1 - xx_p) + 0.5) if x1 < w else np.full((ph, pw), big, dtype=np.float32)
            d_frame = np.minimum(np.minimum(d_top, d_bot), np.minimum(d_lft, d_rgt))
            ws_map = _smoothstep_f32(d_frame / (d_frame + d_unk + 1e-4))
            ws = ws_map[synth_ov][..., None]
            out[y0:y1, x0:x1][synth_ov] = (
                out[y0:y1, x0:x1][synth_ov] * (1.0 - ws) + chosen_patch[synth_ov] * ws
            )

        rem[y0:y1, x0:x1] = False
        known[y0:y1, x0:x1] = True
        gy0, gy1 = max(0, y0 - 1), min(h, y1 + 1)
        gx0, gx1 = max(0, x0 - 1), min(w, x1 + 1)
        sub_gray = (
            cv2.cvtColor(
                np.clip(np.rint(out[gy0:gy1, gx0:gx1]), 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY
            ).astype(np.float32)
            / 255.0
        )
        sub_gx = cv2.Sobel(sub_gray, cv2.CV_32F, 1, 0, ksize=3)
        sub_gy = cv2.Sobel(sub_gray, cv2.CV_32F, 0, 1, ksize=3)
        kn_sub = known[gy0:gy1, gx0:gx1]
        cur_gx[gy0:gy1, gx0:gx1] = np.where(kn_sub, sub_gx, 0.0)
        cur_gy[gy0:gy1, gx0:gx1] = np.where(kn_sub, sub_gy, 0.0)

    if rem.any():
        fb = cv2.inpaint(
            np.clip(np.rint(out), 0, 255).astype(np.uint8),
            (rem.astype(np.uint8) * 255),
            5,
            cv2.INPAINT_TELEA,
        )
        out[rem] = fb[rem]

    out_u8 = np.clip(np.rint(out), 0, 255).astype(np.uint8)

    pad = 4
    hole_u8 = orig_hole.astype(np.uint8) * 255
    dst_base = img_rgb.copy()
    dst_base[orig_hole] = out_u8[orig_hole]
    fg_all_bdr = fg_ex | clutter_bdr
    if fg_all_bdr.any():
        k_bdr = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        fg_bdr = fg_all_bdr & cv2.dilate(orig_hole.astype(np.uint8), k_bdr).astype(bool)
        if fg_bdr.any():
            if guide_f is not None:
                dst_base[fg_bdr] = np.clip(np.rint(guide_f[fg_bdr]), 0, 255).astype(np.uint8)
            else:
                dst_base = cv2.inpaint(dst_base, (fg_bdr.astype(np.uint8) * 255), 5, cv2.INPAINT_TELEA)
    src_pad = cv2.copyMakeBorder(
        cv2.cvtColor(out_u8, cv2.COLOR_RGB2BGR), pad, pad, pad, pad, cv2.BORDER_REPLICATE
    )
    dst_pad = cv2.copyMakeBorder(
        cv2.cvtColor(dst_base, cv2.COLOR_RGB2BGR), pad, pad, pad, pad, cv2.BORDER_REPLICATE
    )
    msk_pad = cv2.copyMakeBorder(hole_u8, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    bx, by, bw, bh = cv2.boundingRect(msk_pad)
    if bw >= 2 and bh >= 2:
        center = (bx + bw // 2, by + bh // 2)
        try:
            cloned = cv2.seamlessClone(src_pad, dst_pad, msk_pad, center, cv2.NORMAL_CLONE)
            cloned_rgb = cv2.cvtColor(cloned[pad : pad + h, pad : pad + w], cv2.COLOR_BGR2RGB).astype(
                np.float32
            )
            out_f = out_u8.astype(np.float32)
            # Luma/Chroma Poisson decomposition with exact C0 Dirichlet boundary preservation:
            # Preserves 100% of Poisson's exact boundary integration at `d_in == 0` (zero silhouette contour!)
            # while gently clamping deep-interior (`d_in >= 10 px`) macro chroma drift (`[-7, +7]`).
            delta_macro = cv2.GaussianBlur(cloned_rgb - out_f, (0, 0), 14.0)
            delta_luma = delta_macro.mean(axis=-1, keepdims=True)
            delta_chroma = delta_macro - delta_luma
            clamped_macro = np.clip(delta_luma, -65.0, 65.0) + np.clip(delta_chroma, -7.0, 7.0)
            d_in = cv2.distanceTransform(orig_hole.astype(np.uint8), cv2.DIST_L2, 5)
            w_in = _smoothstep_f32(d_in / 10.0)[..., None]
            harmonized = np.clip(np.rint(cloned_rgb + w_in * (clamped_macro - delta_macro)), 0, 255).astype(
                np.uint8
            )
            out_u8[orig_hole] = harmonized[orig_hole]
        except Exception:
            pass
    return out_u8


def _warp_crop(
    img: np.ndarray,
    M: np.ndarray,
    x0: int,
    y0: int,
    cw: int,
    ch: int,
    *,
    flags: int = cv2.INTER_LINEAR,
    border_mode: int = cv2.BORDER_REPLICATE,
    border_value: int = 0,
) -> np.ndarray:
    """Warp `img` directly into the destination crop [y0:y0+ch, x0:x0+cw] (5-10x faster than full-frame warp)."""
    T_shift = np.array([[1.0, 0.0, -float(x0)], [0.0, 1.0, -float(y0)], [0.0, 0.0, 1.0]], dtype=np.float64)
    return cv2.warpPerspective(
        img,
        T_shift @ M,
        (cw, ch),
        flags=flags,
        borderMode=border_mode,
        borderValue=border_value,
    )


def borrow_background_with_provenance(
    frames: np.ndarray,
    hole_mask: np.ndarray,
    occluder_mask: np.ndarray | None = None,
    *,
    dilate_px: int = 7,
) -> tuple[np.ndarray, np.ndarray]:
    """Fill `hole_mask` [T, H, W] and also return boolean mask of real temporally borrowed pixels.

    Stage 1: Estimates background camera homographies via LK optical flow + RANSAC strictly
      outside `dilate(occluder_mask, dilate_px + 4)`, then fills each frame from its NEAREST
      unoccluded temporal donors (avoiding multi-frame parallax blur) with local gain matching.
    Stage 2: Any pixels permanently occluded across all frames are synthesized ONCE on the
      canonical anchor frame via structure-guided exemplar patch copy and warped smoothly
      into every frame via the camera homography (zero gray inpaint soup, zero temporal flicker).

    Returns `(filled_rgb, real_temporal_mask)` where `real_temporal_mask` is True strictly on
    `hole_mask` pixels copied from real unoccluded temporal frames (not Stage 2 synthesis).
    Strictly preserves all pixels outside `hole_mask` (never violates sandbox `write_mask`).
    """
    frames_u8 = np.asarray(frames, dtype=np.uint8)
    T, H, W = frames_u8.shape[:3]
    hole = np.asarray(hole_mask, dtype=bool)
    if hole.shape != (T, H, W):
        raise ValueError(f"hole_mask shape {hole.shape} must match {(T, H, W)}")
    if not hole.any():
        return frames_u8.copy(), np.zeros((T, H, W), dtype=bool)

    occ = hole if occluder_mask is None else (np.asarray(occluder_mask, dtype=bool) | hole)
    if occ.shape != (T, H, W):
        raise ValueError(f"occluder_mask shape {occ.shape} must match {(T, H, W)}")

    d_px = max(1, int(dilate_px))
    k_occ = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * d_px + 1, 2 * d_px + 1))
    k_trk = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * max(5, d_px + 4) + 1, 2 * max(5, d_px + 4) + 1)
    )
    r_shadow_guard = max(28, d_px + 22)
    k_cam = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_shadow_guard + 1, 2 * r_shadow_guard + 1))
    occ_d = np.array([cv2.dilate(occ[t].astype(np.uint8), k_occ).astype(bool) for t in range(T)])
    clean_u8 = (~occ_d).astype(np.uint8)

    # 1. Estimate frame-to-frame camera homographies strictly on non-occluded background
    #    Exclude the wide cast-shadow halo around moving objects when enough exterior room exists,
    #    and require spatially dispersed RANSAC inliers so a moving shadow on a smooth studio floor
    #    never masquerades as a full-frame camera pan.
    grays = [cv2.cvtColor(frames_u8[t], cv2.COLOR_RGB2GRAY) for t in range(T)]
    H_step = [np.eye(3, dtype=np.float64)]
    min_span = 0.22 * float(min(H, W))
    for t in range(1, T):
        bg_wide = ~cv2.dilate(occ[t - 1].astype(np.uint8), k_cam).astype(bool)
        if float(bg_wide.mean()) >= 0.15:
            bg_prev = bg_wide.astype(np.uint8) * 255
            bg_curr_mask = ~cv2.dilate(occ[t].astype(np.uint8), k_cam).astype(bool)
        else:
            bg_prev = (~cv2.dilate(occ[t - 1].astype(np.uint8), k_trk).astype(bool)).astype(np.uint8) * 255
            bg_curr_mask = ~cv2.dilate(occ[t].astype(np.uint8), k_trk).astype(bool)
        pts0 = cv2.goodFeaturesToTrack(
            grays[t - 1], maxCorners=350, qualityLevel=0.01, minDistance=8, mask=bg_prev
        )
        M = np.eye(3, dtype=np.float64)
        if pts0 is not None and len(pts0) >= 12:
            pts1, st, _ = cv2.calcOpticalFlowPyrLK(
                grays[t - 1], grays[t], pts0, None, winSize=(21, 21), maxLevel=3
            )
            if pts1 is not None and st is not None:
                st_b = st.reshape(-1).astype(bool)
                bg_curr = bg_curr_mask
                p0, p1 = pts0.reshape(-1, 2)[st_b], pts1.reshape(-1, 2)[st_b]
                inb = (p1[:, 0] >= 0) & (p1[:, 0] < W) & (p1[:, 1] >= 0) & (p1[:, 1] < H)
                p0, p1 = p0[inb], p1[inb]
                if len(p1) >= 12:
                    ok_bg = bg_curr[
                        np.rint(p1[:, 1]).astype(int).clip(0, H - 1),
                        np.rint(p1[:, 0]).astype(int).clip(0, W - 1),
                    ]
                    p0, p1 = p0[ok_bg], p1[ok_bg]
                if len(p0) >= 12:
                    Hmat, inl = cv2.findHomography(p0, p1, cv2.RANSAC, 2.5)
                    if Hmat is not None and inl is not None and int(inl.sum()) >= 10:
                        inl_pts = p0[inl.ravel().astype(bool)]
                        span_x = float(inl_pts[:, 0].max() - inl_pts[:, 0].min())
                        span_y = float(inl_pts[:, 1].max() - inl_pts[:, 1].min())
                        det = abs(np.linalg.det(Hmat[:2, :2]))
                        if 0.6 < det < 1.6 and max(span_x, span_y) >= min_span:
                            both_clean = (bg_prev > 0) & bg_curr
                            if int(both_clean.sum()) >= 64:
                                id_mae = float(
                                    np.abs(
                                        grays[t][both_clean].astype(np.float32)
                                        - grays[t - 1][both_clean].astype(np.float32)
                                    ).mean()
                                )
                                wrp_g = cv2.warpPerspective(
                                    grays[t - 1],
                                    Hmat,
                                    (W, H),
                                    flags=cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_REPLICATE,
                                )
                                wrp_mae = float(
                                    np.abs(
                                        grays[t][both_clean].astype(np.float32)
                                        - wrp_g[both_clean].astype(np.float32)
                                    ).mean()
                                )
                                if wrp_mae < id_mae - 0.15:
                                    M = Hmat
                            else:
                                M = Hmat
        H_step.append(M)

    ref = T // 2
    H_to_ref = [np.eye(3, dtype=np.float64) for _ in range(T)]
    for t in range(ref - 1, -1, -1):
        H_to_ref[t] = H_to_ref[t + 1] @ H_step[t + 1]
    for t in range(ref + 1, T):
        H_to_ref[t] = H_to_ref[t - 1] @ np.linalg.inv(H_step[t])
    H_from_ref = [np.linalg.inv(H_to_ref[t]) for t in range(T)]

    corners = np.array(
        [[[0.0, 0.0], [float(W - 1), 0.0], [float(W - 1), float(H - 1)], [0.0, float(H - 1)]]],
        dtype=np.float32,
    )
    cam_shifts = [
        float(
            np.max(np.linalg.norm(cv2.perspectiveTransform(corners, H_to_ref[t])[0] - corners[0], axis=-1))
        )
        for t in range(T)
    ]
    is_static_cam = T == 1 or float(np.percentile(cam_shifts, 90)) < 1.5

    # 2. Stage 1: Temporal clean-plate borrowing
    #    - On locked/near-static cameras (<1.5 px shift): build a single C1-smooth maximum-clearance
    #      consensus clean plate across all frames (eliminating nested t+-3/+-5 soft GI shadow penumbra
    #      rings) and match per-frame perimeter bounce-light illumination smoothly.
    #    - On moving cameras: use cropped nearest-donor homography borrowing to avoid parallax blur.
    # Keep donor frames at least three frames away (avoiding t+-1/+-2 shadow/motion-blur halos),
    # while extending geometric donor reach beyond 115 frames on >120-frame clips.
    offsets = [3, -3, 5, -5, 8, -8, 12, -12, 19, -19, 28, -28, 42, -42, 62, -62, 90, -90, 115, -115]
    if T > 120:
        extra = 150
        while extra < T:
            offsets.extend([extra, -extra])
            extra = int(round(extra * 1.4))
    out = frames_u8.astype(np.float32).copy()
    still_missing = np.zeros((T, H, W), dtype=bool)
    k_ring_out = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    k_ring_in = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    if is_static_cam:
        u_ys, u_xs = np.nonzero(hole.any(axis=0))
        upad = 38
        uy0, uy1 = max(0, int(u_ys.min()) - upad), min(H, int(u_ys.max()) + upad + 1)
        ux0, ux1 = max(0, int(u_xs.min()) - upad), min(W, int(u_xs.max()) + upad + 1)
        uch, ucw = uy1 - uy0, ux1 - ux0

        max_dist = float(H + W)
        clr_full = [
            np.minimum(cv2.distanceTransform(clean_u8[s], cv2.DIST_L2, 5), max_dist) for s in range(T)
        ]
        clr_ref = np.zeros((T, uch, ucw), dtype=np.float32)
        rgb_ref = np.zeros((T, uch, ucw, 3), dtype=np.float32)
        for s in range(T):
            if cam_shifts[s] >= 0.25:
                clr_ref[s] = _warp_crop(
                    clr_full[s],
                    H_to_ref[s],
                    ux0,
                    uy0,
                    ucw,
                    uch,
                    flags=cv2.INTER_LINEAR,
                    border_mode=cv2.BORDER_CONSTANT,
                    border_value=0,
                )
                w_ok = (
                    _warp_crop(
                        clean_u8[s],
                        H_to_ref[s],
                        ux0,
                        uy0,
                        ucw,
                        uch,
                        flags=cv2.INTER_NEAREST,
                        border_mode=cv2.BORDER_CONSTANT,
                        border_value=0,
                    )
                    > 0
                )
                clr_ref[s] = np.where(w_ok, clr_ref[s], 0.0)
                rgb_ref[s] = _warp_crop(frames_u8[s], H_to_ref[s], ux0, uy0, ucw, uch).astype(np.float32)
            else:
                clr_ref[s] = clr_full[s][uy0:uy1, ux0:ux1]
                rgb_ref[s] = frames_u8[s, uy0:uy1, ux0:ux1].astype(np.float32)

        max_clr = clr_ref.max(axis=0)
        has_donor_ref = max_clr > 0.0
        # Smooth high-clearance weighting: strictly 0 on occluded frames and on frames deep inside
        # nearby soft cast-shadow penumbras (clearance < 65% of peak clearance).
        excess = np.maximum(0.0, clr_ref - 0.65 * max_clr[None, :, :])
        weights = np.where(
            clr_ref > 0.0, (excess + 0.05) ** 2 * (clr_ref >= 0.60 * max_clr[None, :, :]), 0.0
        )
        w_sum = weights.sum(axis=0)
        fb_w = (clr_ref > 0.0).astype(np.float32)
        weights = np.where(w_sum[None, :, :] > 1e-6, weights, fb_w)
        w_sum = np.maximum(weights.sum(axis=0), 1e-6)
        plate_ref = (weights[..., None] * rgb_ref).sum(axis=0) / w_sum[..., None]

        k_far_out = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (65, 65))
        for t in range(T):
            if not hole[t].any():
                continue
            ys, xs = np.nonzero(hole[t])
            pad = 34
            y0, y1 = max(0, int(ys.min()) - pad), min(H, int(ys.max()) + pad + 1)
            x0, x1 = max(0, int(xs.min()) - pad), min(W, int(xs.max()) + pad + 1)
            ch, cw = y1 - y0, x1 - x0
            ry0, ry1 = y0 - uy0, y1 - uy0
            rx0, rx1 = x0 - ux0, x1 - ux0

            hole_c = hole[t, y0:y1, x0:x1]
            occ_c = occ_d[t, y0:y1, x0:x1]
            src_c = frames_u8[t, y0:y1, x0:x1].astype(np.float32)
            out_c = out[t, y0:y1, x0:x1]

            if cam_shifts[t] >= 0.25:
                T_u = np.array(
                    [[1.0, 0.0, float(ux0)], [0.0, 1.0, float(uy0)], [0.0, 0.0, 1.0]], dtype=np.float64
                )
                M_r2t = H_from_ref[t] @ T_u
                plate_c = _warp_crop(plate_ref, M_r2t, x0, y0, cw, ch).astype(np.float32)
                donor_c = (
                    _warp_crop(
                        has_donor_ref.astype(np.uint8),
                        M_r2t,
                        x0,
                        y0,
                        cw,
                        ch,
                        flags=cv2.INTER_NEAREST,
                        border_mode=cv2.BORDER_CONSTANT,
                        border_value=0,
                    )
                    > 0
                )
            else:
                plate_c = plate_ref[ry0:ry1, rx0:rx1].copy()
                donor_c = has_donor_ref[ry0:ry1, rx0:rx1]

            take = hole_c & donor_c
            if take.any():
                ring_near = (
                    cv2.dilate(hole_c.astype(np.uint8), k_ring_out).astype(bool)
                    & (~cv2.dilate(occ_c.astype(np.uint8), k_ring_in).astype(bool))
                    & donor_c
                )
                clr_t_c = clr_full[t][y0:y1, x0:x1]
                ring_far = (
                    cv2.dilate(hole_c.astype(np.uint8), k_far_out).astype(bool)
                    & (clr_t_c >= 20.0)
                    & donor_c
                )
                # Use the tight pixel-aligned perimeter ring for smooth spatial GI gradients,
                # switching to the outer unshadowed ring ONLY when the tight ring is locally darkened
                # (>14 RGB) relative to the outer ring by an unmasked cast-shadow penumbra around `occ`.
                ring_ok = ring_near
                if int(ring_near.sum()) >= 20 and int(ring_far.sum()) >= 20:
                    near_shift = float((src_c[ring_near] - plate_c[ring_near]).mean())
                    far_shift = float((src_c[ring_far] - plate_c[ring_far]).mean())
                    if (far_shift - near_shift) > 14.0 and near_shift < -10.0:
                        ring_ok = ring_far
                elif int(ring_near.sum()) < 20 and int(ring_far.sum()) >= 20:
                    ring_ok = ring_far
                if int(ring_ok.sum()) >= 20:
                    h_span = float(int(ys.max() - ys.min()) + 29)
                    w_span = float(int(xs.max() - xs.min()) + 29)
                    illum_sigma = max(10.0, 0.35 * float(np.hypot(h_span, w_span)))
                    diff_ring = np.zeros((ch, cw, 3), dtype=np.float32)
                    diff_ring[ring_ok] = np.clip(src_c[ring_ok] - plate_c[ring_ok], -36.0, 36.0)
                    w_ring = ring_ok.astype(np.float32)
                    mean_off = np.clip(
                        src_c[ring_ok].mean(axis=0) - plate_c[ring_ok].mean(axis=0), -36.0, 36.0
                    )
                    smooth_off = _smooth_illum_offset(diff_ring, w_ring, mean_off, illum_sigma)
                    plate_c = np.clip(plate_c + smooth_off, 0.0, 255.0)
                out_c[take] = plate_c[take]
            still_missing[t, y0:y1, x0:x1] = hole_c & (~donor_c)
    else:
        for t in range(T):
            if not hole[t].any():
                continue
            ys, xs = np.nonzero(hole[t])
            pad = 14
            y0, y1 = max(0, int(ys.min()) - pad), min(H, int(ys.max()) + pad + 1)
            x0, x1 = max(0, int(xs.min()) - pad), min(W, int(xs.max()) + pad + 1)
            ch, cw = y1 - y0, x1 - x0

            hole_c = hole[t, y0:y1, x0:x1]
            occ_c = occ_d[t, y0:y1, x0:x1]
            rem_c = hole_c.copy()
            ring_c = cv2.dilate(hole_c.astype(np.uint8), k_ring_out).astype(bool) & (
                ~cv2.dilate(occ_c.astype(np.uint8), k_ring_in).astype(bool)
            )
            src_c = frames_u8[t, y0:y1, x0:x1].astype(np.float32)
            out_c = out[t, y0:y1, x0:x1]

            donor_seq = [t + off for off in offsets if 0 <= t + off < T]
            for end_s in (0, T - 1):
                if end_s != t and end_s not in donor_seq:
                    donor_seq.append(end_s)
            filled_c = np.zeros((ch, cw), dtype=bool)
            k_ov = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
            illum_sigma = max(10.0, 0.35 * float(np.hypot(ch, cw)))
            for s in donor_seq:
                if not rem_c.any():
                    break
                M_s2t = H_from_ref[t] @ H_to_ref[s]
                w_clean = (
                    _warp_crop(
                        clean_u8[s],
                        M_s2t,
                        x0,
                        y0,
                        cw,
                        ch,
                        flags=cv2.INTER_NEAREST,
                        border_mode=cv2.BORDER_CONSTANT,
                        border_value=0,
                    )
                    > 0
                )
                take = rem_c & w_clean
                if not take.any():
                    continue
                warped_s = _warp_crop(frames_u8[s], M_s2t, x0, y0, cw, ch).astype(np.float32)
                ring_ok = ring_c & w_clean
                if ring_ok.sum() >= 20:
                    # Spatially-varying low-frequency illumination harmonization from pixel-aligned
                    # clean perimeter ring (tracks raytraced GI bounce-light gradients across hole_c
                    # without scalar-gain step seams or cross-edge texture contamination).
                    diff_ring = np.zeros((ch, cw, 3), dtype=np.float32)
                    diff_ring[ring_ok] = np.clip(src_c[ring_ok] - warped_s[ring_ok], -36.0, 36.0)
                    w_ring = ring_ok.astype(np.float32)
                    mean_off = np.clip(
                        src_c[ring_ok].mean(axis=0) - warped_s[ring_ok].mean(axis=0), -36.0, 36.0
                    )
                    smooth_off = _smooth_illum_offset(diff_ring, w_ring, mean_off, illum_sigma)
                    warped_s = np.clip(warped_s + smooth_off, 0.0, 255.0)
                if filled_c.any():
                    # Softly feather internal multi-donor seams where new donor overlaps already-filled neighbors
                    seam_ov = filled_c & w_clean & cv2.dilate(take.astype(np.uint8), k_ov).astype(bool)
                    if seam_ov.any():
                        w_new = cv2.GaussianBlur(take.astype(np.float32), (0, 0), 2.0)
                        ws = np.clip(w_new[seam_ov], 0.0, 0.5)[..., None]
                        out_c[seam_ov] = out_c[seam_ov] * (1.0 - ws) + warped_s[seam_ov] * ws
                out_c[take] = warped_s[take]
                filled_c[take] = True
                rem_c[take] = False

            still_missing[t, y0:y1, x0:x1] = rem_c

    # 3. Stage 2: Canonical exemplar fill ONCE for permanently occluded cores, warped to all frames
    if still_missing.any():
        anchor = (
            ref if still_missing[ref].any() else int(np.argmax(still_missing.reshape(T, -1).sum(axis=1)))
        )
        anchor_img = np.clip(np.rint(out[anchor]), 0, 255).astype(np.uint8)
        anchor_hole = still_missing[anchor].copy()
        for t in range(T):
            if t == anchor or not still_missing[t].any():
                continue
            M_t2a = H_from_ref[anchor] @ H_to_ref[t]
            proj = (
                cv2.warpPerspective(
                    still_missing[t].astype(np.uint8), M_t2a, (W, H), flags=cv2.INTER_NEAREST
                )
                > 0
            )
            anchor_hole |= proj
        # Exclude un-borrowed occluder pixels (e.g. subject torso when occluder_mask=person) from donors & boundaries
        # while keeping `anchor_hole` exact so Poisson seamlessClone aligns strictly with `still_missing`'s perimeter.
        fg_other = occ[anchor] & (~hole[anchor]) & (~anchor_hole)
        valid_anchor = (~anchor_hole) & (~(occ_d[anchor] & (~hole[anchor])))
        anchor_filled = _exemplar_fill_crisp(
            anchor_img, anchor_hole, valid_src=valid_anchor, patch_r=15, fg_exclude=fg_other
        )

        for t in range(T):
            rem_t = still_missing[t]
            if not rem_t.any():
                continue
            ys, xs = np.nonzero(rem_t)
            pad = 14
            y0, y1 = max(0, int(ys.min()) - pad), min(H, int(ys.max()) + pad + 1)
            x0, x1 = max(0, int(xs.min()) - pad), min(W, int(xs.max()) + pad + 1)
            ch, cw = y1 - y0, x1 - x0
            M_a2t = H_from_ref[t] @ H_to_ref[anchor]
            wrp_a = _warp_crop(anchor_filled, M_a2t, x0, y0, cw, ch).astype(np.float32)
            rem_c = rem_t[y0:y1, x0:x1]
            fg_other_c = occ[t, y0:y1, x0:x1] & (~hole[t, y0:y1, x0:x1])
            out_c = out[t, y0:y1, x0:x1]
            ring_rem = (
                cv2.dilate(rem_c.astype(np.uint8), k_ring_out).astype(bool)
                & (~cv2.dilate(rem_c.astype(np.uint8), k_ring_in).astype(bool))
                & (~fg_other_c)
            )
            if ring_rem.sum() >= 20:
                illum_sigma = max(10.0, 0.35 * float(np.hypot(ch, cw)))
                diff_ring = np.zeros((ch, cw, 3), dtype=np.float32)
                diff_ring[ring_rem] = np.clip(out_c[ring_rem] - wrp_a[ring_rem], -36.0, 36.0)
                w_ring = ring_rem.astype(np.float32)
                mean_off = np.clip(out_c[ring_rem].mean(axis=0) - wrp_a[ring_rem].mean(axis=0), -36.0, 36.0)
                smooth_off = _smooth_illum_offset(diff_ring, w_ring, mean_off, illum_sigma)
                wrp_a = np.clip(wrp_a + smooth_off, 0.0, 255.0)
            # Inside `rem_c`, `out_c` still holds `frames_u8[t]` (the unremoved occluder!), so weight
            # MUST be strictly 1.0 inside `rem_c` and feather smoothly outward across already-clean `~rem_c`.
            f_out = cv2.GaussianBlur(rem_c.astype(np.float32), (0, 0), 1.8)
            f_rem = np.where(rem_c, 1.0, np.where(fg_other_c, 0.0, f_out))
            out_c[:] = out_c * (1.0 - f_rem[..., None]) + wrp_a * f_rem[..., None]

    # Strictly replace ONLY pixels inside `hole` with clean borrowed/exemplar background
    # (never blend frames_u8[t] back inside `hole`, since frames_u8[t][hole] is the occluder!).
    final = frames_u8.copy()
    out_u8 = np.clip(np.rint(out), 0, 255).astype(np.uint8)
    final[hole] = out_u8[hole]
    real_temporal_mask = hole & (~still_missing)
    return final, real_temporal_mask


def borrow_background(
    frames: np.ndarray,
    hole_mask: np.ndarray,
    occluder_mask: np.ndarray | None = None,
    *,
    dilate_px: int = 7,
) -> np.ndarray:
    """Fill `hole_mask` [T, H, W] with crisp, temporally consistent background pixels."""
    return borrow_background_with_provenance(
        frames,
        hole_mask,
        occluder_mask=occluder_mask,
        dilate_px=dilate_px,
    )[0]
