"""MiniMax H3 per-token SDEdit and FlowEdit sampler and text conditioning cache."""

from __future__ import annotations

import comfy.model_management
import comfy.nested_tensor
import comfy.sample
import comfy.samplers
import comfy.utils
import torch
import torch.nn.functional as F

_H3_FRAME_PER_TOKEN = (1, 4, 4, 4, 4)


def _squeeze_mask(mask_px: torch.Tensor) -> torch.Tensor:
    m = mask_px.float().clamp(0.0, 1.0)
    if m.ndim == 2:
        return m.unsqueeze(0)
    if m.ndim == 4:
        # Handle [T, H, W, 1] before [1, T, H, W] so T=1 masks (1, H, W, 1) keep time dim 0.
        if m.shape[-1] == 1 and m.shape[1] > 4 and m.shape[2] > 4:
            return m.squeeze(-1)
        if m.shape[0] == 1:
            return m.squeeze(0)
        if m.shape[1] == 1:
            return m.squeeze(1)
        if m.shape[-1] == 1:
            return m.squeeze(-1)
    if m.ndim == 5:
        return m[0, 0]
    return m


def _h3_starts(t_lat: int) -> list[int]:
    starts = [0]
    for k in range(int(t_lat)):
        starts.append(starts[-1] + _H3_FRAME_PER_TOKEN[k % 5])
    return starts


def build_flow_sigmas(
    sigma_start: float,
    *,
    shift: float = 12.0,
    min_active_steps: int = 8,
    num_steps: int = 0,
) -> torch.Tensor:
    """Smooth, strictly monotonic MiniMax-H3 shift-consistent sigma schedule across all sigma_start in (0, 1].

    Parameterizes step spacing by arc length along (b, w_sig * sigma(b)) where b(sigma) is the exact
    inverse flow-shift progress under shift=12.0:
      - High-sigma structure steps follow MiniMax-H3's native shift=12.0 progress b,
      - Low-sigma detail steps smoothly bound delta_sigma <= 0.10 without any 0.50 cliff or dead branch.
    """
    sig_top = min(1.0, max(0.05, float(sigma_start)))
    s = max(1.0, float(shift))
    b0 = sig_top / (s + sig_top * (1.0 - s))
    n_steps = (
        int(num_steps)
        if int(num_steps) > 0
        else max(int(min_active_steps), int(round(6.0 + 8.0 * sig_top)))
    )

    grid_b = torch.linspace(b0, 0.0, 2049, dtype=torch.float64)
    grid_sig = (s * grid_b) / (1.0 + (s - 1.0) * grid_b)
    w_sig = 0.65
    ds = torch.hypot(grid_b[1:] - grid_b[:-1], w_sig * (grid_sig[1:] - grid_sig[:-1]))
    arc = torch.cat([torch.zeros(1, dtype=torch.float64), torch.cumsum(ds, dim=0)])
    targets = torch.linspace(0.0, float(arc[-1]), n_steps + 1, dtype=torch.float64)
    idx = torch.searchsorted(arc, targets).clamp(1, arc.numel() - 1)
    a0, a1 = arc[idx - 1], arc[idx]
    t = torch.where(a1 > a0, (targets - a0) / (a1 - a0).clamp(min=1e-12), torch.zeros_like(targets))
    vals = torch.lerp(grid_sig[idx - 1], grid_sig[idx], t).to(torch.float32)
    vals[0] = float(sig_top)
    vals[-1] = 0.0
    return vals


def _pack_video_stream(tensor_5d: torch.Tensor, latent_shapes) -> torch.Tensor:
    if latent_shapes is None:
        return tensor_5d
    if len(latent_shapes) == 1:
        return tensor_5d.expand(latent_shapes[0])
    parts = [tensor_5d.expand(latent_shapes[0])]
    parts.extend(tensor_5d.new_zeros(sh) for sh in latent_shapes[1:])
    return comfy.utils.pack_latents(parts)[0]


def _pool_spatial_to_dit_patch(mask_5d: torch.Tensor, patch_hw: tuple[int, int] = (2, 2)) -> torch.Tensor:
    """Pool a 5D [B, C, T, H, W] mask via amax onto MiniMax-H3's (ph, pw) 2x2 DiT patch grid."""
    ph, pw = int(patch_hw[0]), int(patch_hw[1])
    if ph <= 1 and pw <= 1:
        return mask_5d
    h, w = int(mask_5d.shape[-2]), int(mask_5d.shape[-1])
    lead = mask_5d.shape[:-2]
    padded = F.pad(
        mask_5d.reshape((-1,) + mask_5d.shape[-3:]),
        (0, (-w) % pw, 0, (-h) % ph),
        mode="replicate",
    )
    padded = padded.reshape(lead + padded.shape[-2:])
    hp, wp = padded.shape[-2] // ph, padded.shape[-1] // pw
    am = padded.reshape(lead + (hp, ph, wp, pw)).amax(dim=(-3, -1))
    return am.repeat_interleave(ph, dim=-2).repeat_interleave(pw, dim=-1)[..., :h, :w]


class _BranchWrap:
    def __init__(self, inner_model, cond_list, cond_neg=None, cfg: float = 1.0):
        self.inner_model = inner_model
        self.cond_list = cond_list
        self.cond_neg = cond_neg
        self.cfg = float(cfg)

    def __call__(self, x, sigma, model_options=None, seed=None):
        return comfy.samplers.sampling_function(
            self.inner_model,
            x,
            sigma,
            self.cond_neg,
            self.cond_list,
            self.cfg,
            model_options=model_options or {},
            seed=seed,
        )


def pool_h3_field(
    field_px: torch.Tensor,
    t_lat: int,
    h_lat: int,
    w_lat: int,
    *,
    temporal_mode: str = "amax",
) -> torch.Tensor:
    """Pool a continuous [0, 1] spatiotemporal field onto H3's (1,4,4,4,4) VAE latent grid.

    Uses spatial area-mean over each VAE cell and `temporal_mode="amax"` across each 4-frame
    temporal latent token by default so moving limbs/silhouettes entering a 4-frame token mid-chunk
    do not lose 75% of their denoising strength (while temporal onset ramps remain smooth across `envelope`).
    """
    m = _squeeze_mask(field_px)
    n_px = int(m.shape[0])
    sp = F.adaptive_avg_pool2d(m.unsqueeze(1), (h_lat, w_lat)).squeeze(1)
    starts = _h3_starts(t_lat)
    if starts[-1] != n_px:
        pool_fn = F.adaptive_max_pool3d if temporal_mode == "amax" else F.adaptive_avg_pool3d
        out = pool_fn(sp.unsqueeze(0).unsqueeze(0), (t_lat, h_lat, w_lat))
    elif temporal_mode == "amax":
        toks = [sp[starts[k] : starts[k + 1]].amax(dim=0) for k in range(int(t_lat))]
        out = torch.stack(toks, dim=0).unsqueeze(0).unsqueeze(0)
    else:
        toks = [sp[starts[k] : starts[k + 1]].mean(dim=0) for k in range(int(t_lat))]
        out = torch.stack(toks, dim=0).unsqueeze(0).unsqueeze(0)
    return out.clamp(0.0, 1.0)


def pool_h3_lam_field(
    lam_px: torch.Tensor,
    mask_px: torch.Tensor,
    t_lat: int,
    h_lat: int,
    w_lat: int,
) -> torch.Tensor:
    """Support-weighted pooling of lam(x, y, t) onto H3's 3D VAE latent grid.

    Inactive pixels (mask_px == 0) store 0.0 in lam_px; unweighted 3D mean would artificially dilute
    outer-boundary and temporal-onset tokens (where lam -> 0.75..0.85) down toward 0.0 (pure SDEdit).
    Weighting strictly by active pixel support preserves exact lam == 0 inside pure-SDEdit cores while
    keeping full FlowEdit anchoring on boundary and onset tokens.
    """
    lam = _squeeze_mask(lam_px)
    sup = (_squeeze_mask(mask_px) > 1e-3).to(lam.dtype)
    num = pool_h3_field(lam * sup, t_lat, h_lat, w_lat, temporal_mode="mean")
    den = pool_h3_field(sup, t_lat, h_lat, w_lat, temporal_mode="mean")
    return torch.where(den > 1e-6, num / den.clamp(min=1e-6), torch.zeros_like(num)).clamp(0.0, 1.0)


class SpatialFlowSampler(comfy.samplers.Sampler):
    """Apply spatially varying noise onset and source coupling on the H3 token grid."""

    def __init__(
        self,
        *,
        z_draft_packed: torch.Tensor,
        spatial_mask: torch.Tensor,
        lam_field: torch.Tensor,
        need_src: bool,
        cfg: float = 1.0,
        lam_end_ratio: float = 1.0,
    ):
        self.z_draft_raw = z_draft_packed
        self.spatial_mask = spatial_mask
        self.lam_field = lam_field
        self.need_src = bool(need_src)
        self.cfg = float(cfg)
        self.lam_end_ratio = min(1.0, max(0.0, float(lam_end_ratio)))

    def sample(
        self,
        guider,
        sigmas,
        extra_args,
        callback,
        noise,
        latent_image=None,
        denoise_mask=None,
        disable_pbar=False,
    ):
        inner_model = guider.inner_model
        model_sampling = inner_model.model_sampling
        latent_shapes = getattr(inner_model, "latent_shapes", None)
        device = noise.device
        seed = int(extra_args.get("seed", 0))

        z_src = latent_image
        z_draft = self.z_draft_raw.to(device=device, dtype=torch.float32)
        if torch.count_nonzero(z_draft) > 0:
            z_draft = inner_model.process_latent_in(z_draft)

        # Pool on the DiT patch grid to keep partially active boundary patches intact.
        raw_spatial = self.spatial_mask.to(device=device, dtype=torch.float32)
        patch_sz = getattr(getattr(inner_model, "diffusion_model", None), "patch_size", (1, 2, 2))
        patch_hw = (int(patch_sz[1]), int(patch_sz[2])) if len(patch_sz) >= 3 else (2, 2)
        tok_spatial = _pool_spatial_to_dit_patch(raw_spatial, patch_hw=patch_hw)
        m_onset_cell = _pack_video_stream(raw_spatial, latent_shapes)
        m_onset_tok = _pack_video_stream(tok_spatial, latent_shapes)
        active_cell = m_onset_cell > 1e-4
        active = m_onset_tok > 1e-4

        m_tok = (
            comfy.utils.pack_latents(
                inner_model._token_grid_masks(
                    denoise_mask.to(device=device, dtype=torch.float32), latent_shapes
                )
            )[0]
            .to(device=device, dtype=torch.float32)
            .clamp(0.0, 1.0)
        )
        m_tok = torch.where(active, m_tok, torch.zeros_like(m_tok))

        # Spatiotemporal SDEdit <-> FlowEdit coupling lam_tok(x, y, t)
        lam_tok = _pack_video_stream(
            self.lam_field.to(device=device, dtype=torch.float32), latent_shapes
        ).clamp(0.0, 1.0)
        lam_tok = torch.where(active_cell, lam_tok, torch.zeros_like(lam_tok))
        has_flow = self.need_src and bool((lam_tok > 1e-4).any().item())
        if has_flow:
            lam_tok = torch.where(active & (~active_cell), torch.ones_like(lam_tok), lam_tok)

        # Unified per-token initialization: beta(x,y,t) = 1 - lam(x,y,t)
        z_init = torch.where(active_cell, lam_tok * z_src + (1.0 - lam_tok) * z_draft, z_src)

        neg_cond = guider.conds.get("negative", None) if self.cfg > 1.0 else None
        tar_wrap = _BranchWrap(
            inner_model, guider.conds.get("positive", None), cond_neg=neg_cond, cfg=self.cfg
        )
        src_wrap = (
            _BranchWrap(inner_model, guider.conds.get("src", None), cond_neg=None, cfg=1.0)
            if has_flow
            else None
        )

        model_opts = extra_args.get("model_options", {})
        s_in = noise.new_ones([noise.shape[0]])
        n_steps = len(sigmas) - 1
        eps = noise * float(getattr(model_sampling, "noise_scale", 1.0))

        s0_eff = m_tok * float(sigmas[0])
        x = (1.0 - s0_eff) * z_init + s0_eff * eps

        for i in range(n_steps):
            s = sigmas[i]
            s_next = sigmas[i + 1]
            dt = s_next - s
            s_f = float(s)
            s_vec = s_in * s

            s_eff = m_tok * s_f
            x_src_s = (1.0 - s_eff) * z_src + s_eff * eps
            x_in = torch.where(active, x, x_src_s)

            # MiniMaxH3Model.forward pre-scales model_output by denoise_mask (m_tok), so
            # CONST.calculate_denoised returns x_in - (m_tok * s) * v_pred = x_in - s_eff * v_pred.
            # Dividing by s_eff recovers the exact unscaled DiT flow velocity v_pred = dx / d(m_tok * s).
            s_eff_safe = s_eff.clamp(min=1e-6)
            has_step = s_eff > 1e-6
            x0_tar_c = tar_wrap(x_in, s_vec, model_options=model_opts, seed=seed)
            v_tar = torch.where(has_step, (x_in - x0_tar_c) / s_eff_safe, torch.zeros_like(x_in))
            if src_wrap is not None:
                if self.lam_end_ratio >= 0.999:
                    x0_src_c = src_wrap(x_src_s, s_vec, model_options=model_opts, seed=seed)
                    v_src = torch.where(
                        has_step, (x_src_s - x0_src_c) / s_eff_safe, torch.zeros_like(x_src_s)
                    )
                    v_eff = v_tar + lam_tok * ((eps - z_src) - v_src)
                else:
                    tau = i / float(max(1, n_steps - 1)) if n_steps > 1 else 0.0
                    lam_scale = 1.0 - (1.0 - self.lam_end_ratio) * max(0.0, (tau - 0.60) / 0.40)
                    if lam_scale > 1e-4:
                        x0_src_c = src_wrap(x_src_s, s_vec, model_options=model_opts, seed=seed)
                        v_src = torch.where(
                            has_step, (x_src_s - x0_src_c) / s_eff_safe, torch.zeros_like(x_src_s)
                        )
                        v_eff = v_tar + (lam_scale * lam_tok) * ((eps - z_src) - v_src)
                    else:
                        v_eff = v_tar
            else:
                v_eff = v_tar

            # Exact per-token Euler integration along tau = m_tok * s (step size d_tau = m_tok * dt).
            x_step = x_in + (m_tok * dt) * v_eff
            s_next_f = float(s_next)
            if s_next_f <= 1e-6:
                x_src_next = z_src
            else:
                s_next_eff = m_tok * s_next_f
                x_src_next = (1.0 - s_next_eff) * z_src + s_next_eff * eps
            x = torch.where(active, x_step, x_src_next)

        return model_sampling.inverse_noise_scaling(sigmas[-1], x)


class VideoCaPSpatialFlowRender:
    """Pure spatiotemporal SDEdit <-> FlowEdit node: native H3 per-token timesteps + lam(x, y, t)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "cond_tar": ("CONDITIONING",),
                "z_src": ("LATENT",),
                "z_draft": ("LATENT",),
                "mask": ("MASK",),
                "lam_mask": ("MASK",),
                "sigma_start": ("FLOAT", {"default": 0.85, "min": 0.10, "max": 1.0, "step": 0.01}),
                "seed": ("INT", {"default": 7591, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
            },
            "optional": {
                "cond_src": ("CONDITIONING",),
                "cond_neg": ("CONDITIONING",),
                "cfg": ("FLOAT", {"default": 1.0, "min": 1.0, "max": 15.0, "step": 0.1}),
                "shift": ("FLOAT", {"default": 12.0, "min": 1.0, "max": 30.0, "step": 0.1}),
                "context_floor": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 0.5, "step": 0.01}),
                "progress_space_mask": ("BOOLEAN", {"default": False}),
                "num_steps": ("INT", {"default": 0, "min": 0, "max": 64}),
                "lam_end_ratio": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05}),
            },
        }

    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("samples",)
    FUNCTION = "render"
    CATEGORY = "video_cap"

    def render(
        self,
        model,
        cond_tar,
        z_src,
        z_draft,
        mask,
        lam_mask,
        sigma_start,
        seed,
        cond_src=None,
        cond_neg=None,
        cfg=1.0,
        shift=12.0,
        context_floor=0.0,
        progress_space_mask=False,
        num_steps=0,
        lam_end_ratio=1.0,
    ):
        src_samples = z_src["samples"]
        drf_samples = z_draft["samples"]
        if src_samples.is_nested:
            vid_shape = src_samples.unbind()[0].shape
            draft_packed, _ = comfy.utils.pack_latents(drf_samples.unbind())
        else:
            vid_shape = src_samples.shape
            draft_packed = drf_samples

        t_lat, h_lat, w_lat = int(vid_shape[2]), int(vid_shape[3]), int(vid_shape[4])
        drf_shape = drf_samples.unbind()[0].shape if drf_samples.is_nested else drf_samples.shape
        if tuple(drf_shape) != tuple(vid_shape):
            raise ValueError(f"z_src shape {tuple(vid_shape)} != z_draft shape {tuple(drf_shape)}")
        if _squeeze_mask(mask).shape != _squeeze_mask(lam_mask).shape:
            raise ValueError(
                f"mask shape {_squeeze_mask(mask).shape} != lam_mask shape {_squeeze_mask(lam_mask).shape}"
            )
        denoise_mask = pool_h3_field(mask, t_lat, h_lat, w_lat, temporal_mode="amax")
        lam_field = pool_h3_lam_field(lam_mask, mask, t_lat, h_lat, w_lat)

        if bool(progress_space_mask):
            # Map fractional denoising progress m in [0, 1] through MiniMax-H3's exact shift=12.0
            # curve b_tok = m * b0 -> sigma_tok = s*b_tok / (1 + (s-1)*b_tok) so m=0.50 delivers
            # true half denoising progress instead of collapsing to ~4% under linear m*sigma.
            s_val = max(1.0, float(shift))
            sig0 = min(1.0, max(0.05, float(sigma_start)))
            b0 = sig0 / (s_val + sig0 * (1.0 - s_val))
            b_tok = denoise_mask * b0
            sig_tok = (s_val * b_tok) / (1.0 + (s_val - 1.0) * b_tok)
            denoise_mask_sigma = (sig_tok / sig0).clamp(0.0, 1.0)
            denoise_mask_sigma = torch.where(
                denoise_mask > 1e-4, denoise_mask_sigma, torch.zeros_like(denoise_mask_sigma)
            )
        else:
            denoise_mask_sigma = denoise_mask

        noise = comfy.sample.prepare_noise(src_samples, int(seed), None)
        sigmas = build_flow_sigmas(float(sigma_start), shift=float(shift), num_steps=int(num_steps))

        need_src = (cond_src is not None) and bool((lam_field > 1e-4).any().item())
        eff_cfg = float(cfg) if (cond_neg is not None and float(cfg) > 1.0) else 1.0

        guider = comfy.samplers.CFGGuider(model)
        guider.set_cfg(eff_cfg)
        cond_dict = {"positive": cond_tar}
        if need_src:
            cond_dict["src"] = cond_src
        if eff_cfg > 1.0 and cond_neg is not None:
            cond_dict["negative"] = cond_neg
        guider.inner_set_conds(cond_dict)

        if float(context_floor) > 0.0:
            guider_mask = torch.where(
                denoise_mask_sigma > 1e-4,
                torch.clamp(denoise_mask_sigma, min=float(context_floor), max=1.0),
                torch.zeros_like(denoise_mask_sigma),
            )
        else:
            guider_mask = denoise_mask_sigma
        sampler = SpatialFlowSampler(
            z_draft_packed=draft_packed,
            spatial_mask=denoise_mask,
            lam_field=lam_field,
            need_src=need_src,
            cfg=eff_cfg,
            lam_end_ratio=float(lam_end_ratio),
        )
        out_samples = guider.sample(
            noise,
            src_samples,
            sampler,
            sigmas,
            denoise_mask=guider_mask,
            disable_pbar=True,
            seed=int(seed),
        )
        out_latent = z_src.copy()
        out_latent.pop("noise_mask", None)
        out_latent["samples"] = out_samples.to(comfy.model_management.intermediate_device())
        return (out_latent,)


class VideoCaPLoadMiniMaxTextCond:
    """Load disk-cached MiniMax-H3 text-only conditioning without touching CLIPLoader / Qwen3-VL VRAM."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "cond_path": ("STRING", {"default": ""}),
                "width": ("INT", {"default": 640, "min": 32, "max": 4096, "step": 32}),
                "height": ("INT", {"default": 384, "min": 32, "max": 4096, "step": 32}),
                "length": ("INT", {"default": 124, "min": 5, "max": 3600, "step": 1}),
            }
        }

    RETURN_TYPES = ("CONDITIONING", "LATENT")
    RETURN_NAMES = ("positive", "latent")
    FUNCTION = "load"
    CATEGORY = "video_cap"

    def load(self, cond_path: str, width: int, height: int, length: int):
        from comfy_extras.nodes_minimax_h3 import _empty_av_latent

        latent, _ = _empty_av_latent(int(width), int(height), int(length))
        cond = torch.load(cond_path, map_location="cpu", weights_only=False)
        return (cond, latent)


class VideoCaPEncodeAndCacheMiniMaxTextCond:
    """Bit-identical wrapper around MiniMaxH3ImageToVideo (text-only) that atomically caches conditioning on disk."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "clip": ("CLIP",),
                "vae": ("VAE",),
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "width": ("INT", {"default": 640, "min": 32, "max": 4096, "step": 32}),
                "height": ("INT", {"default": 384, "min": 32, "max": 4096, "step": 32}),
                "length": ("INT", {"default": 124, "min": 5, "max": 3600, "step": 1}),
                "cond_path": ("STRING", {"default": ""}),
            }
        }

    RETURN_TYPES = ("CONDITIONING", "LATENT")
    RETURN_NAMES = ("positive", "latent")
    FUNCTION = "encode"
    CATEGORY = "video_cap"

    def encode(self, clip, vae, prompt: str, width: int, height: int, length: int, cond_path: str):
        import os
        import uuid
        from pathlib import Path

        from comfy_extras.nodes_minimax_h3 import _empty_av_latent

        latent, _ = _empty_av_latent(int(width), int(height), int(length))
        tokens = clip.tokenize(prompt, images=[])
        cond = clip.encode_from_tokens_scheduled(tokens)
        if cond_path:
            dst = Path(cond_path)
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_name(f".{dst.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
            try:
                cpu_cond = [
                    [
                        t.detach().cpu() if isinstance(t, torch.Tensor) else t,
                        {k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v) for k, v in d.items()},
                    ]
                    for t, d in cond
                ]
                torch.save(cpu_cond, str(tmp))
                tmp.replace(dst)
            except Exception:
                tmp.unlink(missing_ok=True)
        return (cond, latent)


NODE_CLASS_MAPPINGS = {
    "VideoCaPSpatialFlowRender": VideoCaPSpatialFlowRender,
    "VideoCaPLoadMiniMaxTextCond": VideoCaPLoadMiniMaxTextCond,
    "VideoCaPEncodeAndCacheMiniMaxTextCond": VideoCaPEncodeAndCacheMiniMaxTextCond,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "VideoCaPSpatialFlowRender": "Code as Causality Spatiotemporal FlowEdit Renderer (Pure)",
    "VideoCaPLoadMiniMaxTextCond": "Code as Causality Load Cached MiniMax-H3 Text Cond",
    "VideoCaPEncodeAndCacheMiniMaxTextCond": "Code as Causality Encode & Cache MiniMax-H3 Text Cond",
}
