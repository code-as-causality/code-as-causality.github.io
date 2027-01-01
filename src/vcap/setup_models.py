"""Fetch the four MiniMax H3 weights and verify every checkpoint before use."""

import hashlib

from huggingface_hub import hf_hub_download

from .config import REPO_ROOT

models_dir = REPO_ROOT / "work/ComfyUI/models"
REVISION = "4b53a35191437de05370da548e59aeabe2a5a09a"
WEIGHTS = {
    "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors": "e889202c41dafb67b10d67b97f0d8541508036a6090af23425a5c2615d03c47a",
    "diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors": "9255f52b6677845ad238f20dfaafa94727053694127ab7f255c048f0f9365779",
    "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors": "35a88d51044231fe332301d7a62aa81e3f2cba62febeb446e2c1e3e0ef76f2c6",
    "vae/minimax_h3_video_vae_int8_convrot.safetensors": "52a2c8c73583c86e4f41cdcce3a6ad0ea562987bc0bf3d60a0cef5f5c8e60c0e",
}


def install_h3():
    for rel, expected in WEIGHTS.items():
        dst = models_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.is_file():
            hf_hub_download(
                repo_id="Comfy-Org/MiniMax-H3",
                filename=rel,
                revision=REVISION,
                local_dir=str(models_dir),
            )
        with dst.open("rb") as fh:
            digest = hashlib.file_digest(fh, "sha256").hexdigest()
        if digest != expected:
            raise SystemExit(f"SHA-256 mismatch for {dst}: got {digest}, expected {expected}")
        print(f"Verified {rel} ({digest[:12]})")


def install_sam3():
    from .sam3 import verify_checkpoint

    folder = REPO_ROOT / "work/sam3"
    if not (folder / "sam3.pt").is_file():
        hf_hub_download("facebook/sam3", filename="sam3.pt", local_dir=folder)
    print("Verified SAM 3", verify_checkpoint())


if __name__ == "__main__":
    install_h3()
    install_sam3()
