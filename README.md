<div align="center">

# Code as Causality

**Language Model Programs for Better Video Diffusion and World Modeling**

[![Project page](https://img.shields.io/badge/Project_Page-1D5FD6?style=flat-square)](https://code-as-causality.github.io/) [![Dataset](https://img.shields.io/badge/Dataset-25282E?style=flat-square&logo=huggingface&logoColor=FFD21E)](https://huggingface.co/datasets/Hongyang-Du/code_as_causal) [![9 benchmarks](https://img.shields.io/badge/9_Benchmarks-087847?style=flat-square)](EVALUATION.md)

</div>

## Examples and pipeline

<p align="center">
  <a href="https://code-as-causality.github.io/#case-E02"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/media/cut/E02-loop.jpg"><img width="32%" src="figures/chair.webp" alt="A robot turns a chair 180 degrees"></picture></a>
  <a href="https://code-as-causality.github.io/#case-sim-F01"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/media/cut/F01-loop.jpg"><img width="32%" src="figures/fluid.webp" alt="Changing the outlet position changes the flow in two tanks"></picture></a>
  <a href="https://code-as-causality.github.io/#case-glide"><picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/media/cut/glide-loop.jpg"><img width="32%" src="figures/glider.webp" alt="A glider follows the same trajectory as green hills give way to clouds at sunset"></picture></a>
</p>

A coding agent writes a short Python program to control what happens in a video. For a 180° chair turn, SAM 3 tracks the chair and the program rotates its pixels frame by frame. A frozen video model, MiniMax H3, redraws the edited region to restore texture and lighting. The agent reviews the result and can revise the edit once.

<p align="center">
  <a href="https://code-as-causality.github.io/#method"><picture>
    <source media="screen and (max-width: 767px) and (prefers-reduced-motion: reduce)" srcset="figures/pipeline.svg#mobile-still">
    <source media="screen and (max-width: 767px)" srcset="figures/pipeline.svg#mobile">
    <source media="(prefers-reduced-motion: reduce)" srcset="figures/pipeline.svg#still">
    <img width="100%" src="figures/pipeline.svg" alt="Animated pipeline showing the initial video, SAM 3 tracks, Python draft, masked redraw and review">
  </picture></a>
</p>

## Setup

On Linux, install Python 3.12, CUDA builds of [PyTorch and torchvision](https://pytorch.org/get-started/locally/), [uv](https://docs.astral.sh/uv/), Git, curl and FFmpeg. Clone the code without the website videos.

```bash
git clone --filter=blob:none --sparse \
  https://github.com/code-as-causality/code-as-causality.github.io.git
cd code-as-causality.github.io
git sparse-checkout set benchmarks custom_node figures src tests
```

For a first check on CPU, run the [one-case input check](EVALUATION.md#check-the-inputs-first) before installing the generation models. It downloads VBVR-Pro and verifies that both methods use the same inputs.

Request [SAM 3 access](https://huggingface.co/facebook/sam3), export your Hugging Face token as `HF_TOKEN` and install the [Codex CLI](https://github.com/openai/codex). The shared checkpoints need 60 GiB of disk space.

```bash
codex login
bash setup.sh
work/venv/bin/python -m pytest -q
```

Setup uses [v20.49](config.yaml). The **[evaluation guide](EVALUATION.md)** covers CPU checks, commands for all nine benchmarks and scoring existing videos.

[Website setup](docs/README.md) · [Interactive examples](https://code-as-causality.github.io/#apps)
