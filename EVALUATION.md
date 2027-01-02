# Benchmark evaluation

[Code as Causality](README.md) · [Setup](README.md#setup) · [Nine benchmarks](#evaluation) · [Score existing videos](#score-existing-videos) · [Results](#results)

Run the commands from the repository root. Start with the [checkout instructions](README.md#setup). The CPU checks need only Python 3.12, [uv](https://docs.astral.sh/uv/), Git, curl, FFmpeg and ffprobe. For generation, complete the model setup below.

## Check the inputs first

This quick check downloads the VBVR-Pro dataset and pinned evaluator, builds a pair of one-case manifests and checks that they match. It runs on CPU without model weights or judge credentials.

```bash
bash benchmarks/vbvr_pro/setup.sh --data-only
bash benchmarks/vbvr_pro/run.sh --limit 1 --dry-run
```

Every benchmark supports `--data-only` during setup and `--dry-run` during evaluation. Run setup again with `--skip-data` to install the scorer if you already have the dataset. If you already have predictions, skip to [scoring existing videos](#score-existing-videos).

<details>
<summary>Check all nine default splits on CPU</summary>

This downloads the datasets and evaluator code for every benchmark. Allow about 16 GiB of disk space plus the Python environment. Each dry run writes two manifests and checks their case IDs, order and generation settings.

```bash
(
  set -e
  for run in benchmarks/*/run.sh
  do
    bash "$(dirname "$run")/setup.sh" --data-only
    bash "$run" --dry-run
  done
)
```

</details>

## Install the generation models

1. Use a dedicated Python 3.12 installation with matching CUDA builds of [PyTorch and torchvision](https://pytorch.org/get-started/locally/) for your GPU. We tested on Ubuntu 24.04. Setup creates `work/venv` with access to the system packages of `python3` or `BASE_PY`. Packages installed only in a parent virtual environment may be missing. In that case, install the CUDA builds directly with `work/venv/bin/python -m pip` after the CPU check. To switch interpreters, move `work/venv` aside before running setup again.
2. Request access to [SAM 3](https://huggingface.co/facebook/sam3) and export `HF_TOKEN` from an account with access. Allow **60 GiB for the shared checkpoints** plus space for environments, datasets, scorer weights and outputs.
3. Install the [Codex CLI](https://github.com/openai/codex) and sign in. Set `CODEX_BIN` if the executable is outside your `PATH`. The planner uses `gpt-6.3-astra` by default. Set `VCAP_CODEX_MODEL` to a vision-capable model available to your account if needed. Record any model change with your results.

```bash
bash setup.sh --data-only
work/venv/bin/python -c 'import torch, torchvision; assert torch.cuda.is_available()'
codex login
bash setup.sh
work/venv/bin/python -m pytest -q
```

[Setup](setup.sh) pins ComfyUI and SAM 3, installs the [spatial sampler](custom_node/video_cap_unified), and checks the H3 weights, SAM 3 checkpoint and H3 prompt guides against SHA-256 hashes. Use `bash setup.sh --skip-weights` to install the software without downloading model checkpoints.

**Code as Causality v20.49** is the only configuration. [config.yaml](config.yaml) contains the editing settings, seven redraw levels, four source-retention levels and stage prompts. The Python package, environment variables and output files retain their `vcap`, `VCAP_*` and `video_cap_*` names for compatibility.

Generation uses local GPU workers. Codex receives prompts and sampled frames for planning and review. Some evaluators also send frames to a judge service. Use inputs you can share with those services. Run in an isolated environment with only the credentials you need. The pipeline checks generated Python and runs it in a subprocess, which is not a security boundary.

## Evaluation

The [project page](https://code-as-causality.github.io/#benchmarks) plots ten benchmarks. Six have runners in this release. World Models’ Last Exam, WorldReasonBench, PCVE-RigidBench and CoW-Bench require additional evaluation code. The release also includes the original Physics-IQ, VideoScience-Bench and RoboJudge.

Check the split before comparing scores. The page reports PhyCoVE on 530 matched videos. The runner defaults to 25 real edits, and `--split all` selects 533 cases. Reproducing the page’s exact sample requires the list of 530 matched IDs. The Sci-VBench replay below checks the aggregation formula with the upstream scores. The page reports a separate prompt-enhanced H3 run.

Each `run.sh` compares **MiniMax H3** with **Code as Causality** on the same ordered cases. For video editing, both start with the source clip. For image-to-video and text-to-video tasks, Code as Causality edits the exact MP4 scored as the H3 baseline. Before evaluation, the runner checks the [pinned revision](benchmarks/upstream.json) and rejects changes to tracked evaluator files, including rubrics and split lists.

| Benchmark | Input | Cases | Default split | Scoring |
| --- | --- | ---: | --- | --- |
| [CoVEBench](#covebench) | Video | 626 | All | Objective metrics and Qwen3.5-122B |
| [PhyCoVE](#phycove) | Video | 25 | Real | Fidelity, physical consistency and edit accuracy |
| [Physics-IQ](#physics-iq) | Image | 198 | Full | Original Physics-IQ protocol |
| [VBVR-Pro-Bench](#vbvr-pro-bench) | Image | 500 | All | Rule-based vision and OCR |
| [VideoScience-Bench](#videoscience-bench) | Text | 160 | All | Five weighted rubric scores |
| [Sci-VBench](#sci-vbench) | Text | 150 | Testmini | Three judge rounds and six visual metrics |
| [RoboJudge](#robojudge) | Image | 50 | Shared-50 | RoboJudge-9B |
| [RBench](#rbench) | Image | 50 | Common Manipulation | ReVidgen rubric with a Codex judge |
| [PhyWorldBench](#phyworldbench) | Text | 105 | Anti-Physics | One-step CAP over eight frames |
| **Total per method** | | **1,864** | | **2,967 with full Sci-VBench** |

### Run settings

- The scripts use all visible GPUs by default. Select devices with `CUDA_VISIBLE_DEVICES=0,1` or use `VCAP_GPUS` to restrict generation workers. Each run starts its own local ComfyUI workers and stops them on exit.
- H3 defaults to 20 steps and seed 7591, with exceptions below. Override them with `--h3-steps` and `--seed`. The editing sampler selects its own steps. H3 uses a 24 fps model clock.
- For exact comparisons, keep the GPU, CUDA, PyTorch and video encoder versions fixed. Changing the software stack can change the generated frames even with the same seed.
- Both methods use [H3 prompt enhancement](https://github.com/MiniMax-AI/MiniMax-H3/tree/199b7d0e1fd95e7b3eafa8c15eca692534142427/skills/h3-prompt-writing). Use `--h3-prompt-mode raw` to disable enhancement. Code as Causality still uses Codex to draft and review edits.
- Start with `--limit 1` for a small run, except on Physics-IQ. Use at least two cases for PhyCoVE FVD. Drop `--limit` to run the selected split. Use a distinct `--run-tag` for each comparison.
- Use `--discard-render-cache` for long runs if you don't need to render again from the same draft. A single 124-frame, 1024×1024 edit used 3.7 GiB for two intermediate arrays in testing. [Results](#results) explains what the flag removes.

The following commands install one benchmark at a time, check its inputs, then generate and score both methods. The last command in each block can take substantial GPU time and may incur judge fees.

### CoVEBench

[CoVEBench](https://github.com/NJU-LINK/CoVEBench) covers 626 edits of 416 source videos. Full setup downloads objective weights and the local `Qwen/Qwen3.5-122B-A10B` judge and installs vLLM. The judge weights alone take about **233 GiB**. Set `COVEBENCH_JUDGE_PATH` to reuse a local checkpoint and `COVEBENCH_TP` to set tensor parallelism. Setup with `--skip-vllm` installs only the objective scorer. The paired evaluation needs both scorers.

Set `COVEBENCH_SOURCE_MASK_ROOT` to include SRC when source masks are available. Each objective mean includes only eligible tasks and reports its count. The upstream DOVER++ scorer samples random crops, so its technical-quality score can vary on repeated evaluations of the same video. The generation seed does not control this sampling.

```bash
bash benchmarks/covebench/setup.sh
bash benchmarks/covebench/run.sh --dry-run
bash benchmarks/covebench/run.sh --run-tag full
```

### PhyCoVE

[PhyCoVE](https://github.com/Hammour-steak/PhyCoVE) defaults to 25 real edits. Export `OPENAI_API_KEY` with access to `gpt-6-astra` for the judge. Use `PHYCOVE_JUDGE_MODEL` to select another compatible judge and report that change with your results. For the 96-frame real clips, H3 exports 107 frames at 1344×768 and Code as Causality preserves the 96 source frames. The reports identify unavailable CF and mask IoU metrics. Pass `--split sim` for 508 simulated edits or `--split all` for all 533 to **both** setup and evaluation.

```bash
bash benchmarks/phycove/setup.sh --split real
bash benchmarks/phycove/run.sh --split real --dry-run
bash benchmarks/phycove/run.sh --split real --run-tag real
```

### Physics-IQ

The [original protocol](https://github.com/google-deepmind/physics-IQ-benchmark) requires all 198 views of 66 scenes and both test takes per view. It rejects `--limit`. Generation starts at the switch image and exports 120 frames. Setup uses the distribution build of OpenCV for H.264 and MP4V encoding. On Ubuntu 24.04 it can download and unpack the required packages under `work/` using APT and `dpkg-deb`.

```bash
bash benchmarks/physics_iq/setup.sh
bash benchmarks/physics_iq/run.sh --dry-run
bash benchmarks/physics_iq/run.sh --run-tag full
```

### VBVR-Pro-Bench

[VBVR-Pro](https://github.com/Video-Reason/VBVR-Pro-Bench) provides 250 in-domain and 250 out-of-domain samples. Choose `--split id` or `--split ood` for one half. The default is 124 frames at 1024×1024. For eight seconds, add `--target-frames 192`. The duration is fixed before generation and never read from the solution.

```bash
bash benchmarks/vbvr_pro/setup.sh
bash benchmarks/vbvr_pro/run.sh --dry-run
bash benchmarks/vbvr_pro/run.sh --run-tag full
```

To test generation and scoring on one GPU, run this shorter version after setup. Its resolution, frame count, step count and prompt mode differ from the benchmark defaults.

```bash
CUDA_VISIBLE_DEVICES=0 VCAP_RESOLUTION_MODE=640p bash benchmarks/vbvr_pro/run.sh \
  --limit 1 --target-frames 22 --h3-steps 3 --h3-prompt-mode raw --run-tag smoke
```

### VideoScience-Bench

[VideoScience](https://github.com/hao-ai-lab/VideoScience) scores 135 physics and 25 chemistry prompts on a 1–4 scale. Generation uses 124 frames at 1280×704. Export `OPENAI_API_KEY` for the default `gpt-5.4` judge. To use another supported judge, set `VIDEOSCIENCE_PROVIDER` to `gemini` or `anthropic`, `VIDEOSCIENCE_MODEL` to its model ID and the matching `GEMINI_API_KEY` or `ANTHROPIC_API_KEY`. Filter with `--split physics` or `--split chemistry`.

```bash
bash benchmarks/videoscience_bench/setup.sh
bash benchmarks/videoscience_bench/run.sh --dry-run
bash benchmarks/videoscience_bench/run.sh --run-tag full
```

### Sci-VBench

[Sci-VBench](https://github.com/Sci-VBench/Sci-VBench) uses 50 H3 steps, seed 20260803 and 362 frames at 1344×768. Setup installs the visual quality weights. For scoring, set `OPENAI_BASE_URL` and `OPENAI_API_KEY` for an OpenAI-compatible endpoint serving `Qwen3.5-397B-A17B-GPTQ-Int4`. The endpoint is separate from the generation workers. Overall averages PG, SCC, SC and VT after rescaling VT to `1 + 4 × VT`.

A single 362-frame rollout can take several hours on a 24 GiB GPU. The runner waits up to eight hours per ComfyUI job on Sci-VBench and 90 minutes elsewhere. Set `VCAP_COMFY_TIMEOUT_S` to change this limit in seconds.

```bash
bash benchmarks/sci_vbench/setup.sh --split testmini
bash benchmarks/sci_vbench/run.sh --split testmini --dry-run
bash benchmarks/sci_vbench/run.sh --split testmini --run-tag testmini
```

For the 1,253-case evaluation, replace `--split testmini` with `--split full` in all three commands and use `--run-tag full`. Keep the endpoint settings local to Sci-VBench so other judges use their intended providers.

<details>
<summary>Check the scoring formula on CPU with the released MiniMax H3 scores</summary>

The [released per-video scores](https://huggingface.co/datasets/Sci-VBench/Sci-VBench-Videos) give an Overall of **2.6757** on Testmini and **2.6120** on the full split. This check needs no generation or judge service.

```bash
bash benchmarks/sci_vbench/setup.sh --data-only --split testmini
bash benchmarks/sci_vbench/setup.sh --data-only --split full
scores=work/benchmarks/sci_vbench/released
work/venv/bin/hf download Sci-VBench/Sci-VBench-Videos judge_scores.jsonl vt_scores.jsonl \
  --repo-type dataset --revision 6c7f75e1e8de935828c866c09174ffd5b373271a --local-dir "$scores"
work/venv/bin/python -m benchmarks.sci_vbench.replay "$scores"
work/venv/bin/python -m benchmarks.sci_vbench.replay "$scores" \
  --rubrics work/benchmarks/sci_vbench/data/test.jsonl
```

</details>

### RoboJudge

Use the [Shared-50 generation tasks](https://github.com/Sphere-AI-Lab/RoboJudge) and the pinned local RoboJudge-9B checkpoint (about 35 GiB on disk). H3 runs 50 steps and exports 120 frames. The scorer reports PA and IA on a 1–5 scale. Use `--split pilot` for ten cases.

```bash
bash benchmarks/robojudge/setup.sh
bash benchmarks/robojudge/run.sh --dry-run
bash benchmarks/robojudge/run.sh --run-tag shared50
```

### RBench

The [Common Manipulation split](https://huggingface.co/datasets/DAGroup-PKU/RBench) uses 50 H3 steps and 120 frames. The wrapper uses [ReVidgen](https://github.com/DAGroup-PKU/ReVidgen) for preprocessing, the five-question rubric and aggregation. It calls `gpt-6.1-sol` through Codex for judging and reports scores on a 0–1 scale. This requires Codex even for existing videos. Set `RBENCH_JUDGE_MODEL` to select a different vision-capable Codex judge. Both methods record the selected judge in `selection.json`.

```bash
bash benchmarks/rbench/setup.sh
bash benchmarks/rbench/run.sh --dry-run
bash benchmarks/rbench/run.sh --run-tag manipulation
```

Both manipulation benchmarks default to `VCAP_RESOLUTION_MODE=640p`. Set `VCAP_RESOLUTION_MODE=native_768p` for a larger canvas or `VCAP_RESOLUTION_MODE=native` to use the original dimensions rounded down to the model’s 32-pixel grid. Apply the same setting when rescoring.

### PhyWorldBench

This [PhyWorldBench](https://github.com/ashwin-333/phy-world-bench) evaluation covers the 105 Anti-Physics prompts. It uses 124 frames at 1344×768 and evaluates eight sampled frames. Export `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY` and `AZURE_OPENAI_API_VERSION` for an Azure GPT-4o deployment. Set `AZURE_GPT4O_DEPLOYMENT` if its name differs from `gpt-4o`.

```bash
bash benchmarks/phyworldbench_antiphysics/setup.sh
bash benchmarks/phyworldbench_antiphysics/run.sh --dry-run
bash benchmarks/phyworldbench_antiphysics/run.sh --run-tag anti
```

## Score existing videos

Install the benchmark scorer, then pass two prediction directories. This skips generation. Use `<case>.mp4` for each case ID from the dry-run manifest or point to a previous run’s `results/` directory. Supply the same split and limit used to generate the files. Add `--dry-run` to check the resolved file paths in each evaluation’s `predictions.json` before scoring. Each case must point to separate files for the two methods.

```bash
bash benchmarks/vbvr_pro/setup.sh
bash benchmarks/vbvr_pro/run.sh --run-tag rescore \
  --h3-predictions "$PWD/predictions/h3" \
  --vcap-predictions "$PWD/predictions/vcap"
```

## Results

The paired report is `results/benchmarks/<benchmark>/<benchmark>_paired_<tag>.json`. It links to both evaluation directories under `upstream/`, which contain the input manifest, `selection.json`, native scorer outputs, `summary_metrics.json` and a `complete.json` marker after validation. A dry run stops after writing the manifest and selection.

Generated clips live in `work/runs/<run_label>/results/<case>/`. Look for `minimax_h3_final.mp4` and `video_cap_final.mp4`. Use the run labels in `selection.json` to locate the matching clips. Rerunning with the same tag replaces the paired report.

By default, the pipeline saves intermediate arrays for reuse. With `--discard-render-cache`, it removes `compiled_fields.npz` and `authored_pixels.npy` from newly completed edits after each batch. It keeps the videos, summaries, edit code, failed cases and any existing case directories. Check disk use after a small run before scaling up.

For Slurm, run `mkdir -p work/logs` from the repository root and submit the same script with `sbatch`. For example, `sbatch --gpus-per-node=4 benchmarks/vbvr_pro/run.sh --run-tag cluster` requests four GPUs. Adjust the resource requests to your cluster.
