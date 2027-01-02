"""Image-only conditioning for RBench Common Manipulation and RoboJudge Shared-50."""

import hashlib
import json
import os
from pathlib import Path

from PIL import Image

from benchmarks import REPO_ROOT
from benchmarks.common.media import aligned_resolution

DEFAULT_RESOLUTION_MODE = "640p"
REVISIONS = {
    "rbench": (
        "DAGroup-PKU/RBench",
        "6bdccf349ff5a8f68302428351e94f34ecd62450",
        "prompts/common_manipulation_prompts.json",
    ),
    "robojudge": (
        "HuggingFriends/RoboJudge-Bench",
        "43399a4e50643d23c4d3f387be6a9925b71a0066",
        "shared50/shared50_tasks.json",
    ),
}


def rows_for(name, data=None, pilot=False, *, resolution_mode=None):
    data = Path(data or REPO_ROOT / "work/benchmarks" / name / "data").resolve()
    tasks = json.loads((data / REVISIONS[name][2]).read_text())
    if len(tasks) != 50:
        raise ValueError(f"{name} expected 50 tasks")
    mode = (resolution_mode or os.getenv("VCAP_RESOLUTION_MODE") or DEFAULT_RESOLUTION_MODE).strip().lower()
    rows = []
    for i, task in enumerate(tasks):
        rb = name == "rbench"
        uid = task["name" if rb else "item_id"]
        expected = f"common_manipulation_{i + 1:04d}" if rb else f"common50_{i:04d}"
        if uid != expected:
            raise ValueError(f"Expected {expected}, got {uid}")
        image = data / ("imgs/" + task["image_path"] if rb else task["init_frame"])
        digest = hashlib.sha256(image.read_bytes()).hexdigest()
        prompt = task["prompt" if rb else "instruction"]
        if not rb and (
            digest != task["init_frame_sha256"]
            or hashlib.sha256(prompt.encode()).hexdigest() != task["instruction_sha256"]
        ):
            raise ValueError(f"Hash mismatch for {uid}")
        with Image.open(image) as im:
            w, h = im.size
            im.verify()
        # Replications use the original image, including inputs taller than 720.
        scale = 1.0 if mode == "native" else 720 / min(w, h)
        width, height = aligned_resolution(round(w * scale), round(h * scale), mode=mode)
        instruction = (
            f'The first frame and this task define the intended video: "{prompt}". '
            "Correct the generated video to complete that action. Preserve the initial scene, "
            "camera, identities and all correct motion. Repair visible errors in grasp, contact, "
            "occlusion, object permanence, release and final position. Keep the original duration."
        )
        rows.append(
            {
                "case": f"{name}__{uid}",
                "task_id": uid,
                "video_id": uid,
                "benchmark": name,
                "suite_benchmark": name,
                "task_mode": "i2v",
                "track": "Embodied",
                "group": task["robotic manipulator" if rb else "embodiment"],
                "instruction": instruction,
                "vcap_edit_instruction": instruction,
                "gen_prompt": prompt if rb else task["generation_prompt"],
                "task_prompt": prompt,
                "cond_image_path": str(image),
                "input_sha256": digest,
                "width": width,
                "height": height,
                "target_frames": 120,
                "start_offset": 0,
            }
        )
    return rows[::5] if pilot else rows
