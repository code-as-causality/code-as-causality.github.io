"""Install the 50 image/prompt pairs at their immutable dataset revisions."""

import concurrent.futures
import json
from pathlib import Path

from benchmarks import REPO_ROOT
from benchmarks.common.download import download
from benchmarks.embodied.tasks import REVISIONS, rows_for
from benchmarks.upstream import checkout


def setup(name, data_dir=None):
    repo = checkout(name, clone=True)
    source, rev, manifest = REVISIONS[name]
    data = Path(data_dir or REPO_ROOT / "work/benchmarks" / name / "data").resolve()
    hashes = json.loads(Path(__file__).with_name("sha256.json").read_text())[name]

    def fetch(path):
        url = f"https://huggingface.co/datasets/{source}/resolve/{rev}/{path}"
        download(url, data / path, sha256=hashes[path])

    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        list(pool.map(fetch, hashes))
    tasks = rows_for(name, data)
    if name == "robojudge":
        upstream = json.loads((repo / "data/benchmark/shared50_tasks.json").read_text())
        if json.loads((data / manifest).read_text()) != upstream:
            raise ValueError("Git and Hugging Face Shared-50 task definitions differ")
    return {"name": name, "revision": rev, "cases": len(tasks), "data": str(data)}
