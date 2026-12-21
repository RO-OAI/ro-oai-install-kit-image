"""Exercise the published image through Jupyter with the network disconnected."""

import json
import os
import shutil
import tempfile
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import nbformat
from nbclient import NotebookClient


def check_server():
    if os.getuid() == 0:
        raise RuntimeError("The notebook server must run as a regular user")
    for _ in range(90):
        try:
            with urlopen("http://127.0.0.1:8888/login", timeout=3) as response:
                if response.status == 200 and b"Jupyter" in response.read():
                    print("Jupyter login page is available", flush=True)
                    return
        except OSError:
            pass
        time.sleep(1)
    raise RuntimeError("Jupyter login page did not start")


def check_classroom():
    if any(shutil.which(exe) for exe in ("ssh", "sudo")):
        raise RuntimeError("The offline image should not ship an SSH client or sudo")
    if any(os.access(f"/opt/{name}", os.W_OK) for name in ("onia", "autoviz", "jupyter")):
        raise RuntimeError("The student must not be able to edit shared environments")
    with tempfile.TemporaryDirectory(dir=Path.cwd()) as temp:
        path = Path(temp) / "answer.csv"
        path.write_text("id,label\n1,0\n")
        if path.read_text().splitlines() != ["id,label", "1,0"]:
            raise RuntimeError("Cannot save answers in the workspace")

    endpoint = "http://127.0.0.1:8888/api/kernelspecs"
    try:
        with urlopen(endpoint, timeout=10):
            raise RuntimeError("Jupyter allowed anonymous access to the kernel API")
    except HTTPError as exc:
        if exc.code not in (401, 403):
            raise
    request = Request(endpoint, headers={"Authorization": "token " + os.environ["JUPYTER_TOKEN"]})
    with urlopen(request, timeout=10) as response:
        specs = json.load(response)["kernelspecs"]
    for name, prefix in (("python3", "/opt/onia"), ("autoviz", "/opt/autoviz")):
        if not specs[name]["spec"]["argv"][0].startswith(prefix + "/bin/"):
            raise RuntimeError(f"Unexpected server interpreter for {name}")
    print("Workspace, student permissions and authenticated Jupyter API passed", flush=True)


def check_kernel(name, prefix):
    test = nbformat.v4.new_notebook()
    test.cells.append(
        nbformat.v4.new_code_cell(f"import sys\nassert sys.prefix == {prefix!r}, sys.prefix")
    )
    NotebookClient(test, kernel_name=name, startup_timeout=90, timeout=90).execute()
    print(f"Kernel {name} runs in {prefix}", flush=True)


if __name__ == "__main__":
    check_server()
    check_classroom()
    check_kernel("python3", "/opt/onia")
    check_kernel("autoviz", "/opt/autoviz")
    notebook = nbformat.read(Path.home() / "test_imports.ipynb", as_version=4)
    NotebookClient(notebook, kernel_name="python3", startup_timeout=90, timeout=360).execute()
    print("Bundled notebook passed offline", flush=True)
