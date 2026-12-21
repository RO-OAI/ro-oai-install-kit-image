"""Exercise the published image through Jupyter with the network disconnected."""

import os
import time
from pathlib import Path
from urllib.request import urlopen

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


def check_kernel(name, prefix):
    test = nbformat.v4.new_notebook()
    test.cells.append(
        nbformat.v4.new_code_cell(f"import sys\nassert sys.prefix == {prefix!r}, sys.prefix")
    )
    NotebookClient(test, kernel_name=name, startup_timeout=90, timeout=90).execute()
    print(f"Kernel {name} runs in {prefix}", flush=True)


if __name__ == "__main__":
    check_server()
    check_kernel("python3", "/opt/onia")
    check_kernel("autoviz", "/opt/autoviz")
    notebook = nbformat.read(Path.home() / "test_imports.ipynb", as_version=4)
    NotebookClient(notebook, kernel_name="python3", startup_timeout=90, timeout=360).execute()
    print("Bundled notebook passed offline", flush=True)
