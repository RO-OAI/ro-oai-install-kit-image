# ONIA classroom image

Build for Linux x86-64 on a machine with internet access. Competitors can run
the bundled examples without downloading packages or model weights.

- Choose **Python 3 (ONIA)** for the exercises, including XGBoost 3.5,
  LightGBM, CatBoost, PyTorch and the offline NLP data.
- Choose **Python 3 (AutoViz)** for AutoViz. It needs XGBoost below 1.7 and
  its data quality report still calls a method removed in pandas 3. Save a
  data frame to a file in the workspace before changing kernels, since each
  kernel has its own memory.

The server uses JupyterLab 4 and Notebook 7. The image provides the libraries
in the lockfiles. It does not include classic Notebook 6, Conda or pip.
Add a missing library to the appropriate input file before preparing the
lab machines. Check every contest notebook in the image first, including any
that previously relied on the extra packages in the SciPy base image.

## Build and check

```sh
docker build --platform linux/amd64 --tag classroom:local .
cid=$(docker run --platform linux/amd64 --network=none --detach \
  --workdir /home/jovyan/work -e OMP_NUM_THREADS=1 \
  -e OPENBLAS_NUM_THREADS=1 -e MPLBACKEND=Agg classroom:local)
trap 'docker rm --force "$cid" >/dev/null' EXIT
docker exec -i "$cid" /opt/jupyter/bin/python - < verify_notebook.py
```

The build checks both kernels with small models and renders AutoViz charts.
The final check starts the server, connects to both registered kernels and
executes the notebook included in the image. Keep the Windows installer on
its current digest until the reviewed image is published and a clean Windows
VM has passed the installation and offline checks.

## Updating the locks

Use uv 0.14.0, matching the builder. Review the direct pins and the two
wheel URLs in `onia.in` first. Use the same CPU build family and Python ABI
for Torch and TorchVision. Regenerate the locks and review the diff.

```sh
for group in build onia autoviz-build autoviz jupyter
do
  uv --no-config pip compile "$group.in" --upgrade \
    --python-version 3.13 --python-platform x86_64-unknown-linux-gnu \
    --generate-hashes --no-strip-extras --no-header --no-annotate \
    -o "requirements-$group.txt"
done
```

The Dockerfile verifies the two source archives before applying local patches.

- fastText 0.9.3 uses the generic x86-64 target, initializes all matrix rows
  when training with fewer than ten threads and handles array conversion
  with NumPy 2. The offline checks train both a classifier and word vectors.
- The AutoViz kernel builds XGBoost 1.6.2 from source. Its optional Dask
  check uses the standard library instead of importing the retired
  `pkg_resources` module. Remove the patch and rebuild when AutoViz supports
  a current XGBoost release.

Review each entry in `offline-assets.json` against its publisher before
updating the digest. The local Gensim loaders use the verified data archives.
The DistilBERT check uses safetensors, local files and no remote model code.
Keep the final checks disconnected from the network.
