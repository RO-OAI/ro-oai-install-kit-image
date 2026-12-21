# syntax=docker/dockerfile:1
FROM ghcr.io/astral-sh/uv:0.14.0@sha256:63f073253f2826c7776cfd6072c08003422c4ada0ed87c7edc734ad2358f2c7f AS uv
FROM python:3.13-slim-trixie@sha256:608ead88b4be5e5f73e861b3fc7cc07076c9565a907051140a252e4d7be36534 AS base

ENV NB_USER=jovyan NB_UID=1000 NB_GID=100 HOME=/home/jovyan \
    LANG=C.UTF-8 LC_ALL=C.UTF-8 PYTHONDONTWRITEBYTECODE=1
# Classroom machines use preinstalled, audited tools even when offline.
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get upgrade -y --no-install-recommends \
    && apt-get install -y --no-install-recommends git openssh-client curl wget unzip zip sudo libgomp1 tini \
    && rm -rf /var/lib/apt/lists/* \
    && python -m pip uninstall -y pip && rm -rf /usr/local/lib/python*/ensurepip \
    && useradd --create-home --uid "$NB_UID" --gid "$NB_GID" --shell /bin/bash "$NB_USER" \
    && install -d -o "$NB_UID" -g "$NB_GID" "$HOME/work" \
    && echo "$NB_USER ALL=(ALL) NOPASSWD:ALL" > /etc/sudoers.d/$NB_USER \
    && chmod 0440 /etc/sudoers.d/$NB_USER
WORKDIR /home/jovyan

# fastText ships as source. Keep compilers and the resolver out of the notebook.
FROM base AS tools
RUN apt-get update && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_NO_PYTHON_DOWNLOADS=1 UV_SYSTEM_CERTS=true UV_CACHE_DIR=/tmp/uv-cache UV_LINK_MODE=copy UV_HTTP_TIMEOUT=150
COPY requirements-build.txt /tmp/
RUN --mount=type=cache,id=oai-uv-wheelhouse,target=/tmp/uv-cache uv venv --python /usr/local/bin/python /opt/onia \
    && uv pip install --python /opt/onia/bin/python --require-hashes -r /tmp/requirements-build.txt

FROM tools AS learning
# Upstream's archived release assumes ten training threads, passes copy=False
# for Python tuples, and builds for the host CPU. Keep the fixes reviewable.
ADD --checksum=sha256:eb03f2ef6340c6ac9e4398a30026f05471da99381b307aafe2f56e4cd26baaef \
    https://files.pythonhosted.org/packages/9f/3b/9a10b95eaf565358339162848863197c3f0a29b540ca22b2951df2d66a48/fasttext-0.9.3.tar.gz /tmp/fasttext.tar.gz
COPY fasttext-0.9.3.patch /tmp/
RUN --network=none /usr/local/bin/python -c "import tarfile; tarfile.open('/tmp/fasttext.tar.gz').extractall('/tmp', filter='data')" \
    && cd /tmp/fasttext-0.9.3 \
    && patch --batch --fuzz=0 -p1 < /tmp/fasttext-0.9.3.patch \
    && uv pip install --offline --python /opt/onia/bin/python --no-build-isolation --no-deps .
COPY requirements-onia.txt /tmp/
RUN --mount=type=cache,id=oai-uv-wheelhouse,target=/tmp/uv-cache uv pip install --python /opt/onia/bin/python \
        --require-hashes -r /tmp/requirements-onia.txt \
    && uv pip check --python /opt/onia/bin/python

# AutoViz requires XGBoost < 1.7. Build its own CPU library because the legacy
# wheel has CPython 3.9 tags. Use stdlib metadata for the optional Dask check.
FROM tools AS visualization
RUN apt-get update && apt-get install -y --no-install-recommends cmake \
    && rm -rf /var/lib/apt/lists/*
COPY requirements-autoviz-build.txt /tmp/
RUN --mount=type=cache,id=oai-uv-wheelhouse,target=/tmp/uv-cache uv venv --python /usr/local/bin/python /opt/autoviz \
    && uv pip install --python /opt/autoviz/bin/python --require-hashes -r /tmp/requirements-autoviz-build.txt
ADD --checksum=sha256:e1f5c91ba88cf8edb409d7fd2ca150dcd80b6f2115587d87365f0c10b2d4f009 \
    https://files.pythonhosted.org/packages/25/e0/f00261d3357eafbe7c657de718abd3c0f6613633a38d05350f63ee099cde/xgboost-1.6.2.tar.gz /tmp/xgboost.tar.gz
COPY xgboost-1.6.2.patch /tmp/
RUN --network=none /usr/local/bin/python -c "import tarfile; tarfile.open('/tmp/xgboost.tar.gz').extractall('/tmp', filter='data')" \
    && cd /tmp/xgboost-1.6.2 \
    && patch --batch --fuzz=0 -p1 < /tmp/xgboost-1.6.2.patch \
    && PYTHON_CPU_COUNT=2 CMAKE_POLICY_VERSION_MINIMUM=3.5 uv pip install --offline \
        --python /opt/autoviz/bin/python --no-build-isolation --no-deps .
COPY requirements-autoviz.txt /tmp/
RUN --mount=type=cache,id=oai-uv-wheelhouse,target=/tmp/uv-cache uv pip install --python /opt/autoviz/bin/python \
        --require-hashes -r /tmp/requirements-autoviz.txt \
    && uv pip check --python /opt/autoviz/bin/python

FROM tools AS server
COPY requirements-jupyter.txt /tmp/
RUN --mount=type=cache,id=oai-uv-wheelhouse,target=/tmp/uv-cache uv venv --python /usr/local/bin/python /opt/jupyter \
    && uv pip install --python /opt/jupyter/bin/python --require-hashes -r /tmp/requirements-jupyter.txt \
    && uv pip check --python /opt/jupyter/bin/python

FROM base AS kernels
COPY --from=server /opt/jupyter /opt/jupyter
COPY --from=learning /opt/onia /opt/onia
COPY --from=visualization /opt/autoviz /opt/autoviz
RUN HOME=/tmp/kernel-home IPYTHONDIR=/tmp/ipython /opt/onia/bin/python -m ipykernel install --prefix=/opt/jupyter --name python3 --display-name "Python 3 (ONIA)" \
    && HOME=/tmp/kernel-home IPYTHONDIR=/tmp/ipython /opt/autoviz/bin/python -m ipykernel install --prefix=/opt/jupyter --name autoviz --display-name "Python 3 (AutoViz)" \
    && install -d -o "$NB_UID" -g "$NB_GID" "$HOME/.cache" "$HOME/.ipython" "$HOME/.jupyter"
USER ${NB_UID}
ENV PATH="/opt/onia/bin:/opt/jupyter/bin:${PATH}" JUPYTER_PATH=/opt/jupyter/share/jupyter \
    OFFLINE_NLP_DIR="/home/${NB_USER}/offline_nlp_assets"
ENV NLTK_DATA="${OFFLINE_NLP_DIR}/nltk_data" \
    HF_HOME="${OFFLINE_NLP_DIR}/hf_home" \
    GENSIM_DATA_DIR="${OFFLINE_NLP_DIR}/gensim_data" \
    HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1

FROM base AS assets
USER ${NB_UID}
ENV OFFLINE_NLP_DIR="/home/${NB_USER}/offline_nlp_assets"
COPY --chown=${NB_UID}:${NB_GID} fetch_assets.py offline-assets.json /tmp/
RUN python /tmp/fetch_assets.py
COPY --chown=${NB_UID}:${NB_GID} loaders/text8.py ${OFFLINE_NLP_DIR}/gensim_data/text8/__init__.py
COPY --chown=${NB_UID}:${NB_GID} loaders/glove.py ${OFFLINE_NLP_DIR}/gensim_data/glove-wiki-gigaword-50/__init__.py

FROM kernels AS resources
COPY --from=assets --chown=${NB_UID}:${NB_GID} /home/${NB_USER}/offline_nlp_assets /home/${NB_USER}/offline_nlp_assets
COPY --chown=${NB_UID}:${NB_GID} prepare_nlp_offline.py check_kernels.py /tmp/
RUN --network=none OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python /tmp/prepare_nlp_offline.py
RUN --network=none OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python /tmp/check_kernels.py onia
RUN --network=none MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /opt/autoviz/bin/python /tmp/check_kernels.py autoviz

FROM kernels AS runner
COPY --from=resources --chown=${NB_UID}:${NB_GID} /home/${NB_USER}/offline_nlp_assets /home/${NB_USER}/offline_nlp_assets
COPY --chown=${NB_UID}:${NB_GID} test_imports.ipynb /home/${NB_USER}/test_imports.ipynb
EXPOSE 8888
HEALTHCHECK --interval=20s --timeout=5s --start-period=60s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8888/login', timeout=3).close()"]
ENTRYPOINT ["tini", "-g", "--"]
CMD ["/opt/jupyter/bin/jupyter-lab", "--ip=0.0.0.0", "--port=8888", "--no-browser", "--ServerApp.port_retries=0"]
