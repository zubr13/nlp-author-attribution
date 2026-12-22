# The locked environment of the experiments, on Linux x86_64 or arm64.
#
# Same install as CI (.github/workflows/ci.yml): requirements.lock with hashes,
# torch from the PyTorch CPU index (the same version; the lock's PyPI wheel is
# the CUDA build on Linux), and the dev tools. The project itself is not in
# the image: mount it, so caches and results are written to the host and run
# records see its git state.
#
#   docker build -t nlp-author-attribution .
#   docker run --rm -v "$PWD":/work nlp-author-attribution authorship experiment --config configs/experiment/main.yaml
#
# The committed results are computed here (docs/adr/0022). Also the way to run
# the project where the locked torch has no wheel (Intel Macs).
FROM python:3.11-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/* \
    && git config --system --add safe.directory /work

COPY requirements.lock requirements-dev.lock tools/lock_filter.py /tmp/env/
RUN python /tmp/env/lock_filter.py /tmp/env/requirements.lock --drop torch > /tmp/env/runtime.lock \
    && pip install --no-cache-dir --no-deps --require-hashes -r /tmp/env/runtime.lock \
    && pip install --no-cache-dir --no-deps torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir --no-deps --require-hashes -r /tmp/env/requirements-dev.lock \
    && rm -rf /tmp/env

# The `authorship` command, as an editable install of the mounted folder: only
# the packaging metadata is copied, and /work/authorship comes from the mount.
COPY pyproject.toml requirements.txt README.md LICENSE /work/
RUN mkdir /work/authorship && touch /work/authorship/__init__.py \
    && pip install --no-cache-dir --no-deps -e /work \
    && rm -rf /work/* /work/*.egg-info

ENV MPLBACKEND=Agg \
    PYTHONDONTWRITEBYTECODE=1
WORKDIR /work
