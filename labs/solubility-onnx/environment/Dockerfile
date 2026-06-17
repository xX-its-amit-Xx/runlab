# SPDX-License-Identifier: GPL-3.0-or-later
# Minimal runtime image for the RunLab 'solubility-onnx' lab.
# Build from the REPO ROOT, e.g.:
#   docker build -f labs/solubility-onnx/environment/Dockerfile -t runlab-solubility-onnx .
# or: runlab env solubility-onnx --build-docker
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 libxrender1 libxext6 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY . /app

RUN python -m pip install --upgrade pip \
    && pip install -c requirements-lock.txt -e ".[solubility-onnx]"

ENV RUNLAB_LABS_DIR=/app/labs
ENTRYPOINT ["runlab"]
CMD ["validate", "solubility-onnx"]
