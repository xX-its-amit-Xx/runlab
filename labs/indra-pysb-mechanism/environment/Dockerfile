# SPDX-License-Identifier: GPL-3.0-or-later
# Minimal runtime image for the RunLab 'indra-pysb-mechanism' lab.
# Build from the REPO ROOT, e.g.:
#   docker build -f labs/indra-pysb-mechanism/environment/Dockerfile -t runlab-indra-pysb-mechanism .
# or: runlab env indra-pysb-mechanism --build-docker
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
        perl \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY . /app

RUN python -m pip install --upgrade pip \
    && pip install -c requirements-lock.txt -e ".[indra-pysb]"

ENV RUNLAB_LABS_DIR=/app/labs
ENTRYPOINT ["runlab"]
CMD ["validate", "indra-pysb-mechanism"]
