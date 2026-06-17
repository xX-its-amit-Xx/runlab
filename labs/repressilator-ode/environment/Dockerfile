# SPDX-License-Identifier: GPL-3.0-or-later
# Minimal runtime image for the RunLab 'repressilator-ode' lab.
# Build from the REPO ROOT, e.g.:
#   docker build -f labs/repressilator-ode/environment/Dockerfile -t runlab-repressilator-ode .
# or: runlab env repressilator-ode --build-docker
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY . /app

RUN python -m pip install --upgrade pip \
    && pip install -c requirements-lock.txt -e ".[repressilator-ode]"

ENV RUNLAB_LABS_DIR=/app/labs
ENTRYPOINT ["runlab"]
CMD ["validate", "repressilator-ode"]
