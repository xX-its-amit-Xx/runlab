# SPDX-License-Identifier: GPL-3.0-or-later
# Minimal runtime image for the RunLab 'repressilator-stochastic' lab.
# Build from the REPO ROOT, e.g.:
#   docker build -f labs/repressilator-stochastic/environment/Dockerfile -t runlab-repressilator-stochastic .
# or: runlab env repressilator-stochastic --build-docker
FROM python:3.12-slim

WORKDIR /app
COPY . /app

RUN python -m pip install --upgrade pip \
    && pip install -c requirements-lock.txt -e ".[repressilator-stochastic]"

ENV RUNLAB_LABS_DIR=/app/labs
ENTRYPOINT ["runlab"]
CMD ["validate", "repressilator-stochastic"]
