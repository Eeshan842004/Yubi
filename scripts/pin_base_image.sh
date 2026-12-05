#!/bin/sh
# Rewrites the Dockerfile FROM line to an immutable digest (run once on a machine with Docker Hub access).
set -e
docker pull python:3.13-slim >/dev/null
DIGEST=$(docker inspect --format '{{index .RepoDigests 0}}' python:3.13-slim)
sed -i.bak "s|^FROM python:3.13-slim.*|FROM ${DIGEST}|" Dockerfile && rm -f Dockerfile.bak
echo "pinned: ${DIGEST}"
