# Pramaan: one-command build + run. Reproducible: hash-locked deps, no network at run time.
# Pin the base image by digest on your machine with:  make pin-image   (rewrites the FROM line)
FROM python:3.13-slim@sha256:168d3a5d10f2152f8e8d77b6843ac82c22a846cfefeef7afdf9aa630404e82a7

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    PYTHONPATH=/app/src \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/mpl \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    CI=1

WORKDIR /app
# 1) dependencies first (cached layer); every wheel verified against its sha256
COPY requirements.lock .
RUN pip install --require-hashes --no-deps -r requirements.lock
# 2) code, config, sample evaluation data, tests
COPY pyproject.toml README.md SUBMISSION.md ./
COPY src ./src
COPY configs ./configs
COPY data ./data
COPY tests ./tests
COPY scripts/entrypoint.sh ./scripts/entrypoint.sh
RUN chmod +x scripts/entrypoint.sh

# default: run the invariant test suite, then value the sample universe end to end
ENTRYPOINT ["./scripts/entrypoint.sh"]
CMD ["all"]
