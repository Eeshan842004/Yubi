# One command: `make run` builds the pinned image and runs tests + the full pipeline (< 3 min).
IMAGE ?= pramaan:1.1.0
.PHONY: run docker-build install test local quick bench explain pin-image clean

run: docker-build
	mkdir -p out
	docker run --rm --network none -v "$(CURDIR)/out:/app/out" $(IMAGE) all

docker-build:
	docker build -t $(IMAGE) .

# --- without Docker (Python 3.12+; installs the hash-locked deps) ---
install:
	pip install --require-hashes --no-deps -r requirements.lock

local:
	PYTHONPATH=src python -m pytest -q && PYTHONPATH=src python -m pramaan run --out out

test:
	PYTHONPATH=src python -m pytest -q

quick:
	PYTHONPATH=src python -m pramaan run --out out --quick

bench:
	PYTHONPATH=src python -m pramaan bench --n 200000

explain:
	PYTHONPATH=src python -m pramaan explain $(ISIN) --out out

pin-image:
	./scripts/pin_base_image.sh

clean:
	rm -rf out .pytest_cache .hypothesis
