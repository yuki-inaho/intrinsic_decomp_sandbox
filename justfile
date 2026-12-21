# intrinsic-fu tasks. Run `just --list`.
set shell := ["bash", "-euo", "pipefail", "-c"]

lib := "src/intrinsic_fu/_lib/libintrinsicfu.so"

default:
    @just --list

# Build the Go core as a C shared library used by the Python package
build-go:
    mkdir -p src/intrinsic_fu/_lib
    cd go && CGO_ENABLED=1 go build -buildmode=c-shared -trimpath -o ../{{lib}} ./capi

# Install/refresh the uv environment (the hatch hook also builds the Go library)
sync:
    uv sync

# Go unit tests
test-go:
    cd go && go test ./...

# Python tests (rebuilds the Go library first)
test-py: build-go
    uv run pytest -q

# All tests
test: test-go test-py

# Lint and format checks (Python and Go)
lint:
    uv run ruff check .
    uv run ruff format --check .
    cd go && go vet ./... && test -z "$(gofmt -l .)"

# Download a few CGIntrinsics (CC BY 4.0) members by HTTP Range (needs access to www.cs.cornell.edu)
fetch-dataset select='\.png$' limit='8':
    uv run python scripts/fetch_dataset_samples.py --select '{{select}}' --limit {{limit}} --out tmp/cgintrinsics_samples
