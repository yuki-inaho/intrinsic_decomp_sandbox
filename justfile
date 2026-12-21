# intrinsic-decomp tasks. Run `just --list`.
set shell := ["bash", "-euo", "pipefail", "-c"]

lib := "src/intrinsic_decomp/_lib/libintrinsicdecomp.so"

default:
    @just --list

# Build the Go core as a C shared library used by the Python package
build-go:
    mkdir -p src/intrinsic_decomp/_lib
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

# Benchmark: fu2019 backends (docs/benchmark.{json,md,png}) and every method (docs/benchmark_methods.{json,md})
bench: build-go
    uv run python benchmarks/bench.py --out docs
    uv run python benchmarks/bench_methods.py --out docs

# Go micro-benchmarks: 2D solve per kernel set, cache-blocking ablation, whole solver (docs/benchmark_go.txt)
bench-go:
    cd go && go test ./vfft ./methods/fu2019 -run XXX -bench . -benchtime 20x | tee ../docs/benchmark_go.txt

# Synthetic ground-truth evaluation (docs/synthetic_eval.json)
eval: build-go
    uv run python benchmarks/eval_synthetic.py --out docs/synthetic_eval.json

# Low-light evaluation of every method: stripe test, 12 synthetic scenes, CGIntrinsics (docs/lowlight_eval.json)
eval-lowlight: build-go
    uv run python benchmarks/eval_lowlight.py --out docs/lowlight_eval.json

# Regenerate and execute the demo notebook in place
notebook: build-go
    uv run python notebooks/build_notebook.py
    cd notebooks && uv run jupyter nbconvert --to notebook --execute --inplace intrinsic_decomp_demo.ipynb --ExecutePreprocessor.timeout=1800

# Render the executed notebook to docs/intrinsic_decomp_demo.pdf (xelatex + xeCJK)
pdf:
    cd notebooks && uv run jupyter nbconvert --to pdf --template-file latex/jp.tex.j2 --output-dir ../docs intrinsic_decomp_demo.ipynb
