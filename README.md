# OmniANN

KSG source implementation: a sparse in-memory KSG, scalar/PQ codes, and an
SSD-resident SSG with co-located vector and neighbor records.

## Requirements

- Linux x86-64 with AVX-512 (F, BW, VNNI), FMA, and io_uring support.
- GCC 9 or newer, CMake 3.16 or newer, and OpenMP.
- Faiss C++ libraries, OpenBLAS, spdlog, and fmt.
- Python 3, NumPy, and Faiss Python bindings for index construction.

## Build

```bash
cmake -S . -B build
cmake --build build --parallel 8
```

Binaries are written to `bin/`.

## Data and usage

Vector files: two uint32 values (`n`, `d`), followed by row-major uint8 or float32
values. Zero-pad uint8 dimensions to 128 with `scripts/pad_u8.py` when needed.
Float vectors in the SSD layout are stored as fp16. Ground truth files contain
uint32 query and neighbor counts followed by the uint32 neighbor IDs.

```bash
scripts/build_index.sh --base data/base.bin --dtype float --out index --threads 48
scripts/search.sh --index index --query data/query.bin --gt data/groundtruth.bin \
  --dtype float --L 200 --out run --threads 48
python3 scripts/recall.py data/groundtruth.bin run
```

Use `--knn-cpu` when building without a GPU. For sharded construction and optional
low-memory sidecars, see `scripts/build_index_1b.sh` and `scripts/build_lowmem.sh`.
The scripts document their arguments at the top of each file.

The recall helper computes hits divided by K; the search log's legacy recall
uses min(K, number returned), so use the helper for standard Recall@K.

## Contents

- `src/`: KSG construction and search.
- `include/`: graph, quantization, distance, and I/O implementation.
- `tools/`: SSG, layout, sidecar, and validation tools.
- `scripts/`: index construction, one search run, and input/result utilities.

This repository contains source and build/use instructions. Datasets, indexes,
experiment campaigns, result tables, and manuscript files are not included.

## License

MIT; see `LICENSE`.
