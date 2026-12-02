# OmniANN

**OmniANN is a single-node approximate nearest neighbor search system that divides graph navigation between DRAM and NVMe SSD.** A sparse **Surface Graph (SUG)** covers every vector in memory; a denser **Supplemented Graph (SPG)** resides on SSD alongside stored vectors. SUG provides inexpensive global navigation, while fetched SPG pages supplement local connectivity.

This repository contains the C++ implementation, index builders, search wrappers, and recall utility. Start with the [1M-scale workflow](#quick-start) before building larger indexes.

## Core design

The design separates **coverage in memory** from **connectivity on SSD**:

| Component | Location | Role | Implementation |
| --- | --- | --- | --- |
| **SUG — Surface Graph** | DRAM | A low-degree graph over **all** vectors. Approximate 5-NN edges are mirrored and disconnected components repaired; average degree is data-dependent, typically around 9. | [Builder](src/build_SUG.cpp) |
| **Affine scalar quantization (SQ)** | DRAM | Compact codes score unseen candidates without SSD reads. Affine reconstruction and a variance adjustment put scores on the squared-distance scale used by candidate queues. | [uint8 SQ](include/sq4.h), [float SQ](include/sqf.h) |
| **Entry index** | DRAM | K-means centroids and representatives select query-specific starting vertices. | [Builder](tools/build_entry.cpp) |
| **SPG — Supplemented Graph** | SSD | A higher-degree graph, refined by iterative self-search and robust pruning, supplies additional neighbors near fetched records. Default maximum degree: 96. | [Refinement](tools/build_spg_search.cpp), [balancing](tools/boost_indegree.cpp) |
| **Packed pages** | SSD | Connectivity-based packing co-locates stored vectors, adjacency, and original IDs in 4 KiB pages. SUG, SQ, and SPG share page-order IDs. | [Packing](tools/pack_sectors.cpp), [format](include/colo_graph.h) |

```mermaid
flowchart LR
    Q[Query] --> E[Entry representatives]
    E --> M[SUG traversal + SQ scores in DRAM]
    M --> C[Candidate queues]
    C --> I[Batched asynchronous SSD reads]
    I --> P[SPG pages: vectors + neighbors]
    P --> C
    C --> R[Top-K results]
    M -. continues while reads are in flight .-> I
```

The [query engine](src/omniann_search.cpp) uses `io_uring` with `O_DIRECT`. It batches reads, merges targets on the same page, reuses a per-query page cache, and overlaps outstanding I/O with SUG expansion. A fetched page provides stored-vector scores and SPG neighbors; co-located records can be evaluated without another read.

For `record_bytes = vector_bytes + 8 + 4R`, each page holds `P = floor(4096 / record_bytes)` records. A page-order ID addresses `page = id / P` and `slot = id % P`. uint8 records retain the original vector bytes. **Float32 input is stored as fp16 on SSD**, with distances accumulated in float32; these are not distances to the original float32 values.

### Search policies

| Wrapper options | Queue configuration | Returned candidates |
| --- | --- | --- |
| `--L L` | `L1 = L2 = L`, SUG frontier `m = 8L` | Read candidates use stored-vector scores; **unread candidates may also enter the result using SQ scores** (`--colo-sq-results`). |
| `--L L --eps e` | `L1 = 100`, `L2 = 3200`, SUG frontier `m = L` | Read/resolved candidates only. Stops when the best unread score exceeds `(1+e)^2` times the current K-th resolved score (`--spg-stop-eps`). |

SQ-based stopping is a heuristic: measure recall against ground truth when choosing `L` and `eps`. The wrapper uses batch width 32 and no separate final reranking stage.

## Build requirements

- **Linux on x86-64**, NVMe storage/filesystem supporting `O_DIRECT`, and permission to use `io_uring`.
- **AVX-512 F/BW/VNNI and FMA**. Build on a CPU compatible with the runtime machine. Disabling `OMNIANN_NATIVE` still requires these instruction sets.
- **C++17**, OpenMP, CMake ≥ 3.16, and C++ headers/libraries for **Faiss, OpenBLAS, spdlog, fmt**. See [CMakeLists.txt](CMakeLists.txt). The I/O wrapper uses raw syscalls; liburing is not required.
- **Python 3, NumPy, Faiss Python bindings**, Bash, GNU coreutils, and GNU `/usr/bin/time`. Python Faiss alone does not replace the C++ headers and library.
- Default k-NN construction uses **Faiss GPU on GPU 0**; `--knn-cpu` selects CPU Faiss. Search does not require a GPU. Use the [official Faiss installation instructions](https://github.com/facebookresearch/faiss/blob/main/INSTALL.md) for your environment.

The renamed implementation was checked with GCC 9.5.0, CMake 4.2.1, and OpenMP on the evaluation server. macOS is not the supported runtime for the Linux SSD query path.

```bash
git clone https://github.com/RainDayDream/OmniANN.git
cd OmniANN
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 8
```

Executables appear in **`bin/`**, including `omniann_search`, `build_SUG`, and `build_spg_search`.

## Quick start

### 1. Prepare a 1M-vector dataset

Use a base, queries, and exact ground truth for **that same base and metric**. Headers/payloads are little-endian; neighbor IDs are zero-based original row IDs.

| File | Header | Payload |
| --- | --- | --- |
| `base.bin` | `uint32 n, uint32 d` | `n × d` row-major uint8 or float32 values |
| `query.bin` | `uint32 nq, uint32 d` | `nq × d` values, same dimension/type as base |
| `groundtruth.bin` | `uint32 nq, uint32 gk` | `nq × gk` uint32 neighbor IDs, ordered by the target metric; use `gk >= K` |

The standard wrappers build **squared-L2** indexes. `--dtype uint8` requires **128 dimensions**; `--dtype float` takes float32 input. Initial k-NN construction in the wrapper uses IVFPQ with 16 subquantizers, requiring a dimension divisible by 16 ([Faiss constraint](https://github.com/facebookresearch/faiss/blob/main/faiss/impl/ProductQuantizer.cpp)). The underlying float search/record format supports other dimensions. For smaller uint8 dimensions, `scripts/pad_u8.py` zero-pads base and queries to 128 dimensions, preserving L2 distances.

<details>
<summary>Example: convert standard SIFT1M fvecs/ivecs to float32 input</summary>

Obtain SIFT1M as described in the [official Faiss SIFT1M demo](https://github.com/facebookresearch/faiss/blob/main/demos/demo_sift1M.cpp). Put `sift_base.fvecs`, `sift_query.fvecs`, and `sift_groundtruth.ivecs` in `data/sift/`, then run:

```bash
python3 - <<'PY'
from pathlib import Path
import numpy as np

root = Path("data/sift")
for source, target, dtype in [
    ("sift_base.fvecs", "base.bin", "<f4"),
    ("sift_query.fvecs", "query.bin", "<f4"),
    ("sift_groundtruth.ivecs", "groundtruth.bin", "<u4"),
]:
    raw = np.fromfile(root / source, dtype="<i4")
    width = int(raw[0])
    rows = raw.reshape(-1, width + 1)
    assert np.all(rows[:, 0] == width)
    payload = np.ascontiguousarray(rows[:, 1:]).view(dtype)
    with (root / target).open("wb") as f:
        np.array(payload.shape, dtype="<u4").tofile(f)
        payload.tofile(f)
PY
```

This retains float32 SIFT; it does not create the separate uint8 USIFT input. If you truncate the base, recompute ground truth for the retained subset.

</details>

### 2. Build an index

From the repository root, with the converted files in `data/sift/`:

```bash
export OMP_NUM_THREADS=48
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

bash scripts/build_index.sh \
  --base data/sift/base.bin --dtype float \
  --out indexes/sift1m --threads 48 --knn-cpu
```

Use `--dtype uint8` for 128-d uint8 input; omit `--knn-cpu` when GPU Faiss is available. Keep data/indexes on the NVMe device being evaluated and set a thread count suitable for the machine.

```text
approximate 5-NN -> SUG
random initial graph -> SPG refinement -> in-degree balancing
SPG -> connectivity packing -> vector/graph pages
SQ codes + entry index + SUG -> shared page-order IDs
```

SPG defaults: `R=96`, `Lc=128`, candidate pool `C=512`, **two initial refinement rounds plus one additional round**. Each step writes `.log`, `.time`, and `.done` files. The same command resumes completed steps. **Use a fresh output directory when changing data or parameters**: completion markers do not validate configuration changes. Optional `--cleanup` removes intermediate SPG files after verification; keep them for an auditable first build.

| Final artifact | Purpose |
| --- | --- |
| `sug.graph` | SUG adjacency in page-order IDs |
| `spg.colo` | SSD pages: stored vectors, SPG adjacency, original IDs |
| `codes.sq5` / `codes.sqf` | DRAM SQ codes for uint8 / float |
| `entry.bin` | Entry representatives in page-order IDs |
| `layout.old2new`, `layout.new2old` | Construction permutations; the unread-SQ return policy also uses the ID map |
| `build.params` | Original base path/settings; search reads the base path here unless `--base` is supplied |

### 3. Search and evaluate

```bash
# Single-L policy: unread SQ candidates may enter the result.
bash scripts/search.sh \
  --index indexes/sift1m --query data/sift/query.bin \
  --gt data/sift/groundtruth.bin --dtype float \
  --L 200 --K 100 --threads 48 --out runs/sift1m_single

# Resolved-only policy: L now controls the SUG frontier.
bash scripts/search.sh \
  --index indexes/sift1m --query data/sift/query.bin \
  --gt data/sift/groundtruth.bin --dtype float \
  --L 800 --eps 0.02 --K 100 --threads 48 --out runs/sift1m_early

python3 scripts/recall.py data/sift/groundtruth.bin --K 100 \
  runs/sift1m_single runs/sift1m_early
python3 scripts/recall.py data/sift/groundtruth.bin --K 100 --summary \
  runs/sift1m_single runs/sift1m_early
```

Run directories contain `command.txt`, `search.log`, `stdout.txt`, `time.txt`, `result.bin`, and `latency.f32`. Results store a per-query int32 count followed by that many IDs; latency samples are headerless float32 microseconds. The utility computes **Recall@K = mean(|Result[:K] ∩ GT[:K]| / K)**, counting missing results as misses. Summary output adds QPS, latency percentiles, reads/query, and peak RSS.

Sweep `L` into separate directories for a recall–throughput curve. Fix data, GT, SSD, threads, policy, and memory budget when comparing systems; separate warmups and alternate implementations in the same time window. Record the Git revision/input hashes alongside commands. A fresh build need not reproduce an existing index's exact graph or QPS.

## Current results

### Paper evaluation

Existing paper measurements at **Recall@100 ≥ 0.99**, `K=100`, 48 search threads, measured warm-run medians, no interpolation. Hardware: dual Intel Xeon Platinum 8457C, approximately 503 GiB DRAM, Samsung PM9A3 NVMe SSD, Linux 6.8, `O_DIRECT`.

| Dataset | OmniANN QPS | Comparison system / QPS | QPS ratio | OmniANN peak RSS |
| --- | ---: | --- | ---: | ---: |
| USIFT100M | 5,821 | Starling / 4,113 | 1.42× | 11.9 GiB |
| USIFT1B | 2,833 | DiskANN / 1,184 | 2.39× | 116.7 GiB |
| DEEP100M | 5,587 | Starling / 3,746 | 1.49× | 13.5 GiB |
| SPACEV100M | 4,347 | OctopusANN / 2,569 | 1.69× | 12.1 GiB |
| GIST1M | 3,155 | DiskANN / 984 | 3.20× | 0.5 GiB |

These are **unconstrained-memory comparisons**, not common-DRAM-cap results. USIFT100M, DEEP100M, and SPACEV100M use their respective same-window comparisons; GIST uses its DiskANN window. Actual USIFT100M Recall@100 is 0.9906 for OmniANN and 0.9933 for Starling. Ratios compare measured configurations reaching the target, rather than identical recall values. Billion-scale baseline coverage differs from the 100M comparisons. These historical experiments were not rerun for the terminology migration; their datasets, indexes, baseline harnesses, and raw results are not bundled in this source repository.

### Implementation validation — 2026-12-02

Implementation [`b679796`](https://github.com/RainDayDream/OmniANN/commit/b679796389e88aca3b33221d9da8fe2e4ccd21ea) was compared with the preceding implementation on the evaluation server. All **15 build targets**, **33 byte-identical artifact/deterministic-result checks**, and **four wrapper execution checks** passed. Small construction fixtures covered uint8 and float input. Performance reused the same existing 1M indexes, all 10,000 queries per dataset, and original GT.

Each case used 48 threads, separate warmups, and three ABBA blocks: **six measured runs per implementation**, summarized by medians.

| Dataset / policy | Previous QPS | OmniANN QPS | QPS change | OmniANN Recall@100 |
| --- | ---: | ---: | ---: | ---: |
| USIFT1M / single-L (`L=200`) | 7,479.45 | 7,462.70 | −0.22% | 0.999567 |
| USIFT1M / early stop (`L=800`, `eps=0.02`) | 7,968.13 | 7,996.82 | +0.36% | 0.999742 |
| SIFT1M / single-L (`L=200`) | 7,404.67 | 7,429.42 | +0.33% | 0.999616 |
| SIFT1M / early stop (`L=800`, `eps=0.02`) | 8,474.58 | 8,445.95 | −0.34% | 0.999738 |

Recall differences were at most 0.000002; median reads/query were unchanged in all four cases. This supports performance parity for the tested rename, not a new optimization gain. Renamed 1B tools compiled, but new 1B construction or large-scale performance runs were outside this validation.

## Additional workflows

**Lower DRAM use (uint8).** Build PQ32/PQ16 sidecars and compressed SUG for an existing index, then remeasure recall under your memory budget:

```bash
bash scripts/build_lowmem.sh --index indexes/usift1m --k 5 --threads 48
bash scripts/search.sh \
  --index indexes/usift1m --query data/usift/query.bin \
  --gt data/usift/groundtruth.bin --dtype uint8 \
  --L 300 --lowmem pq32 --threads 48 --out runs/usift1m_pq32
```

**Billion-scale construction (uint8, 128-d).** [build_index_1b.sh](scripts/build_index_1b.sh) partitions the base into k-means shards with one-hop SUG halos, constructs SPG shard by shard, then packs the global layout. This is a large build. Its current random-start/two-round recipe differs from the historical paper index, which initialized shards from an earlier SPG and used one refinement round. The script alone does not reproduce that exact paper index.

**Inner product.** Float search exposes `--metric ip --ip-norm2 M2`, with `M2` the maximum squared base-vector norm, and requires 8-bit SQF. Default construction wrappers are L2 workflows; search flags alone do not produce a metric-matched IP index. Consult the [search implementation](src/omniann_search.cpp) and `KNN_METRIC` in [k-NN construction](tools/gpu_knn.py) for a separate IP workflow.

**Troubleshooting.** For `Illegal instruction`, check CPU features. For link errors, check C++ headers/libraries. For `io_uring_setup` or direct-read errors, check kernel/container permissions and filesystem support. Preserve failing commands/logs and use new output directories for new configurations.

## Repository map and license

```text
include/   Distance/SQ/PQ kernels, graph readers, compact adjacency, io_uring wrapper
src/       SUG builder and OmniANN query engine
tools/     SPG builders, sharding, balancing, packing, entry/SQ/PQ builders
scripts/   Build/search wrappers, uint8 padding, Recall@K and run-summary utility
```

Released under the [MIT License](LICENSE).
