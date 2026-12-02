# OmniANN

**OmniANN** is a memory-efficient, single-node hybrid DRAM–NVMe SSD approximate nearest neighbor (ANN) search framework for million- to billion-scale vector retrieval. By pairing a full-coverage, low-degree **Surface Graph (`SUG`)** and variance-adjusted **Affine Scalar Quantization (`SQ`)** in DRAM with a converged, connectivity-packed **Supplemented Graph (`SPG`)** on NVMe SSD, OmniANN performs zero-I/O global routing in memory and issues batched asynchronous SSD reads only near the answer region.

> **Terminology Note:** In the C++ source, CLI flags, and index artifacts, the paper's **Surface Graph (`SUG`)** maps to `SUG` (`build_SUG`, `sug.graph`) and **Supplemented Graph (`SPG`)** maps to `SPG` (`build_spg_search`, `spg.colo`).

---

## 1. Repository & Reproduction

### Repository Layout

```text
├── CMakeLists.txt       # C++17 / AVX-512 / OpenMP build rules (outputs to bin/)
├── include/             # 4 KiB packed layout reader, io_uring wrapper, affine SQ/PQ & AVX-512 kernels
├── src/
│   ├── build_SUG.cpp    # In-memory Surface Graph (SUG) construction & component bridging
│   └── omniann_search.cpp   # Hybrid SUG + SPG pipelined query engine & ablation modes
├── tools/               # SPG (SPG) refinement, 1B sharding, in-degree balancing, page packing & sidecars
└── scripts/             # build_index.sh, build_index_1b.sh, build_lowmem.sh, search.sh, recall.py, pad_u8.py
```

### Environment & Build

- **Hardware / OS**: x86-64 CPU with `AVX-512` (`F`, `BW`, `VNNI`) and `FMA`; Linux kernel $\ge 5.6$ (`io_uring`, `O_DIRECT`); NVMe SSD.
- **Software**: `GCC >= 9`, `CMake >= 3.16`, `OpenMP`, [Faiss](https://github.com/facebookresearch/faiss) (C++ & Python), `OpenBLAS`, `spdlog`, `fmt`, Python 3 + `numpy`.

```bash
cmake -S . -B build
cmake --build build --parallel 8
```

### Data Format

All binary inputs use little-endian headers:
- `base.bin` / `query.bin`: `[uint32 n][uint32 d]` followed by `n * d` row-major `uint8` (`d = 128`; use `python3 scripts/pad_u8.py in.bin out.bin` to zero-pad smaller dimensions) or `float32` (arbitrary `d`, stored as `fp16` on SSD).
- `groundtruth.bin`: `[uint32 nq][uint32 k]` followed by `nq * k` `uint32` exact neighbor IDs.

### Build & Search Workflow

```bash
# 1) Build index (1M–100M; add --knn-cpu without a GPU, --sq-bits 8|4 for float)
scripts/build_index.sh --base data/base.bin --dtype uint8 --out idx_dir --threads 48 --cleanup

# 1b) Billion-scale sharded build (20 k-means shards + 1-hop SUG halo, uint8 d=128)
scripts/build_index_1b.sh --base usift1b/base.bin --out idx_1b --shards 20 --threads 48 --cleanup

# 2a) Search — Single-knob unread-SQ mode (sets L and DRAM frontier m = 8L)
scripts/search.sh --index idx_dir --query data/query.bin --gt data/groundtruth.bin \
  --dtype uint8 --L 400 --K 100 --threads 48 --out run_L400

# 2b) Search — Early-stop resolved-only mode (no DRAM ID map; --L sets frontier m)
scripts/search.sh --index idx_dir --query data/query.bin --gt data/groundtruth.bin \
  --dtype uint8 --L 800 --eps 0.02 --K 100 --threads 48 --out run_eps002

# 3) Compute standard Recall@K = |Result[:K] ∩ GT[:K]| / K
python3 scripts/recall.py data/groundtruth.bin run_L400
```

Optional tight-DRAM sidecars (`uint8`) and ablations:
```bash
# Compressed k-capped SUG + PQ32/PQ16 sidecars
scripts/build_lowmem.sh --index idx_dir --k 5 --threads 48
scripts/search.sh --index idx_dir --query data/query.bin --gt data/groundtruth.bin \
  --dtype uint8 --L 300 --lowmem pq32 --out run_pq32

# Example ablations via --extra: "--colo-spg-off" (no SPG neighbors), "--mode sug_only" (DRAM only), "-B 16"
```

---

## 2. Core Design and Implementation

1. **Zero-I/O In-Memory Routing (`SUG` + Affine `SQ` + Entry Index)**
   - `SUG` mirrors an approximate 5-NN graph (~9 edges/node across all $N$ vectors) and bridges disconnected components so queries reach the answer region entirely in DRAM.
   - Per-dimension **Affine SQ** (5-bit for `uint8`, 8-bit/4-bit for `float32`) applies variance adjustment so quantized distance estimates align directly with exact squared distances in one unified candidate list without a separate re-ranking stage.
   - A compact $k$-means entry index (up to 16,384 centroids $\times$ 4 representatives) seeds `SUG` search close to the query.

2. **Converged Dense `SPG` & Unified 4 KiB Page Layout ($\pi$)**
   - On SSD, `SPG` builds a dense ($R = 96$), angularly diverse graph via Vamana-style iterative self-search and robust pruning ($\alpha = 1.2$) until convergence, followed by degree-preserving in-degree rebalancing for tail-node reachability. At 1B scale, sharded construction extends each $k$-means shard with a 1-hop `SUG` halo to stay within host DRAM.
   - Connectivity-greedy clustering packs $P = \lfloor 4096 / \text{rec\_bytes}\rfloor$ fixed-width records (stored vector + degree + $R$ neighbor IDs + 4 B original ID) per 4 KiB page. Global renumbering under page order $\pi$ maps every ID $u$ directly to page $\lfloor u/P\rfloor$ and slot $u \bmod P$, eliminating ID-map lookups in resolved-only mode.

3. **Dual-Parallelism `io_uring` Query Engine**
   - Because `SUG` ranks top unread candidates beforehand, the engine exploits two levels of parallelism per thread: (i) **batched SSD submission**, filtering through a per-query page cache and merging same-page targets before submitting up to $B = 32$ asynchronous `io_uring` `O_DIRECT` reads; and (ii) **SSD I/O $\parallel$ DRAM compute**, continuing top-$m$ `SUG` expansion in DRAM while pages are in flight.
   - Each completed 4 KiB page resolves the target's exact distance, evaluates $P - 1$ co-located records at zero extra I/O, and feeds gated `SPG` neighbors back into the candidate list until all top-$L$ entries are read or the adaptive early-stop threshold $\tilde{d}(q, u^*) > (1+\epsilon)^2 d_K$ fires.

---

## 3. Datasets and Key Results

Evaluated on a single Linux 6.8 server (`2 × Intel Xeon Platinum 8457C`, 503 GiB DRAM, `Samsung PM9A3 7.68 TB NVMe SSD`, 48 search threads, $K = 100$, `O_DIRECT`, median of warm runs). Summary at **Recall@100 $\ge$ 0.99**:

| Dataset | Scale / Dim / Type | OmniANN QPS | Speedup vs. Best Baseline | Mean / P99 Latency | 4 KiB Reads/Q | Peak RSS |
| :--- | :--- | ---: | :--- | ---: | ---: | ---: |
| **USIFT100M** | 100M / 128-d / uint8 | **5,821** | **1.42×** (Starling), **2.57×** (DiskANN) | 8.1 / 14.6 ms | 162 | 11.9 GiB |
| **USIFT1B** | 1B / 128-d / uint8 | **2,833** | **2.39×** (DiskANN), **3.4×** (PipeANN) | 16.7 / 31.8 ms | 272 (−69%) | 116.7 GiB |
| **DEEP100M** | 100M / 96-d / float32 | **5,587** | **1.49×** (Starling), **3.54×** (DiskANN) | 8.4 / 15.5 ms | 146 (−43%) | 13.5 GiB |
| **SPACEV100M** | 100M / 100→128-d / int8 | **4,347** | **1.69×** (OctopusANN), **4.37×** (DiskANN) | 10.8 / 20.1 ms | 221 (−36%) | 12.1 GiB |
| **GIST1M** | 1M / 960-d / float32 | **3,155** | **3.20×** (DiskANN) | 14.6 / 25.0 ms | 250 (−59%) | 0.5 GiB |
| **T2I10M** | 10M / 200→201-d / float32 | **2,619** | **1.81×** (Starling), **1.74×** (OctopusANN) | — | 359 (−46%) | 2.8 GiB |
| **Cohere-1M** | 1M / 768-d / float32 (IP) | **1,609** | **3.80×** (DiskANN) | — | 475 (−76%) | 1.1 GiB |

At billion scale (`USIFT1B`), `SUG`-halo sharded construction bounds peak build memory to **469 GiB** within host DRAM, whereas global-partitioning baselines (Starling, OctopusANN, Gorgeous) run out of memory at 489 GiB.

---

## 4. Related Work

- **DiskANN** *(NeurIPS'19)*: Pioneered SSD-backed Vamana graph search using in-memory PQ codes and dependent beam-search disk reads.
- **SPANN** *(NeurIPS'21)*: Keeps hierarchical centroids in DRAM and retrieves large variable-length inverted posting lists from SSD.
- **Starling** *(SIGMOD'24)*: Packs disk graph nodes into blocks with an in-memory sampled navigation graph to improve SSD page locality.
- **PipeANN** *(OSDI'25)*: Pipelines width-adaptive beam search over SSD to hide NVMe read latency across dependent hops.
- **OctopusANN** *(ICDE'26)*: Combines topology-aware SSD page packing with adaptive early termination over a sampled navigation graph.
- **Gorgeous** *(arXiv'25)*: Decouples an in-memory graph adjacency cache from on-disk vector and graph records for hybrid SSD retrieval.
- **PageANN** *(arXiv'25)*: Coarsens co-located vectors into page-level super-nodes to traverse a page-granular graph directly on SSD.
- **Qdrant / DistVS** *(2023–2026)*: Retain a full dense quantized graph in DRAM and access SSD solely to rescore raw vectors without on-disk graph supplementation.

---

## 5. Publication & License

- **Paper**: *OmniANN: Memory-Efficient Omni ANN Search Framework with Surface-Graph-Guided Adaptive Vector Retrieval* (**to be published**).
- **License**: Released under the [MIT License](LICENSE).
