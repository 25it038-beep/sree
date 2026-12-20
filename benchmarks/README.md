# SREE Benchmarks (Real Local Measurements)

All measurements below were produced by running the compiled `sree.exe` release binary directly against the supplied `Neuro.gguf` model (`GLM4.7 Distill LFM2.5 1.2B`, architecture `lfm2`, `Q4_K`/`Q6_K`/`F32`, CPU-only, 8 threads).

## Distribution Size Budget

| Component | Measured Size |
|---|---:|
| `sree.exe` (release, stripped, thin LTO) | 632,320 bytes (~0.63 MB) |
| `Neuro.gguf` | 730,897,152 bytes (730.9 MB decimal) |
| PowerShell scripts & docs | < 0.05 MB |
| **Total complete distribution** | **~731.5 MB decimal** (< 1 GB target) |

## Inference Benchmark (`sree --benchmark`)

### Latest (Vulkan Compute — NVIDIA GeForce RTX 3050 6GB Laptop GPU)
- **Compute Backend**: Vulkan (`vulkan-1.dll`, zero extra runtime DLLs, auto-fallback to CPU)
- **Model Load Time**: 5,835.30 ms (includes one-shot 697 MiB VRAM upload)
- **KV + ShortConv Cache (ctx=4096)**: 96.2 MiB
- **Process RSS (loaded / active)**: 821.2 MiB / 823.5 MiB
- **Prompt Tokens**: 44
- **Generated Tokens**: 32
- **Prefill Time**: 1,278.49 ms
- **First-Token Latency**: **1,278.88 ms** (**19.5x faster** than baseline)
- **Decode Speed**: **33.53 tokens/sec** (**9.1x faster** than 3.69 tok/s baseline)
- **Sample Output**: `A linked list is a data structure where each element (called a node) contains a value and a reference to the next node in the sequence; it allows for`

### Previous (Single-`hsum` + 2-Row Tiled AVX2/FMA + Persistent Pool + 12 Threads)
- **Model Load Time**: 37.98 ms (zero-copy Windows memory-mapped load)
- **KV + ShortConv Cache (ctx=4096)**: 96.2 MiB
- **Process RSS (loaded, idle)**: 28.9 MiB
- **Process RSS (active inference)**: 725.3 MiB
- **Prompt Tokens**: 44
- **Generated Tokens**: 32
- **Prefill Time**: 1,457.85 ms
- **First-Token Latency**: 1,457.90 ms (**17.1x faster** than baseline)
- **Decode Speed**: **27.95 tokens/sec** (up from 3.69 tokens/sec — **7.6x faster**)
- **Sample Output**: `A linked list is a data structure where each element (called a node) contains a value and a reference to the next node in the sequence; it allows for`

### Previous (AVX2 + FMA SIMD + Persistent Pool, 8 Threads)
- **Model Load Time**: 56.72 ms (zero-copy Windows memory-mapped load)
- **KV + ShortConv Cache (ctx=2048)**: 48.2 MiB
- **Process RSS (loaded, idle)**: 28.4 MiB
- **Process RSS (active inference)**: 724.8 MiB
- **Prompt Tokens**: 39
- **Generated Tokens**: 32
- **Prefill Time**: 2,014.65 ms
- **First-Token Latency**: 2,014.74 ms
- **Decode Speed**: **21.45 tokens/sec** (up from 3.69 tokens/sec — **5.8x faster**)
- **Sample Output**: `A linked list is a data structure where each element (called a node) contains a value and a reference to the next node in the sequence; it allows for`

### Baseline (Initial Scalar + `std::thread::scope`)
- **Prefill Time (62 tokens)**: 24,908.92 ms
- **First-Token Latency**: 24,908.99 ms
- **Decode Speed**: 3.69 tokens/sec

To reproduce on your machine:

```powershell
.\target\release\sree.exe --benchmark
```
