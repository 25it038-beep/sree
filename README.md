# SREE – Ultra-Lightweight Local AI CLI

**Intelligence That Powers Possibility**  
*Developed by HS AI Solutions*  
Website: https://hs-ai-studio-4i7i-p38fbusgb-harshanseliyan28-1638s-projects.vercel.app/

SREE is a standalone, 100% local AI assistant for Windows PowerShell built from scratch in pure native Rust with **zero external AI runtime dependencies** — no Ollama, no llama.cpp, no Python, no Node.js, and no cloud APIs.

## Key Features

- **Independent Native Rust GGUF Engine**: Custom GGUF v2/v3 parser, zero-copy Windows memory-mapped weight loading (`CreateFileMappingW` / `MapViewOfFile`), fused `Q4_K` / `Q6_K` / `F32` dot-product kernels, multi-threaded `std::thread::scope` execution.
- **LFM2 Hybrid Architecture Support**: Implements the exact `lfm2` architecture used by `Neuro.gguf` (10 causal ShortConv blocks + 6 Grouped-Query Attention blocks with QK-RMSNorm, NeoX RoPE, SwiGLU FFN, tied embeddings).
- **Independent GPT-2 Byte-Level BPE Tokenizer**: Loads vocabulary, merges, and special tokens directly from GGUF metadata with UTF-8-safe streaming output.
- **Full Sampling Suite**: Temperature, Top-K, Top-P (nucleus), repetition penalty, frequency penalty, greedy mode, and stop-token detection.
- **Ultra-Lightweight Distribution**: Entire release including the 730.9 MB `Neuro.gguf` model fits well under **1 GB decimal**.
- **Security & Privacy First**: 100% offline after install, zero telemetry, local-only conversation persistence, pure-Rust SHA-256 integrity verification (`sree --verify`).

## Quick Install (Windows PowerShell)

```powershell
irm https://raw.githubusercontent.com/25it038-beep/sree/main/scripts/install.ps1 | iex
```

## CLI Commands

| Command | Description |
|---|---|
| `sree` | Launch interactive local AI session |
| `sree --help` | Show help and flags |
| `sree --version` | Show version |
| `sree --info` | Inspect GGUF model metadata |
| `sree --model` | Show model path and status |
| `sree --memory` | Show process and system RAM usage |
| `sree --benchmark` | Run real local inference benchmark |
| `sree --verify` | Compute/verify SHA-256 checksum |
| `sree --clear` | Clear terminal and saved history |
| `sree --prompt "text"` | Single-prompt streaming execution |
| `sree --search "query"` | Opt-in web search summarized locally |
| `sree --update` | Update executable safely via PowerShell |

Interactive commands inside `sree`: `exit`, `/search <query>`, `/clear`, `/resume`, `/info`, `/memory`, `/help`. Press `Ctrl+C` during generation to interrupt without closing the session.

## Building From Source

```powershell
cargo build --release
```

Place `Neuro.gguf` in the same folder as `target\release\sree.exe` (or in `./models/`), then run:

```powershell
.\target\release\sree.exe
```

## License

Apache License 2.0 — HS AI Solutions.
