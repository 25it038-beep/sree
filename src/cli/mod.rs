//! Windows PowerShell-native CLI interface for SREE Local AI.

use std::env;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::config::{clear_history, load_history, save_history, ChatMessage, Config, APP_NAME, APP_VERSION, DEVELOPER, STUDIO_URL};
use crate::gguf::GgufFile;
use crate::inference::{format_chat_prompt, generate_stream, Lfm2Model};
use crate::memory::{format_bytes, query_memory_stats, sha256_file};
use crate::sampling::{Sampler, SamplingParams};
use crate::search::{format_results_for_prompt, should_auto_search, web_search, SearchResult};

/// Global cancellation flag toggled by Ctrl+C during active generation.
static CANCEL_FLAG: AtomicBool = AtomicBool::new(false);
static GENERATING: AtomicBool = AtomicBool::new(false);

#[cfg(windows)]
extern "system" fn console_ctrl_handler(ctrl_type: u32) -> i32 {
    // CTRL_C_EVENT = 0, CTRL_BREAK_EVENT = 1
    if ctrl_type == 0 || ctrl_type == 1 {
        if GENERATING.load(Ordering::Relaxed) {
            CANCEL_FLAG.store(true, Ordering::Relaxed);
            return 1; // handled: stop current generation, return to prompt
        }
    }
    0
}

pub fn install_ctrl_c_handler() {
    #[cfg(windows)]
    unsafe {
        extern "system" {
            fn SetConsoleCtrlHandler(
                handler: Option<extern "system" fn(u32) -> i32>,
                add: i32,
            ) -> i32;
            fn GetStdHandle(n_std_handle: u32) -> isize;
            fn GetConsoleMode(h_console_handle: isize, lp_mode: *mut u32) -> i32;
            fn SetConsoleMode(h_console_handle: isize, dw_mode: u32) -> i32;
        }
        SetConsoleCtrlHandler(Some(console_ctrl_handler), 1);

        // Enable ANSI/VT100 escape sequences in PowerShell 5.1 & Windows Terminal
        const STD_OUTPUT_HANDLE: u32 = 0xffff_fff5; // -11i32 as u32
        const ENABLE_VIRTUAL_TERMINAL_PROCESSING: u32 = 0x0004;
        let h = GetStdHandle(STD_OUTPUT_HANDLE);
        if h != 0 && h != -1 {
            let mut mode: u32 = 0;
            if GetConsoleMode(h, &mut mode) != 0 {
                SetConsoleMode(h, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING);
            }
        }
    }
}

const C_RESET: &str = "\x1b[0m";
const C_BOLD: &str = "\x1b[1m";
const C_DIM: &str = "\x1b[2m";
const C_CYAN: &str = "\x1b[38;5;45m";
const C_BLUE: &str = "\x1b[38;5;75m";
const C_GREEN: &str = "\x1b[38;5;84m";
const C_YELLOW: &str = "\x1b[38;5;221m";
const C_RED: &str = "\x1b[38;5;203m";
const C_BORDER: &str = "\x1b[38;5;240m";

fn print_banner(model_loaded: bool, mem_note: Option<&str>, runtime_label: &str, animate: bool) {
    let mut out = io::stdout();
    println!();
    let logo_lines = [
        "  \u{2588}\u{2588}\u{2588}\u{2588}\u{2588}\u{2588}\u{2588}\u{2557}\u{2588}\u{2588}\u{2588}\u{2588}\u{2588}\u{2588}\u{2557} \u{2588}\u{2588}\u{2588}\u{2588}\u{2588}\u{2588}\u{2588}\u{2557}\u{2588}\u{2588}\u{2588}\u{2588}\u{2588}\u{2588}\u{2588}\u{2557}",
        "  \u{2588}\u{2588}\u{2554}\u{2550}\u{2550}\u{2550}\u{2550}\u{255d}\u{2588}\u{2588}\u{2554}\u{2550}\u{2550}\u{2588}\u{2588}\u{2557}\u{2588}\u{2588}\u{2554}\u{2550}\u{2550}\u{2550}\u{2550}\u{255d}\u{2588}\u{2588}\u{2554}\u{2550}\u{2550}\u{2550}\u{2550}\u{255d}",
        "  \u{2588}\u{2588}\u{2588}\u{2588}\u{2588}\u{2588}\u{2588}\u{2557}\u{2588}\u{2588}\u{2588}\u{2588}\u{2588}\u{2588}\u{2554}\u{255d}\u{2588}\u{2588}\u{2588}\u{2588}\u{2588}\u{2557}  \u{2588}\u{2588}\u{2588}\u{2588}\u{2588}\u{2557}",
        "  \u{255a}\u{2550}\u{2550}\u{2550}\u{2550}\u{2588}\u{2588}\u{2551}\u{2588}\u{2588}\u{2554}\u{2550}\u{2550}\u{2588}\u{2588}\u{2557}\u{2588}\u{2588}\u{2554}\u{2550}\u{2550}\u{255d}  \u{2588}\u{2588}\u{2554}\u{2550}\u{2550}\u{255d}",
        "  \u{2588}\u{2588}\u{2588}\u{2588}\u{2588}\u{2588}\u{2588}\u{2551}\u{2588}\u{2588}\u{2551}  \u{2588}\u{2588}\u{2551}\u{2588}\u{2588}\u{2588}\u{2588}\u{2588}\u{2588}\u{2588}\u{2557}\u{2588}\u{2588}\u{2588}\u{2588}\u{2588}\u{2588}\u{2588}\u{2557}",
        "  \u{255a}\u{2550}\u{2550}\u{2550}\u{2550}\u{2550}\u{2550}\u{255d}\u{255a}\u{2550}\u{255d}  \u{255a}\u{2550}\u{255d}\u{255a}\u{2550}\u{2550}\u{2550}\u{2550}\u{2550}\u{2550}\u{255d}\u{255a}\u{2550}\u{2550}\u{2550}\u{2550}\u{2550}\u{2550}\u{255d}",
    ];
    if animate {
        // Glitch-title-settle animation: scrambled ASCII glyphs rapidly lock left-to-right into SREE
        const GLYPHS: &[char] = &['#', '%', '@', '&', '*', '$', '/', '\\', '?', '!', '\u{2591}', '\u{2592}', '\u{2593}'];
        let max_len = logo_lines.iter().map(|l| l.chars().count()).max().unwrap_or(0);
        let frames = 10usize;
        let mut seed = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0x5eed_1234);

        let mut next_u64 = || -> u64 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };

        for f in 0..=frames {
            if f > 0 {
                // Move cursor back up to top of the 6-line logo block
                print!("\x1b[{}A", logo_lines.len());
            }
            let settled_cols = (max_len * f) / frames;
            let color = if f == frames {
                C_CYAN
            } else if f % 2 == 0 {
                C_BLUE
            } else {
                C_GREEN
            };
            for line in &logo_lines {
                let mut rendered = String::with_capacity(line.len() + 16);
                for (ci, ch) in line.chars().enumerate() {
                    if ch == ' ' || f == frames || ci < settled_cols {
                        rendered.push(ch);
                    } else if ci < settled_cols + 10 {
                        let g = GLYPHS[(next_u64() as usize) % GLYPHS.len()];
                        rendered.push(g);
                    } else {
                        rendered.push('\u{2591}');
                    }
                }
                println!("{}{}{}{}", C_BOLD, color, rendered, C_RESET);
            }
            let _ = out.flush();
            if f < frames {
                thread::sleep(Duration::from_millis(38));
            }
        }
    } else {
        for line in logo_lines {
            println!("{}{}{}{}", C_BOLD, C_CYAN, line, C_RESET);
        }
    }

    println!();
    println!("  {}{}SREE LOCAL AI v{}{}  {}·{}  {}Intelligence That Powers Possibility{}", C_BOLD, C_BLUE, APP_VERSION, C_RESET, C_DIM, C_RESET, C_DIM, C_RESET);
    println!("  {}Developed by {}{}{}", C_DIM, C_RESET, DEVELOPER, C_RESET);
    println!("  {}{}{}", C_BLUE, STUDIO_URL, C_RESET);
    println!();

    // Framed ASCII chat-transcript card (pure terminal UI, inspired by group-chat-transcript)
    let status_dot = if model_loaded {
        format!("{}● Ready{}", C_GREEN, C_RESET)
    } else {
        format!("{}● Unavailable{}", C_RED, C_RESET)
    };
    let bar = "\u{2500}".repeat(62);
    println!("  {}\u{256d}{}\u{256e}{}", C_BORDER, bar, C_RESET);
    println!(
        "  {}\u{2502}{}  {}Model{}: {}   {}Runtime{}: {}   {}Net{}: Offline",
        C_BORDER, C_RESET, C_BOLD, C_RESET, if model_loaded { format!("{}Loaded{}", C_GREEN, C_RESET) } else { format!("{}Missing{}", C_RED, C_RESET) },
        C_BOLD, C_RESET, runtime_label, C_BOLD, C_RESET
    );
    if let Some(note) = mem_note {
        println!(
            "  {}\u{2502}{}  {}Status{}: {}   {}·{}  {}{}{}",
            C_BORDER, C_RESET, C_BOLD, C_RESET, status_dot, C_DIM, C_RESET, C_DIM, note, C_RESET
        );
    } else {
        println!(
            "  {}\u{2502}{}  {}Status{}: {}",
            C_BORDER, C_RESET, C_BOLD, C_RESET, status_dot
        );
    }
    println!("  {}\u{251c}{}\u{2524}{}", C_BORDER, bar, C_RESET);

    if animate && model_loaded {
        let frames = [
            "  \u{2502}  [user]  > initializing local engine.   ",
            "  \u{2502}  [user]  > initializing local engine..  ",
            "  \u{2502}  [user]  > initializing local engine... ",
            "  \u{2502}  [sree]  > local chat transcript ready. ",
        ];
        for (idx, frame) in frames.iter().enumerate() {
            if idx > 0 {
                print!("\r");
            }
            let color = if idx == frames.len() - 1 { C_GREEN } else { C_CYAN };
            print!("{}{}{}", color, frame, C_RESET);
            let _ = out.flush();
            thread::sleep(Duration::from_millis(85));
        }
        println!();
    } else {
        println!(
            "  {}\u{2502}{}  {}[sree]{}  > local chat transcript ready.",
            C_BORDER, C_RESET, C_GREEN, C_RESET
        );
    }
    println!(
        "  {}\u{2502}{}  {}[hint]{}  > type {}/search <q>{}, {}/clear{}, {}/resume{}, {}exit{}, or {}Ctrl+C{}",
        C_BORDER, C_RESET, C_DIM, C_RESET, C_YELLOW, C_RESET, C_YELLOW, C_RESET, C_YELLOW, C_RESET, C_YELLOW, C_RESET, C_YELLOW, C_RESET
    );
    println!("  {}\u{2570}{}\u{256f}{}", C_BORDER, bar, C_RESET);
    println!();
}

pub fn print_help() {
    println!("{} v{} - Standalone Local AI CLI (Developed by {})", APP_NAME, APP_VERSION, DEVELOPER);
    println!("Intelligence That Powers Possibility");
    println!("Website: {}", STUDIO_URL);
    println!();
    println!("USAGE:");
    println!("  sree [OPTIONS]");
    println!();
    println!("COMMANDS & OPTIONS:");
    println!("  (no args)              Launch interactive local AI session");
    println!("  --help, -h             Show this help message");
    println!("  --version, -v          Show SREE version");
    println!("  --info                 Show detailed GGUF model information");
    println!("  --model                Display model file status and path");
    println!("  --memory               Show current process and system RAM usage");
    println!("  --benchmark            Run a real local inference benchmark");
    println!("  --clear                Clear terminal screen and saved conversation history");
    println!("  --prompt \"text\"        Run single-prompt generation and exit");
    println!("  --search \"query\"       Run live web search (opt-in) and summarize locally");
    println!("  --verify               Compute and verify SHA-256 checksum of the model");
    println!("  --update               Check and install SREE updates via PowerShell updater");
    println!();
    println!("GENERATION FLAGS:");
    println!("  --model-path <path>    Override path to GGUF model file");
    println!("  --ctx <tokens>         Context window length (default: 4096)");
    println!("  --max-tokens <n>       Max tokens per turn; 0 = unlimited (default: 0)");
    println!("  --temp <float>         Sampling temperature; 0 = greedy (default: 0.7)");
    println!("  --top-k <n>            Top-K sampling limit (default: 40)");
    println!("  --top-p <float>        Top-P nucleus probability (default: 0.9)");
    println!("  --repeat-penalty <f>   Repetition penalty (default: 1.1)");
    println!("  --threads <n>          CPU worker threads (default: auto, up to 8)");
    println!();
    println!("INTERACTIVE COMMANDS:");
    println!("  exit, quit             Close interactive session");
    println!("  /search <query>        Web search summarized locally (or /search on|off)");
    println!("  /clear                 Clear current conversation history and KV cache");
    println!("  /resume                Restore saved local conversation history");
    println!("  /info                  Show loaded model specs");
    println!("  /memory                Show RAM consumption");
    println!("  /help                  Show interactive commands");
}

fn clear_screen() {
    print!("\x1b[2J\x1b[1;1H");
    let _ = io::stdout().flush();
}

enum Action {
    Interactive,
    Help,
    Version,
    Info,
    ModelStatus,
    Memory,
    Benchmark,
    Clear,
    Verify,
    Update,
    Prompt(String),
    Search(String),
}

struct ParsedArgs {
    action: Action,
    model_override: Option<PathBuf>,
    ctx: Option<usize>,
    max_tokens: Option<usize>,
    temp: Option<f32>,
    top_k: Option<usize>,
    top_p: Option<f32>,
    repeat_penalty: Option<f32>,
    threads: Option<usize>,
}

fn parse_args() -> Result<ParsedArgs, String> {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut parsed = ParsedArgs {
        action: Action::Interactive,
        model_override: None,
        ctx: None,
        max_tokens: None,
        temp: None,
        top_k: None,
        top_p: None,
        repeat_penalty: None,
        threads: None,
    };

    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "--help" | "-h" => parsed.action = Action::Help,
            "--version" | "-v" => parsed.action = Action::Version,
            "--info" => parsed.action = Action::Info,
            "--model" => parsed.action = Action::ModelStatus,
            "--memory" => parsed.action = Action::Memory,
            "--benchmark" => parsed.action = Action::Benchmark,
            "--clear" => parsed.action = Action::Clear,
            "--verify" => parsed.action = Action::Verify,
            "--update" => parsed.action = Action::Update,
            "--prompt" | "-p" => {
                i += 1;
                if i >= args.len() {
                    return Err("Missing text after --prompt".to_string());
                }
                parsed.action = Action::Prompt(args[i].clone());
            }
            "--search" | "-s" => {
                i += 1;
                if i >= args.len() {
                    return Err("Missing query after --search".to_string());
                }
                parsed.action = Action::Search(args[i].clone());
            }
            "--model-path" => {
                i += 1;
                if i >= args.len() {
                    return Err("Missing path after --model-path".to_string());
                }
                parsed.model_override = Some(PathBuf::from(&args[i]));
            }
            "--ctx" => {
                i += 1;
                parsed.ctx = Some(
                    args.get(i)
                        .ok_or("Missing value after --ctx")?
                        .parse::<usize>()
                        .map_err(|_| "Invalid integer for --ctx")?,
                );
            }
            "--max-tokens" => {
                i += 1;
                parsed.max_tokens = Some(
                    args.get(i)
                        .ok_or("Missing value after --max-tokens")?
                        .parse::<usize>()
                        .map_err(|_| "Invalid integer for --max-tokens")?,
                );
            }
            "--temp" => {
                i += 1;
                parsed.temp = Some(
                    args.get(i)
                        .ok_or("Missing value after --temp")?
                        .parse::<f32>()
                        .map_err(|_| "Invalid float for --temp")?,
                );
            }
            "--top-k" => {
                i += 1;
                parsed.top_k = Some(
                    args.get(i)
                        .ok_or("Missing value after --top-k")?
                        .parse::<usize>()
                        .map_err(|_| "Invalid integer for --top-k")?,
                );
            }
            "--top-p" => {
                i += 1;
                parsed.top_p = Some(
                    args.get(i)
                        .ok_or("Missing value after --top-p")?
                        .parse::<f32>()
                        .map_err(|_| "Invalid float for --top-p")?,
                );
            }
            "--repeat-penalty" => {
                i += 1;
                parsed.repeat_penalty = Some(
                    args.get(i)
                        .ok_or("Missing value after --repeat-penalty")?
                        .parse::<f32>()
                        .map_err(|_| "Invalid float for --repeat-penalty")?,
                );
            }
            "--threads" => {
                i += 1;
                parsed.threads = Some(
                    args.get(i)
                        .ok_or("Missing value after --threads")?
                        .parse::<usize>()
                        .map_err(|_| "Invalid integer for --threads")?,
                );
            }
            other => {
                return Err(format!("Unknown argument '{}'. Run 'sree --help' for usage.", other));
            }
        }
        i += 1;
    }

    Ok(parsed)
}

pub fn run() -> i32 {
    install_ctrl_c_handler();

    let parsed = match parse_args() {
        Ok(p) => p,
        Err(e) => {
            eprintln!("Error: {}", e);
            return 1;
        }
    };

    let mut cfg = Config::load();
    if let Some(v) = parsed.ctx {
        cfg.context_length = v.clamp(128, 32768);
    }
    if let Some(v) = parsed.max_tokens {
        cfg.max_tokens = v; // 0 = unlimited
    }
    if let Some(v) = parsed.temp {
        cfg.temperature = v.clamp(0.0, 2.0);
    }
    if let Some(v) = parsed.top_k {
        cfg.top_k = v;
    }
    if let Some(v) = parsed.top_p {
        cfg.top_p = v.clamp(0.01, 1.0);
    }
    if let Some(v) = parsed.repeat_penalty {
        cfg.repeat_penalty = v.clamp(1.0, 2.0);
    }
    if let Some(v) = parsed.threads {
        cfg.threads = v.clamp(1, 64);
    }

    match parsed.action {
        Action::Help => {
            print_help();
            0
        }
        Action::Version => {
            println!("{} {} (Developed by {})", APP_NAME, APP_VERSION, DEVELOPER);
            println!("{}", STUDIO_URL);
            0
        }
        Action::Clear => {
            clear_screen();
            let _ = clear_history();
            println!("Terminal and saved conversation history cleared.");
            0
        }
        Action::Memory => {
            let stats = query_memory_stats();
            println!("SREE Memory Report");
            println!("  Process RSS      : {}", format_bytes(stats.process_rss_bytes));
            println!("  System RAM Total : {}", format_bytes(stats.total_system_bytes));
            println!("  System RAM Free  : {}", format_bytes(stats.avail_system_bytes));
            if let Some(p) = cfg.resolve_model_path(parsed.model_override.as_deref()) {
                if let Ok(meta) = std::fs::metadata(&p) {
                    println!("  Model File Size  : {} (on disk; memory-mapped on demand)", format_bytes(meta.len()));
                }
            }
            0
        }
        Action::ModelStatus => {
            match cfg.resolve_model_path(parsed.model_override.as_deref()) {
                Some(path) if path.is_file() => {
                    let size = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
                    println!("Model Status : Found");
                    println!("Model Path   : {}", path.display());
                    println!("File Size    : {} ({:.1} MB decimal)", format_bytes(size), size as f64 / 1_000_000.0);
                    println!("SHA-256 Pin  : {}", cfg.model_sha256.as_deref().unwrap_or("(not configured)"));
                    0
                }
                _ => {
                    eprintln!("Model Status : Missing");
                    eprintln!("Place Neuro.gguf next to sree.exe, in ./models/, or in {}\\models\\", Config::config_dir().display());
                    1
                }
            }
        }
        Action::Verify => {
            let Some(path) = cfg.resolve_model_path(parsed.model_override.as_deref()) else {
                eprintln!("Error: Model file not found. Use --model-path <path> or place Neuro.gguf in the current directory.");
                return 1;
            };
            println!("Computing SHA-256 for {} ...", path.display());
            let t0 = Instant::now();
            match sha256_file(&path) {
                Ok(hash) => {
                    println!("SHA-256 : {}", hash);
                    println!("Elapsed : {:.2}s", t0.elapsed().as_secs_f64());
                    if let Some(ref expected) = cfg.model_sha256 {
                        if hash.eq_ignore_ascii_case(expected) {
                            println!("Status  : VERIFIED (matches configured checksum)");
                            0
                        } else {
                            eprintln!("Status  : MISMATCH (expected {})", expected);
                            1
                        }
                    } else {
                        println!("Status  : Computed (no expected hash pinned in config.toml)");
                        0
                    }
                }
                Err(e) => {
                    eprintln!("Error reading model file: {}", e);
                    1
                }
            }
        }
        Action::Info => {
            let Some(path) = cfg.resolve_model_path(parsed.model_override.as_deref()) else {
                eprintln!("Error: Model file not found.");
                return 1;
            };
            match GgufFile::open(&path) {
                Ok(gguf) => {
                    print_model_info(&path, &gguf, &cfg);
                    0
                }
                Err(e) => {
                    eprintln!("Error inspecting GGUF file: {}", e);
                    1
                }
            }
        }
        Action::Update => run_updater(&cfg),
        Action::Benchmark => run_benchmark(&cfg, parsed.model_override.as_deref()),
        Action::Prompt(text) => run_single_prompt(&cfg, parsed.model_override.as_deref(), &text),
        Action::Search(query) => run_single_search(&cfg, parsed.model_override.as_deref(), &query),
        Action::Interactive => run_interactive(&cfg, parsed.model_override.as_deref()),
    }
}

fn print_model_info(path: &Path, gguf: &GgufFile, cfg: &Config) {
    let size = gguf.file_size() as u64;
    let arch = gguf.architecture();
    let prefix = format!("{}.", arch);
    let layers = gguf.get_usize(&format!("{}block_count", prefix)).unwrap_or(0);
    let embd = gguf.get_usize(&format!("{}embedding_length", prefix)).unwrap_or(0);
    let ff = gguf.get_usize(&format!("{}feed_forward_length", prefix)).unwrap_or(0);
    let heads = gguf.get_usize(&format!("{}attention.head_count", prefix)).unwrap_or(0);
    let ctx_train = gguf.get_usize(&format!("{}context_length", prefix)).unwrap_or(0);
    let vocab = gguf.get_usize(&format!("{}vocab_size", prefix)).unwrap_or(0);

    let mut q_counts: std::collections::BTreeMap<&'static str, usize> = std::collections::BTreeMap::new();
    for info in gguf.tensors.values() {
        *q_counts.entry(info.ggml_type.name()).or_insert(0) += 1;
    }

    println!("SREE Model Information");
    println!("  Name          : {}", gguf.model_name());
    println!("  Path          : {}", path.display());
    println!("  File Size     : {} ({:.1} MB decimal)", format_bytes(size), size as f64 / 1_000_000.0);
    println!("  GGUF Version  : {}", gguf.version);
    println!("  Architecture  : {}", arch);
    println!("  Layers        : {}", layers);
    println!("  Hidden Dim    : {}", embd);
    println!("  FFN Dim       : {}", ff);
    println!("  Heads         : {}", heads);
    println!("  Vocab Size    : {}", vocab);
    println!("  Train Context : {} tokens", ctx_train);
    println!("  Run Context   : {} tokens (configurable)", cfg.context_length);
    println!("  Tensor Count  : {}", gguf.tensors.len());
    print!("  Quant Types   : ");
    let parts: Vec<String> = q_counts.iter().map(|(k, v)| format!("{} ({})", k, v)).collect();
    println!("{}", parts.join(", "));
    println!("  Tokenizer     : {}", gguf.get_str("tokenizer.ggml.model").unwrap_or("unknown"));
    println!("  Threads       : {}", cfg.threads);
}

fn load_verified_model(
    cfg: &Config,
    override_path: Option<&Path>,
) -> Result<(Lfm2Model, PathBuf, std::time::Duration), String> {
    let path = cfg
        .resolve_model_path(override_path)
        .ok_or_else(|| {
            format!(
                "Model file 'Neuro.gguf' not found. Place it in the current directory, next to sree.exe, or in {}\\models\\.",
                Config::config_dir().display()
            )
        })?;

    if !path.is_file() {
        return Err(format!("Model file does not exist: {}", path.display()));
    }

    let (model, load_time) = Lfm2Model::load(&path).map_err(|e| format!("Failed to load model: {}", e))?;
    model
        .verify_ready()
        .map_err(|e| format!("Model readiness check failed: {}", e))?;
    Ok((model, path, load_time))
}

fn make_sampler() -> Sampler {
    let seed = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(42);
    Sampler::new(seed)
}

fn sampling_params_from_cfg(cfg: &Config) -> SamplingParams {
    SamplingParams {
        temperature: cfg.temperature,
        top_k: cfg.top_k,
        top_p: cfg.top_p,
        repeat_penalty: cfg.repeat_penalty,
        frequency_penalty: cfg.frequency_penalty,
        repeat_last_n: 128,
    }
}

fn print_search_results(results: &[SearchResult]) {
    println!();
    println!("  {}{}Sources ({}):{}", C_BOLD, C_CYAN, results.len(), C_RESET);
    for (i, r) in results.iter().enumerate() {
        println!("  {}[{}]{} {}", C_CYAN, i + 1, C_RESET, r.title);
        println!("      {}{}{}", C_DIM, r.url, C_RESET);
    }
    println!();
}

fn run_single_search(cfg: &Config, model_override: Option<&Path>, query: &str) -> i32 {
    println!("Searching web for \"{}\" ...", query);
    let results = match web_search(query, 5) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("Search error: {}", e);
            return 1;
        }
    };
    print_search_results(&results);
    let grounded_prompt = format_results_for_prompt(query, &results);
    run_single_prompt(cfg, model_override, &grounded_prompt)
}

fn run_single_prompt(cfg: &Config, model_override: Option<&Path>, prompt: &str) -> i32 {
    let (mut model, _path, _load_time) = match load_verified_model(cfg, model_override) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("Error: {}", e);
            return 1;
        }
    };

    let mut state = model.new_state(cfg.context_length);
    let mut sampler = make_sampler();
    let params = sampling_params_from_cfg(cfg);

    let messages = vec![ChatMessage {
        role: "user".to_string(),
        content: prompt.to_string(),
    }];
    let formatted = format_chat_prompt(&cfg.system_prompt, &messages);
    let tokens = model.tokenizer.encode(&formatted, model.tokenizer.add_bos);

    CANCEL_FLAG.store(false, Ordering::Relaxed);
    GENERATING.store(true, Ordering::Relaxed);
    let stdout = io::stdout();
    let result = generate_stream(
        &mut model,
        &mut state,
        &tokens,
        cfg.max_tokens,
        &mut sampler,
        &params,
        cfg.threads,
        &CANCEL_FLAG,
        |piece| {
            let mut lock = stdout.lock();
            let _ = lock.write_all(piece.as_bytes());
            let _ = lock.flush();
        },
    );
    GENERATING.store(false, Ordering::Relaxed);
    println!();

    match result {
        Ok((_out, stats)) => {
            if stats.interrupted {
                eprintln!("[Generation interrupted]");
            }
            0
        }
        Err(e) => {
            eprintln!("Inference error: {}", e);
            1
        }
    }
}

fn run_benchmark(cfg: &Config, model_override: Option<&Path>) -> i32 {
    println!("SREE Local Inference Benchmark");
    println!("Loading model...");

    let (mut model, path, load_time) = match load_verified_model(cfg, model_override) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("Error: {}", e);
            return 1;
        }
    };

    let model_bytes = model.gguf.file_size() as u64;
    let kv_bytes = model.kv_cache_bytes(cfg.context_length) as u64;
    let mut state = model.new_state(cfg.context_length);
    let mem_idle = query_memory_stats();

    let test_prompt = "Explain what a linked list is in two concise sentences.";
    let messages = vec![ChatMessage {
        role: "user".to_string(),
        content: test_prompt.to_string(),
    }];
    let formatted = format_chat_prompt(&cfg.system_prompt, &messages);
    let prompt_tokens = model.tokenizer.encode(&formatted, model.tokenizer.add_bos);

    let mut sampler = Sampler::new(12345);
    let params = SamplingParams {
        temperature: 0.0, // deterministic greedy benchmark
        ..SamplingParams::default()
    };

    let bench_tokens = 32usize;
    println!("Running {} prompt tokens -> generating {} tokens ({} threads)...", prompt_tokens.len(), bench_tokens, cfg.threads);
    CANCEL_FLAG.store(false, Ordering::Relaxed);
    GENERATING.store(true, Ordering::Relaxed);
    let res = generate_stream(
        &mut model,
        &mut state,
        &prompt_tokens,
        bench_tokens,
        &mut sampler,
        &params,
        cfg.threads,
        &CANCEL_FLAG,
        |_piece| {},
    );
    GENERATING.store(false, Ordering::Relaxed);

    let mem_after = query_memory_stats();
    match res {
        Ok((output, stats)) => {
            println!();
            println!("=== Benchmark Results (Real Local Inference) ===");
            println!(
                "  Compute Backend      : {}",
                model.gpu.as_ref().map(|g| format!("Vulkan ({})", g.device_name)).unwrap_or_else(|| "Local CPU (AVX2/FMA)".to_string())
            );
            println!("  Model File           : {} ({})", path.display(), format_bytes(model_bytes));
            println!("  Model Load Time      : {:.2} ms", load_time.as_secs_f64() * 1000.0);
            println!("  KV + Conv Cache ({}) : {}", cfg.context_length, format_bytes(kv_bytes));
            println!("  Process RSS (loaded) : {}", format_bytes(mem_idle.process_rss_bytes));
            println!("  Process RSS (active) : {}", format_bytes(mem_after.process_rss_bytes));
            println!("  Prompt Tokens        : {}", stats.prompt_tokens);
            println!("  Generated Tokens     : {}", stats.generated_tokens);
            println!("  Prefill Time         : {:.2} ms", stats.prefill_time.as_secs_f64() * 1000.0);
            println!("  First-Token Latency  : {:.2} ms", stats.first_token_latency.as_secs_f64() * 1000.0);
            println!("  Decode Speed         : {:.2} tokens/sec", stats.tokens_per_sec());
            println!("  Sample Output        : {}", output.trim().replace('\n', " "));
            0
        }
        Err(e) => {
            eprintln!("Benchmark failed: {}", e);
            1
        }
    }
}

fn run_interactive(cfg: &Config, model_override: Option<&Path>) -> i32 {
    let (mut model, _path, load_time) = match load_verified_model(cfg, model_override) {
        Ok(m) => m,
        Err(e) => {
            print_banner(false, None, "Local CPU", false);
            eprintln!("Error: {}", e);
            return 1;
        }
    };

    let mut state = model.new_state(cfg.context_length);
    let mem = query_memory_stats();
    let runtime_label = model
        .gpu
        .as_ref()
        .map(|g| {
            let short: String = g.device_name.chars().take(24).collect();
            format!("Vulkan ({})", short)
        })
        .unwrap_or_else(|| "Local CPU".to_string());
    let mem_note = format!(
        "{} RSS (full RAM) · Load {:.0} ms · {} threads",
        format_bytes(mem.process_rss_bytes),
        load_time.as_secs_f64() * 1000.0,
        cfg.threads
    );
    print_banner(true, Some(&mem_note), &runtime_label, true);

    // Start every new session clean for instant first-token latency.
    // Users can type `/resume` to reload saved local history from previous sessions.
    let mut history: Vec<ChatMessage> = Vec::new();
    let mut auto_search = true;

    let mut sampler = make_sampler();
    let params = sampling_params_from_cfg(cfg);
    let stdin = io::stdin();
    let stdout = io::stdout();

    loop {
        print!("{}{}You  >{} ", C_BOLD, C_CYAN, C_RESET);
        let _ = stdout.lock().flush();

        let mut line = String::new();
        match stdin.read_line(&mut line) {
            Ok(0) => {
                println!();
                break;
            }
            Ok(_) => {}
            Err(e) => {
                eprintln!("\nInput error: {}", e);
                break;
            }
        }

        let input = line.trim();
        if input.is_empty() {
            continue;
        }

        match input {
            "exit" | "quit" | "/exit" | "/quit" => {
                println!("Goodbye!");
                break;
            }
            "/resume" => {
                let loaded = load_history();
                if loaded.is_empty() {
                    println!("No saved local history found.\n");
                } else {
                    history = loaded;
                    state.reset();
                    println!("Restored {} messages from local history.\n", history.len());
                }
                continue;
            }
            "/clear" => {
                history.clear();
                state.reset();
                let _ = clear_history();
                println!("Conversation cleared.\n");
                continue;
            }
            "/info" => {
                println!(
                    "Model: {} | Arch: {} | Layers: {} | Hidden: {} | Ctx: {} | Threads: {}\n",
                    model.config.name,
                    model.config.architecture,
                    model.config.n_layers,
                    model.config.n_embd,
                    state.context_length,
                    cfg.threads
                );
                continue;
            }
            "/memory" => {
                let m = query_memory_stats();
                println!(
                    "Process RSS: {} | System Free: {} / {}\n",
                    format_bytes(m.process_rss_bytes),
                    format_bytes(m.avail_system_bytes),
                    format_bytes(m.total_system_bytes)
                );
                continue;
            }
            "/search on" => {
                auto_search = true;
                println!("Auto web search enabled.\n");
                continue;
            }
            "/search off" => {
                auto_search = false;
                println!("Auto web search disabled (100% offline mode).\n");
                continue;
            }
            "/help" => {
                println!("Commands: exit, /search <query>, /search on|off, /clear, /resume, /info, /memory, /help\n");
                continue;
            }
            _ => {}
        }

        let effective_prompt = if let Some(q) = input.strip_prefix("/search ") {
            let query = q.trim();
            if query.is_empty() {
                println!("Usage: /search <query>\n");
                continue;
            }
            println!("\n  {}Searching web for \"{}\"...{}", C_DIM, query, C_RESET);
            match web_search(query, 5) {
                Ok(results) => {
                    print_search_results(&results);
                    format_results_for_prompt(query, &results)
                }
                Err(e) => {
                    println!("  {}Search error: {}{}\n", C_RED, e, C_RESET);
                    continue;
                }
            }
        } else if auto_search && should_auto_search(input) {
            println!("\n  {}[auto-search] Searching for \"{}\"...{}", C_DIM, input, C_RESET);
            match web_search(input, 5) {
                Ok(results) => {
                    print_search_results(&results);
                    format_results_for_prompt(input, &results)
                }
                Err(e) if e == "No search results found." => {
                    println!(
                        "  {}No verified search results found for \"{}\". Skipping guess to avoid hallucination.{}\n",
                        C_YELLOW, input, C_RESET
                    );
                    continue;
                }
                Err(_) => {
                    println!("  {}[offline fallback: continuing locally]{}", C_DIM, C_RESET);
                    input.to_string()
                }
            }
        } else {
            input.to_string()
        };

        history.push(ChatMessage {
            role: "user".to_string(),
            content: effective_prompt,
        });

        // Build ChatML prompt and trim oldest turn pairs if needed to fit context window
        let reserve = if cfg.max_tokens == 0 {
            256.min(state.context_length / 4)
        } else {
            cfg.max_tokens.min(state.context_length / 2)
        };
        let max_prompt_tokens = state.context_length.saturating_sub(reserve);
        let mut prompt_tokens = model.tokenizer.encode(
            &format_chat_prompt(&cfg.system_prompt, &history),
            model.tokenizer.add_bos,
        );
        while prompt_tokens.len() > max_prompt_tokens && history.len() > 2 {
            history.drain(0..2);
            prompt_tokens = model.tokenizer.encode(
                &format_chat_prompt(&cfg.system_prompt, &history),
                model.tokenizer.add_bos,
            );
        }

        print!("\n{}{}SREE >{} ", C_BOLD, C_GREEN, C_RESET);
        let _ = stdout.lock().flush();

        CANCEL_FLAG.store(false, Ordering::Relaxed);
        GENERATING.store(true, Ordering::Relaxed);
        let result = generate_stream(
            &mut model,
            &mut state,
            &prompt_tokens,
            cfg.max_tokens,
            &mut sampler,
            &params,
            cfg.threads,
            &CANCEL_FLAG,
            |piece| {
                let mut lock = stdout.lock();
                let _ = lock.write_all(piece.as_bytes());
                let _ = lock.flush();
            },
        );
        GENERATING.store(false, Ordering::Relaxed);

        match result {
            Ok((response, stats)) => {
                println!();
                let tps = stats.tokens_per_sec();
                let cache_note = if stats.cached_tokens > 0 {
                    format!(" · cached {} tok", stats.cached_tokens)
                } else {
                    String::new()
                };
                if stats.interrupted {
                    println!(
                        "  {}↳ [interrupted] {} tokens · {:.1} tok/s{}{}\n",
                        C_YELLOW, stats.generated_tokens, tps, cache_note, C_RESET
                    );
                } else {
                    println!(
                        "  {}↳ {} tokens · {:.1} tok/s · {:.1}s{}{}\n",
                        C_DIM,
                        stats.generated_tokens,
                        tps,
                        (stats.prefill_time + stats.decode_time).as_secs_f64(),
                        cache_note,
                        C_RESET
                    );
                }
                if !response.trim().is_empty() {
                    history.push(ChatMessage {
                        role: "assistant".to_string(),
                        content: response.trim().to_string(),
                    });
                    if cfg.save_history {
                        let _ = save_history(&history);
                    }
                }
            }
            Err(e) => {
                println!("\n\n{}Inference error: {}{}\n", C_RED, e, C_RESET);
                history.pop(); // remove failed user message
            }
        }
    }

    0
}

fn run_updater(cfg: &Config) -> i32 {
    let exe_dir = env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.to_path_buf()))
        .unwrap_or_else(|| PathBuf::from("."));
    let script = exe_dir.join("update.ps1");
    let script_alt = exe_dir.join("scripts").join("update.ps1");
    let target = if script.is_file() {
        Some(script)
    } else if script_alt.is_file() {
        Some(script_alt)
    } else {
        None
    };

    let Some(update_script) = target else {
        println!("No local update.ps1 script found next to sree.exe.");
        println!("Repository configured: https://github.com/{}/releases", cfg.release_repo);
        return 1;
    };

    println!("Running updater: {}", update_script.display());
    match Command::new("powershell")
        .args(["-ExecutionPolicy", "Bypass", "-File", &update_script.to_string_lossy()])
        .status()
    {
        Ok(status) => status.code().unwrap_or(1),
        Err(e) => {
            eprintln!("Failed to launch PowerShell updater: {}", e);
            1
        }
    }
}
