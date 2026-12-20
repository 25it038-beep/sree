//! Configuration, local storage paths, conversation persistence, and minimal JSON helpers.

use std::env;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

pub const APP_NAME: &str = "SREE";
pub const APP_VERSION: &str = env!("CARGO_PKG_VERSION");
pub const DEVELOPER: &str = "HS AI Solutions";
pub const STUDIO_URL: &str = "https://hs-ai-studio-4i7i-p38fbusgb-harshanseliyan28-1638s-projects.vercel.app/";
pub const DEFAULT_MODEL_NAME: &str = "Neuro.gguf";

#[derive(Debug, Clone)]
pub struct Config {
    pub model_path: Option<PathBuf>,
    pub model_sha256: Option<String>,
    pub context_length: usize,
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub repeat_penalty: f32,
    pub frequency_penalty: f32,
    pub threads: usize,
    pub system_prompt: String,
    pub save_history: bool,
    pub stream: bool,
    pub release_repo: String,
}

impl Default for Config {
    fn default() -> Self {
        let threads = std::thread::available_parallelism()
            .map(|n| n.get().min(16))
            .unwrap_or(4);
        Self {
            model_path: None,
            model_sha256: None,
            context_length: 4096,
            max_tokens: 0, // 0 = unlimited (until stop token, Ctrl+C, or context limit)
            temperature: 0.7,
            top_k: 40,
            top_p: 0.9,
            repeat_penalty: 1.1,
            frequency_penalty: 0.0,
            threads,
            system_prompt: "You are SREE, a fast, helpful local AI assistant developed by HS AI Solutions.".to_string(),
            save_history: true,
            stream: true,
            release_repo: "25it038-beep/sree".to_string(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

impl Config {
    /// Returns the local SREE configuration directory (`%USERPROFILE%\.sree` or `%LOCALAPPDATA%\SREE`).
    pub fn config_dir() -> PathBuf {
        if let Ok(local) = env::var("LOCALAPPDATA") {
            return PathBuf::from(local).join("SREE");
        }
        if let Ok(home) = env::var("USERPROFILE") {
            return PathBuf::from(home).join(".sree");
        }
        if let Ok(home) = env::var("HOME") {
            return PathBuf::from(home).join(".sree");
        }
        PathBuf::from(".sree")
    }

    pub fn config_file() -> PathBuf {
        Self::config_dir().join("config.toml")
    }

    pub fn history_file() -> PathBuf {
        Self::config_dir().join("history.json")
    }

    pub fn ensure_dirs() -> io::Result<PathBuf> {
        let dir = Self::config_dir();
        fs::create_dir_all(&dir)?;
        Ok(dir)
    }

    /// Load configuration from disk if present, otherwise return defaults.
    pub fn load() -> Self {
        let mut cfg = Self::default();
        let path = Self::config_file();
        if let Ok(text) = fs::read_to_string(&path) {
            cfg.apply_toml(&text);
        }
        if cfg.model_path.is_none() {
            cfg.model_path = Self::discover_model();
        }
        cfg
    }

    #[allow(dead_code)]
    pub fn save(&self) -> io::Result<()> {
        let dir = Self::ensure_dirs()?;
        let path = dir.join("config.toml");
        let mut out = String::new();
        out.push_str("# SREE Local AI Configuration\n");
        if let Some(ref p) = self.model_path {
            out.push_str(&format!("model_path = \"{}\"\n", escape_str(&p.to_string_lossy())));
        }
        if let Some(ref h) = self.model_sha256 {
            out.push_str(&format!("model_sha256 = \"{}\"\n", escape_str(h)));
        }
        out.push_str(&format!("context_length = {}\n", self.context_length));
        out.push_str(&format!("max_tokens = {}\n", self.max_tokens));
        out.push_str(&format!("temperature = {:.3}\n", self.temperature));
        out.push_str(&format!("top_k = {}\n", self.top_k));
        out.push_str(&format!("top_p = {:.3}\n", self.top_p));
        out.push_str(&format!("repeat_penalty = {:.3}\n", self.repeat_penalty));
        out.push_str(&format!("frequency_penalty = {:.3}\n", self.frequency_penalty));
        out.push_str(&format!("threads = {}\n", self.threads));
        out.push_str(&format!("save_history = {}\n", self.save_history));
        out.push_str(&format!("stream = {}\n", self.stream));
        out.push_str(&format!("system_prompt = \"{}\"\n", escape_str(&self.system_prompt)));
        out.push_str(&format!("release_repo = \"{}\"\n", escape_str(&self.release_repo)));
        fs::write(path, out)
    }

    fn apply_toml(&mut self, text: &str) {
        for raw_line in text.lines() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let Some((k, v)) = line.split_once('=') else { continue };
            let key = k.trim();
            let val = v.trim();
            match key {
                "model_path" => {
                    let s = unquote(val);
                    if !s.is_empty() {
                        self.model_path = Some(PathBuf::from(s));
                    }
                }
                "model_sha256" => {
                    let s = unquote(val);
                    if !s.is_empty() {
                        self.model_sha256 = Some(s);
                    }
                }
                "context_length" => {
                    if let Ok(n) = val.parse::<usize>() {
                        self.context_length = n.clamp(128, 32768);
                    }
                }
                "max_tokens" => {
                    if let Ok(n) = val.parse::<usize>() {
                        self.max_tokens = n; // 0 = unlimited
                    }
                }
                "temperature" => {
                    if let Ok(f) = val.parse::<f32>() {
                        self.temperature = f.clamp(0.0, 2.0);
                    }
                }
                "top_k" => {
                    if let Ok(n) = val.parse::<usize>() {
                        self.top_k = n;
                    }
                }
                "top_p" => {
                    if let Ok(f) = val.parse::<f32>() {
                        self.top_p = f.clamp(0.01, 1.0);
                    }
                }
                "repeat_penalty" => {
                    if let Ok(f) = val.parse::<f32>() {
                        self.repeat_penalty = f.clamp(1.0, 2.0);
                    }
                }
                "frequency_penalty" => {
                    if let Ok(f) = val.parse::<f32>() {
                        self.frequency_penalty = f.clamp(0.0, 2.0);
                    }
                }
                "threads" => {
                    if let Ok(n) = val.parse::<usize>() {
                        self.threads = n.clamp(1, 64);
                    }
                }
                "save_history" => {
                    self.save_history = matches!(val, "true" | "1");
                }
                "stream" => {
                    self.stream = matches!(val, "true" | "1");
                }
                "system_prompt" => {
                    self.system_prompt = unquote(val);
                }
                "release_repo" => {
                    let s = unquote(val);
                    if !s.is_empty() {
                        self.release_repo = s;
                    }
                }
                _ => {}
            }
        }
    }

    /// Search standard local locations for the GGUF model.
    pub fn discover_model() -> Option<PathBuf> {
        let mut candidates: Vec<PathBuf> = Vec::new();

        // 1. Current directory
        if let Ok(cwd) = env::current_dir() {
            candidates.push(cwd.join(DEFAULT_MODEL_NAME));
            candidates.push(cwd.join("models").join(DEFAULT_MODEL_NAME));
            candidates.push(cwd.join("models").join("model.gguf"));
        }

        // 2. Executable directory
        if let Ok(exe) = env::current_exe() {
            if let Some(dir) = exe.parent() {
                candidates.push(dir.join(DEFAULT_MODEL_NAME));
                candidates.push(dir.join("models").join(DEFAULT_MODEL_NAME));
                candidates.push(dir.join("models").join("model.gguf"));
            }
        }

        // 3. Config / install directory
        let cfg_dir = Self::config_dir();
        candidates.push(cfg_dir.join("models").join(DEFAULT_MODEL_NAME));
        candidates.push(cfg_dir.join("models").join("model.gguf"));
        candidates.push(cfg_dir.join(DEFAULT_MODEL_NAME));

        for p in candidates {
            if p.is_file() {
                return Some(p);
            }
        }
        None
    }

    pub fn resolve_model_path(&self, override_path: Option<&Path>) -> Option<PathBuf> {
        if let Some(p) = override_path {
            return Some(p.to_path_buf());
        }
        if let Some(ref p) = self.model_path {
            if p.is_file() {
                return Some(p.clone());
            }
        }
        Self::discover_model()
    }
}

/// Save conversation messages locally as a simple JSON array of `{role, content}`.
pub fn save_history(messages: &[ChatMessage]) -> io::Result<()> {
    let dir = Config::ensure_dirs()?;
    let path = dir.join("history.json");
    let mut out = String::from("[\n");
    for (i, msg) in messages.iter().enumerate() {
        out.push_str(&format!(
            "  {{\"role\": \"{}\", \"content\": \"{}\"}}",
            escape_str(&msg.role),
            escape_str(&msg.content)
        ));
        if i + 1 < messages.len() {
            out.push(',');
        }
        out.push('\n');
    }
    out.push_str("]\n");
    fs::write(path, out)
}

/// Load saved conversation messages from local disk.
pub fn load_history() -> Vec<ChatMessage> {
    let path = Config::history_file();
    let Ok(text) = fs::read_to_string(&path) else {
        return Vec::new();
    };
    parse_history_json(&text)
}

pub fn clear_history() -> io::Result<()> {
    let path = Config::history_file();
    if path.exists() {
        fs::remove_file(path)?;
    }
    Ok(())
}

fn escape_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out
}

fn unescape_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('n') => out.push('\n'),
                Some('r') => out.push('\r'),
                Some('t') => out.push('\t'),
                Some('\\') => out.push('\\'),
                Some('"') => out.push('"'),
                Some('u') => {
                    let hex: String = chars.by_ref().take(4).collect();
                    if let Ok(code) = u32::from_str_radix(&hex, 16) {
                        if let Some(ch) = char::from_u32(code) {
                            out.push(ch);
                        }
                    }
                }
                Some(other) => {
                    out.push('\\');
                    out.push(other);
                }
                None => out.push('\\'),
            }
        } else {
            out.push(c);
        }
    }
    out
}

fn unquote(val: &str) -> String {
    let trimmed = val.trim();
    if trimmed.len() >= 2 && trimmed.starts_with('"') && trimmed.ends_with('"') {
        unescape_str(&trimmed[1..trimmed.len() - 1])
    } else {
        trimmed.to_string()
    }
}

fn parse_json_string(bytes: &[u8], i: &mut usize) -> Option<String> {
    while *i < bytes.len() && bytes[*i].is_ascii_whitespace() {
        *i += 1;
    }
    if *i >= bytes.len() || bytes[*i] != b'"' {
        return None;
    }
    *i += 1;
    let start = *i;
    while *i < bytes.len() {
        if bytes[*i] == b'\\' {
            *i += 2;
            continue;
        }
        if bytes[*i] == b'"' {
            let s = std::str::from_utf8(&bytes[start..*i]).ok()?;
            *i += 1;
            return Some(unescape_str(s));
        }
        *i += 1;
    }
    None
}

fn parse_history_json(text: &str) -> Vec<ChatMessage> {
    let bytes = text.as_bytes();
    let mut i = 0;
    let mut messages = Vec::new();
    while i < bytes.len() {
        if bytes[i] == b'{' {
            i += 1;
            let mut role = String::new();
            let mut content = String::new();
            while i < bytes.len() {
                while i < bytes.len() && (bytes[i].is_ascii_whitespace() || bytes[i] == b',') {
                    i += 1;
                }
                if i >= bytes.len() || bytes[i] == b'}' {
                    i += 1;
                    break;
                }
                let Some(key) = parse_json_string(bytes, &mut i) else { break };
                while i < bytes.len() && (bytes[i].is_ascii_whitespace() || bytes[i] == b':') {
                    i += 1;
                }
                let Some(val) = parse_json_string(bytes, &mut i) else { break };
                match key.as_str() {
                    "role" => role = val,
                    "content" => content = val,
                    _ => {}
                }
            }
            if !role.is_empty() {
                messages.push(ChatMessage { role, content });
            }
        } else {
            i += 1;
        }
    }
    messages
}
