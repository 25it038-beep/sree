//! Independent GPT-2 byte-level BPE tokenizer loaded directly from GGUF metadata.
//! Supports special-token recognition and UTF-8-safe streaming token decoding.

use std::collections::HashMap;

use crate::gguf::{GgufError, GgufFile};

pub struct Tokenizer {
    pub vocab: Vec<String>,
    token_to_id: HashMap<String, u32>,
    merges: HashMap<(u32, u32), usize>,
    special_tokens: Vec<(String, u32)>, // sorted longest-first for greedy match
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
    pub bos_token_id: u32,
    #[allow(dead_code)]
    pub eos_token_id: u32,
    pub pad_token_id: u32,
    pub eot_token_ids: Vec<u32>,
    pub add_bos: bool,
    // Pending UTF-8 bytes for clean streaming output
    stream_buf: Vec<u8>,
}

impl Tokenizer {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, GgufError> {
        let tokens_meta = gguf
            .get_meta("tokenizer.ggml.tokens")
            .and_then(|v| v.as_array())
            .ok_or_else(|| GgufError::MissingMetadata("tokenizer.ggml.tokens".to_string()))?;

        let mut vocab = Vec::with_capacity(tokens_meta.len());
        let mut token_to_id = HashMap::with_capacity(tokens_meta.len());
        for (i, item) in tokens_meta.iter().enumerate() {
            let s = item.as_str().unwrap_or("").to_string();
            token_to_id.insert(s.clone(), i as u32);
            vocab.push(s);
        }

        let token_types = gguf
            .get_meta("tokenizer.ggml.token_type")
            .and_then(|v| v.as_array());

        let mut special_tokens: Vec<(String, u32)> = Vec::new();
        for (i, tok) in vocab.iter().enumerate() {
            let is_control = token_types
                .and_then(|arr| arr.get(i))
                .and_then(|v| v.as_u32())
                .map(|t| t == 3)
                .unwrap_or(false);
            if (is_control || (tok.starts_with("<|") && tok.ends_with("|>"))) && !tok.is_empty() {
                special_tokens.push((tok.clone(), i as u32));
            }
        }
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        let mut merges = HashMap::new();
        if let Some(merges_meta) = gguf.get_meta("tokenizer.ggml.merges").and_then(|v| v.as_array()) {
            merges.reserve(merges_meta.len());
            for (rank, item) in merges_meta.iter().enumerate() {
                if let Some(line) = item.as_str() {
                    if let Some((a, b)) = line.split_once(' ') {
                        if let (Some(&id_a), Some(&id_b)) = (token_to_id.get(a), token_to_id.get(b)) {
                            merges.insert((id_a, id_b), rank);
                        }
                    }
                }
            }
        }

        let (byte_to_char, char_to_byte) = build_gpt2_byte_map();

        let bos_token_id = gguf
            .get_meta("tokenizer.ggml.bos_token_id")
            .and_then(|v| v.as_u32())
            .unwrap_or(1);
        let eos_token_id = gguf
            .get_meta("tokenizer.ggml.eos_token_id")
            .and_then(|v| v.as_u32())
            .unwrap_or(7);
        let pad_token_id = gguf
            .get_meta("tokenizer.ggml.padding_token_id")
            .and_then(|v| v.as_u32())
            .unwrap_or(0);
        let add_bos = gguf
            .get_meta("tokenizer.ggml.add_bos_token")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);

        let mut eot_token_ids = vec![eos_token_id];
        for cand in ["<|endoftext|>", "<|im_end|>"] {
            if let Some(&id) = token_to_id.get(cand) {
                if !eot_token_ids.contains(&id) {
                    eot_token_ids.push(id);
                }
            }
        }

        Ok(Self {
            vocab,
            token_to_id,
            merges,
            special_tokens,
            byte_to_char,
            char_to_byte,
            bos_token_id,
            eos_token_id,
            pad_token_id,
            eot_token_ids,
            add_bos,
            stream_buf: Vec::new(),
        })
    }

    #[allow(dead_code)]
    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    #[inline]
    pub fn is_stop_token(&self, id: u32) -> bool {
        self.eot_token_ids.contains(&id)
    }

    /// Encode text into token IDs, recognizing special tokens directly.
    pub fn encode(&self, text: &str, prepend_bos: bool) -> Vec<u32> {
        let mut out = Vec::new();
        if prepend_bos {
            out.push(self.bos_token_id);
        }
        if text.is_empty() {
            return out;
        }

        let mut rest = text;
        while !rest.is_empty() {
            // Check if a special token starts at the current position
            let mut matched = None;
            for (tok, id) in &self.special_tokens {
                if rest.starts_with(tok.as_str()) {
                    matched = Some((tok.len(), *id));
                    break;
                }
            }
            if let Some((len, id)) = matched {
                out.push(id);
                rest = &rest[len..];
                continue;
            }

            // Consume until the next special token occurrence
            let mut next_special = rest.len();
            for (tok, _) in &self.special_tokens {
                if let Some(idx) = rest.find(tok.as_str()) {
                    if idx < next_special {
                        next_special = idx;
                    }
                }
            }
            let chunk = &rest[..next_special];
            self.encode_plain_chunk(chunk, &mut out);
            rest = &rest[next_special..];
        }

        out
    }

    /// Pre-tokenize a plain text chunk (GPT-2/LFM2 style) and apply BPE merges.
    fn encode_plain_chunk(&self, chunk: &str, out: &mut Vec<u32>) {
        for piece in split_pretokens(chunk) {
            if piece.is_empty() {
                continue;
            }
            // Convert UTF-8 bytes to GPT-2 mapped characters, then initial single-char token IDs
            let mut mapped = String::with_capacity(piece.len() * 2);
            for &b in piece.as_bytes() {
                mapped.push(self.byte_to_char[b as usize]);
            }

            if let Some(&id) = self.token_to_id.get(&mapped) {
                out.push(id);
                continue;
            }

            let mut ids: Vec<u32> = Vec::with_capacity(mapped.len());
            let mut ok = true;
            for ch in mapped.chars() {
                let mut buf = [0u8; 4];
                let s = ch.encode_utf8(&mut buf);
                if let Some(&id) = self.token_to_id.get(s) {
                    ids.push(id);
                } else {
                    ok = false;
                }
            }
            if !ok || ids.is_empty() {
                continue;
            }

            // Iteratively merge the lowest-rank adjacent pair
            while ids.len() >= 2 {
                let mut best_rank = usize::MAX;
                let mut best_idx = 0usize;
                for i in 0..ids.len() - 1 {
                    if let Some(&rank) = self.merges.get(&(ids[i], ids[i + 1])) {
                        if rank < best_rank {
                            best_rank = rank;
                            best_idx = i;
                        }
                    }
                }
                if best_rank == usize::MAX {
                    break;
                }
                let a = &self.vocab[ids[best_idx] as usize];
                let b = &self.vocab[ids[best_idx + 1] as usize];
                let mut merged = String::with_capacity(a.len() + b.len());
                merged.push_str(a);
                merged.push_str(b);
                if let Some(&merged_id) = self.token_to_id.get(&merged) {
                    ids[best_idx] = merged_id;
                    ids.remove(best_idx + 1);
                } else {
                    break;
                }
            }

            out.extend_from_slice(&ids);
        }
    }

    /// Decode a full token ID slice into a UTF-8 string.
    #[allow(dead_code)]
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            self.token_to_bytes(id, &mut bytes);
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// Reset streaming UTF-8 buffer before a new generation turn.
    pub fn reset_stream(&mut self) {
        self.stream_buf.clear();
    }

    /// Decode a single generated token for streaming output, buffering partial UTF-8 sequences.
    pub fn decode_token_stream(&mut self, id: u32) -> String {
        if self.is_stop_token(id) || id == self.bos_token_id || id == self.pad_token_id {
            return String::new();
        }
        let mut raw = Vec::new();
        self.token_to_bytes(id, &mut raw);
        self.stream_buf.extend_from_slice(&raw);

        match std::str::from_utf8(&self.stream_buf) {
            Ok(valid) => {
                let s = valid.to_string();
                self.stream_buf.clear();
                s
            }
            Err(e) => {
                let valid_up_to = e.valid_up_to();
                let s = if valid_up_to > 0 {
                    String::from_utf8_lossy(&self.stream_buf[..valid_up_to]).into_owned()
                } else {
                    String::new()
                };
                if e.error_len().is_some() {
                    // Truly invalid byte sequence; emit replacement and drop bad byte
                    self.stream_buf.drain(..=valid_up_to);
                    format!("{}\u{FFFD}", s)
                } else {
                    // Incomplete multi-byte UTF-8 sequence; keep remainder buffered
                    self.stream_buf.drain(..valid_up_to);
                    s
                }
            }
        }
    }

    fn token_to_bytes(&self, id: u32, out: &mut Vec<u8>) {
        let Some(tok) = self.vocab.get(id as usize) else { return };
        if tok.starts_with("<|") && tok.ends_with("|>") {
            return;
        }
        for ch in tok.chars() {
            if let Some(&b) = self.char_to_byte.get(&ch) {
                out.push(b);
            } else {
                let mut buf = [0u8; 4];
                out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
            }
        }
    }
}

/// Official GPT-2 invertible byte-to-Unicode mapping.
fn build_gpt2_byte_map() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u8> = Vec::with_capacity(256);
    for b in b'!'..=b'~' {
        bs.push(b);
    }
    for b in 0xa1u8..=0xacu8 {
        bs.push(b);
    }
    for b in 0xaeu8..=0xffu8 {
        bs.push(b);
    }
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n = 0u32;
    for b in 0u8..=255u8 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut byte_to_char = ['\0'; 256];
    let mut char_to_byte = HashMap::with_capacity(256);
    for (b, c) in bs.into_iter().zip(cs.into_iter()) {
        let ch = char::from_u32(c).unwrap();
        byte_to_char[b as usize] = ch;
        char_to_byte.insert(ch, b);
    }
    (byte_to_char, char_to_byte)
}

/// Lightweight GPT-2/LFM2-compatible pre-tokenizer splitting words, numbers, punctuation, and whitespace.
fn split_pretokens(text: &str) -> Vec<&str> {
    let mut pieces = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0;

    while i < bytes.len() {
        let start = i;
        let ch = text[i..].chars().next().unwrap();
        let ch_len = ch.len_utf8();

        if ch == '\n' || ch == '\r' {
            while i < bytes.len() {
                let c = text[i..].chars().next().unwrap();
                if c == '\n' || c == '\r' {
                    i += c.len_utf8();
                } else {
                    break;
                }
            }
            pieces.push(&text[start..i]);
        } else if ch == ' ' {
            let next_pos = i + ch_len;
            if next_pos < bytes.len() {
                let next_ch = text[next_pos..].chars().next().unwrap();
                if next_ch.is_alphabetic() {
                    i = next_pos;
                    while i < bytes.len() {
                        let c = text[i..].chars().next().unwrap();
                        if c.is_alphabetic() {
                            i += c.len_utf8();
                        } else {
                            break;
                        }
                    }
                    pieces.push(&text[start..i]);
                    continue;
                } else if next_ch.is_numeric() {
                    i = next_pos;
                    while i < bytes.len() {
                        let c = text[i..].chars().next().unwrap();
                        if c.is_numeric() {
                            i += c.len_utf8();
                        } else {
                            break;
                        }
                    }
                    pieces.push(&text[start..i]);
                    continue;
                } else if !next_ch.is_whitespace() {
                    i = next_pos;
                    while i < bytes.len() {
                        let c = text[i..].chars().next().unwrap();
                        if !c.is_whitespace() && !c.is_alphanumeric() {
                            i += c.len_utf8();
                        } else {
                            break;
                        }
                    }
                    pieces.push(&text[start..i]);
                    continue;
                }
            }
            while i < bytes.len() {
                let c = text[i..].chars().next().unwrap();
                if c == ' ' || c == '\t' {
                    i += c.len_utf8();
                } else {
                    break;
                }
            }
            pieces.push(&text[start..i]);
        } else if ch.is_alphabetic() {
            i += ch_len;
            while i < bytes.len() {
                let c = text[i..].chars().next().unwrap();
                if c.is_alphabetic() {
                    i += c.len_utf8();
                } else {
                    break;
                }
            }
            pieces.push(&text[start..i]);
        } else if ch.is_numeric() {
            i += ch_len;
            while i < bytes.len() {
                let c = text[i..].chars().next().unwrap();
                if c.is_numeric() {
                    i += c.len_utf8();
                } else {
                    break;
                }
            }
            pieces.push(&text[start..i]);
        } else if ch.is_whitespace() {
            i += ch_len;
            while i < bytes.len() {
                let c = text[i..].chars().next().unwrap();
                if c.is_whitespace() && c != '\n' && c != '\r' {
                    i += c.len_utf8();
                } else {
                    break;
                }
            }
            pieces.push(&text[start..i]);
        } else {
            i += ch_len;
            while i < bytes.len() {
                let c = text[i..].chars().next().unwrap();
                if !c.is_whitespace() && !c.is_alphanumeric() {
                    i += c.len_utf8();
                } else {
                    break;
                }
            }
            pieces.push(&text[start..i]);
        }
    }

    pieces
}
