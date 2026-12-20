//! Independent native Rust inference engine for the LFM2 hybrid architecture
//! (causal ShortConv + Grouped-Query Attention with QK-RMSNorm, NeoX RoPE, and SwiGLU FFN).
//!
//! Uses zero-copy memory-mapped GGUF weights and pre-allocated reusable buffers.

use std::fmt;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use crate::config::ChatMessage;
use crate::gguf::{GgmlType, GgufError, GgufFile, TensorInfo};
use crate::tensor::{dequant_row, matvec, read_f32_vec, rms_norm, rms_norm_inplace, silu, softmax_inplace};
use crate::tokenizer::Tokenizer;

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct ModelConfig {
    pub architecture: String,
    pub name: String,
    pub n_layers: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub head_count_kv: Vec<usize>,
    pub vocab_size: usize,
    pub max_context_train: usize,
    pub rope_freq_base: f32,
    pub rms_norm_eps: f32,
    pub shortconv_l_cache: usize,
    pub has_output_weight: bool,
}

#[derive(Clone)]
struct WeightRef {
    offset: usize,
    byte_len: usize,
    ggml_type: GgmlType,
    rows: usize,
    cols: usize,
}

impl WeightRef {
    fn from_info(info: &TensorInfo) -> Self {
        // In GGUF, dims[0] is inner (cols) and dims[1] is outer (rows).
        let cols = info.dims.first().copied().unwrap_or(0);
        let rows = info.dims.get(1).copied().unwrap_or(1);
        Self {
            offset: info.offset,
            byte_len: info.byte_len,
            ggml_type: info.ggml_type,
            rows,
            cols,
        }
    }
}

enum BlockOperator {
    ShortConv {
        conv_w: Vec<f32>, // [d_model * l_cache], contiguous kernel per channel
        in_proj: WeightRef,
        out_proj: WeightRef,
        cache_idx: usize,
    },
    Attention {
        n_kv_heads: usize,
        q_proj: WeightRef,
        k_proj: WeightRef,
        v_proj: WeightRef,
        out_proj: WeightRef,
        q_norm: Vec<f32>,
        k_norm: Vec<f32>,
        cache_idx: usize,
    },
}

struct LayerWeights {
    attn_norm: Vec<f32>,
    op: BlockOperator,
    ffn_norm: Vec<f32>,
    ffn_gate: WeightRef,
    ffn_up: WeightRef,
    ffn_down: WeightRef,
}

pub struct Lfm2Model {
    pub gguf: GgufFile,
    pub config: ModelConfig,
    pub tokenizer: Tokenizer,
    token_embd: WeightRef,
    output_weight: WeightRef,
    token_embd_norm: Vec<f32>,
    layers: Vec<LayerWeights>,
    n_attn_layers: usize,
    n_conv_layers: usize,
}

pub struct InferenceState {
    pub context_length: usize,
    pub pos: usize,
    // Reusable activation scratch buffers
    x: Vec<f32>,
    xb: Vec<f32>,
    xb2: Vec<f32>,
    bcx: Vec<f32>,
    conv_y: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    att_scores: Vec<f32>,
    att_out: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    ffn_out: Vec<f32>,
    pub logits: Vec<f32>,
    // Precomputed RoPE tables (cos, sin) for head_dim/2
    rope_cos: Vec<f32>,
    rope_sin: Vec<f32>,
    // KV cache only for Attention layers: [layer][pos * kv_dim + d]
    k_cache: Vec<Vec<f32>>,
    v_cache: Vec<Vec<f32>>,
    // ShortConv state only for ShortConv layers: [layer][(l_cache - 1) * d_model]
    conv_state: Vec<Vec<f32>>,
    // History of tokens processed in current context window
    pub tokens: Vec<u32>,
}

#[derive(Debug)]
pub enum EngineError {
    Gguf(GgufError),
    UnsupportedArchitecture(String),
    UnsupportedQuantization(String, String),
    InvalidDimensions(String),
    ContextOverflow(usize),
}

impl fmt::Display for EngineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Gguf(e) => write!(f, "{}", e),
            Self::UnsupportedArchitecture(a) => {
                write!(f, "Unsupported model architecture '{}'. SREE currently implements 'lfm2'.", a)
            }
            Self::UnsupportedQuantization(name, t) => {
                write!(f, "Unsupported quantization '{}' on tensor '{}' (supported: F32, Q4_K, Q6_K)", t, name)
            }
            Self::InvalidDimensions(msg) => write!(f, "Invalid model dimensions: {}", msg),
            Self::ContextOverflow(max) => write!(f, "Context window limit reached ({} tokens)", max),
        }
    }
}

impl From<GgufError> for EngineError {
    fn from(e: GgufError) -> Self {
        Self::Gguf(e)
    }
}

impl Lfm2Model {
    pub fn load(path: &Path) -> Result<(Self, Duration), EngineError> {
        let t0 = Instant::now();
        let gguf = GgufFile::open(path)?;

        let arch = gguf.architecture().to_string();
        if arch != "lfm2" {
            return Err(EngineError::UnsupportedArchitecture(arch));
        }

        // Validate that all tensor quantization types are supported
        for name in &gguf.tensor_order {
            let info = &gguf.tensors[name];
            if !info.ggml_type.is_supported() {
                return Err(EngineError::UnsupportedQuantization(
                    name.clone(),
                    info.ggml_type.name().to_string(),
                ));
            }
        }

        let n_layers = gguf
            .get_usize("lfm2.block_count")
            .ok_or_else(|| GgufError::MissingMetadata("lfm2.block_count".to_string()))?;
        let n_embd = gguf
            .get_usize("lfm2.embedding_length")
            .ok_or_else(|| GgufError::MissingMetadata("lfm2.embedding_length".to_string()))?;
        let n_ff = gguf
            .get_usize("lfm2.feed_forward_length")
            .ok_or_else(|| GgufError::MissingMetadata("lfm2.feed_forward_length".to_string()))?;
        let n_heads = gguf
            .get_usize("lfm2.attention.head_count")
            .ok_or_else(|| GgufError::MissingMetadata("lfm2.attention.head_count".to_string()))?;
        let vocab_size = gguf
            .get_usize("lfm2.vocab_size")
            .ok_or_else(|| GgufError::MissingMetadata("lfm2.vocab_size".to_string()))?;
        let max_context_train = gguf.get_usize("lfm2.context_length").unwrap_or(4096);
        let rope_freq_base = gguf.get_f32("lfm2.rope.freq_base").unwrap_or(1_000_000.0);
        let rms_norm_eps = gguf.get_f32("lfm2.attention.layer_norm_rms_epsilon").unwrap_or(1e-5);
        let shortconv_l_cache = gguf.get_usize("lfm2.shortconv.l_cache").unwrap_or(3);

        if n_heads == 0 || n_embd % n_heads != 0 {
            return Err(EngineError::InvalidDimensions(
                "embedding_length must be divisible by head_count".to_string(),
            ));
        }
        let head_dim = n_embd / n_heads;

        let head_count_kv: Vec<usize> = match gguf.get_meta("lfm2.attention.head_count_kv") {
            Some(v) => {
                if let Some(arr) = v.as_array() {
                    arr.iter().map(|x| x.as_usize().unwrap_or(0)).collect()
                } else if let Some(n) = v.as_usize() {
                    vec![n; n_layers]
                } else {
                    return Err(EngineError::InvalidDimensions("Invalid head_count_kv metadata".to_string()));
                }
            }
            None => vec![0; n_layers],
        };

        if head_count_kv.len() != n_layers {
            return Err(EngineError::InvalidDimensions(format!(
                "head_count_kv length ({}) != block_count ({})",
                head_count_kv.len(),
                n_layers
            )));
        }

        let tokenizer = Tokenizer::from_gguf(&gguf)?;

        let tok_info = gguf.tensor_info("token_embd.weight")?;
        let token_embd = WeightRef::from_info(tok_info);
        let has_output_weight = gguf.tensors.contains_key("output.weight");
        let output_weight = if has_output_weight {
            WeightRef::from_info(gguf.tensor_info("output.weight")?)
        } else {
            token_embd.clone()
        };

        let norm_info = gguf.tensor_info("token_embd_norm.weight")?;
        let token_embd_norm = read_f32_vec(gguf.tensor_bytes(norm_info));

        let mut layers = Vec::with_capacity(n_layers);
        let mut n_attn_layers = 0usize;
        let mut n_conv_layers = 0usize;

        for l in 0..n_layers {
            let attn_norm_info = gguf.tensor_info(&format!("blk.{}.attn_norm.weight", l))?;
            let attn_norm = read_f32_vec(gguf.tensor_bytes(attn_norm_info));

            let ffn_norm_info = gguf.tensor_info(&format!("blk.{}.ffn_norm.weight", l))?;
            let ffn_norm = read_f32_vec(gguf.tensor_bytes(ffn_norm_info));

            let ffn_gate = WeightRef::from_info(gguf.tensor_info(&format!("blk.{}.ffn_gate.weight", l))?);
            let ffn_up = WeightRef::from_info(gguf.tensor_info(&format!("blk.{}.ffn_up.weight", l))?);
            let ffn_down = WeightRef::from_info(gguf.tensor_info(&format!("blk.{}.ffn_down.weight", l))?);

            let kv_heads = head_count_kv[l];
            let op = if kv_heads == 0 {
                let conv_info = gguf.tensor_info(&format!("blk.{}.shortconv.conv.weight", l))?;
                let conv_w = read_f32_vec(gguf.tensor_bytes(conv_info));
                let in_proj = WeightRef::from_info(gguf.tensor_info(&format!("blk.{}.shortconv.in_proj.weight", l))?);
                let out_proj = WeightRef::from_info(gguf.tensor_info(&format!("blk.{}.shortconv.out_proj.weight", l))?);
                let idx = n_conv_layers;
                n_conv_layers += 1;
                BlockOperator::ShortConv {
                    conv_w,
                    in_proj,
                    out_proj,
                    cache_idx: idx,
                }
            } else {
                let q_proj = WeightRef::from_info(gguf.tensor_info(&format!("blk.{}.attn_q.weight", l))?);
                let k_proj = WeightRef::from_info(gguf.tensor_info(&format!("blk.{}.attn_k.weight", l))?);
                let v_proj = WeightRef::from_info(gguf.tensor_info(&format!("blk.{}.attn_v.weight", l))?);
                let out_proj = WeightRef::from_info(gguf.tensor_info(&format!("blk.{}.attn_output.weight", l))?);
                let q_norm = read_f32_vec(gguf.tensor_bytes(gguf.tensor_info(&format!("blk.{}.attn_q_norm.weight", l))?));
                let k_norm = read_f32_vec(gguf.tensor_bytes(gguf.tensor_info(&format!("blk.{}.attn_k_norm.weight", l))?));
                let idx = n_attn_layers;
                n_attn_layers += 1;
                BlockOperator::Attention {
                    n_kv_heads: kv_heads,
                    q_proj,
                    k_proj,
                    v_proj,
                    out_proj,
                    q_norm,
                    k_norm,
                    cache_idx: idx,
                }
            };

            layers.push(LayerWeights {
                attn_norm,
                op,
                ffn_norm,
                ffn_gate,
                ffn_up,
                ffn_down,
            });
        }

        let config = ModelConfig {
            architecture: arch,
            name: gguf.model_name().to_string(),
            n_layers,
            n_embd,
            n_ff,
            n_heads,
            head_dim,
            head_count_kv,
            vocab_size,
            max_context_train,
            rope_freq_base,
            rms_norm_eps,
            shortconv_l_cache,
            has_output_weight,
        };

        let load_time = t0.elapsed();
        Ok((
            Self {
                gguf,
                config,
                tokenizer,
                token_embd,
                output_weight,
                token_embd_norm,
                layers,
                n_attn_layers,
                n_conv_layers,
            },
            load_time,
        ))
    }

    pub fn new_state(&self, context_length: usize) -> InferenceState {
        let c = &self.config;
        let ctx = context_length.max(128).min(c.max_context_train);
        let max_kv_heads = c.head_count_kv.iter().copied().max().unwrap_or(8).max(1);
        let kv_dim = max_kv_heads * c.head_dim;
        let half_dim = c.head_dim / 2;

        // Precompute RoPE inverse frequencies (cos, sin) table up to `ctx`
        let mut rope_cos = Vec::with_capacity(ctx * half_dim);
        let mut rope_sin = Vec::with_capacity(ctx * half_dim);
        for pos in 0..ctx {
            for i in 0..half_dim {
                let freq = 1.0f32 / c.rope_freq_base.powf((2 * i) as f32 / c.head_dim as f32);
                let angle = (pos as f32) * freq;
                rope_cos.push(angle.cos());
                rope_sin.push(angle.sin());
            }
        }

        let k_cache = (0..self.n_attn_layers)
            .map(|_| vec![0.0f32; ctx * kv_dim])
            .collect();
        let v_cache = (0..self.n_attn_layers)
            .map(|_| vec![0.0f32; ctx * kv_dim])
            .collect();
        let conv_hist = c.shortconv_l_cache.saturating_sub(1);
        let conv_state = (0..self.n_conv_layers)
            .map(|_| vec![0.0f32; conv_hist * c.n_embd])
            .collect();

        InferenceState {
            context_length: ctx,
            pos: 0,
            x: vec![0.0f32; c.n_embd],
            xb: vec![0.0f32; c.n_embd],
            xb2: vec![0.0f32; c.n_embd],
            bcx: vec![0.0f32; c.n_embd * 3],
            conv_y: vec![0.0f32; c.n_embd],
            q: vec![0.0f32; c.n_embd],
            k: vec![0.0f32; kv_dim],
            v: vec![0.0f32; kv_dim],
            att_scores: vec![0.0f32; ctx],
            att_out: vec![0.0f32; c.n_embd],
            gate: vec![0.0f32; c.n_ff],
            up: vec![0.0f32; c.n_ff],
            ffn_out: vec![0.0f32; c.n_embd],
            logits: vec![0.0f32; c.vocab_size],
            rope_cos,
            rope_sin,
            k_cache,
            v_cache,
            conv_state,
            tokens: Vec::with_capacity(ctx),
        }
    }

    pub fn kv_cache_bytes(&self, context_length: usize) -> usize {
        let c = &self.config;
        let max_kv_heads = c.head_count_kv.iter().copied().max().unwrap_or(8);
        let kv_dim = max_kv_heads * c.head_dim;
        let attn_bytes = self.n_attn_layers * 2 * context_length * kv_dim * 4;
        let conv_hist = c.shortconv_l_cache.saturating_sub(1);
        let conv_bytes = self.n_conv_layers * conv_hist * c.n_embd * 4;
        attn_bytes + conv_bytes
    }

    #[inline]
    fn weight_slice(&self, w: &WeightRef) -> &[u8] {
        // Safety bounds already verified during GgufFile::open
        let base = self.tensor_raw_slice(w.offset, w.byte_len);
        base
    }

    #[inline]
    fn tensor_raw_slice(&self, offset: usize, len: usize) -> &[u8] {
        // Re-use GgufFile's safe TensorInfo slicing helper
        let info = TensorInfo {
            name: String::new(),
            dims: Vec::new(),
            ggml_type: GgmlType::F32,
            offset,
            byte_len: len,
        };
        self.gguf.tensor_bytes(&info)
    }

    /// Perform a lightweight initialization check (one embedding decode) to ensure
    /// the mapped tensor data is readable and finite before reporting READY.
    pub fn verify_ready(&self) -> Result<(), EngineError> {
        let mut buf = vec![0.0f32; self.config.n_embd];
        let emb_bytes = self.weight_slice(&self.token_embd);
        dequant_row(
            emb_bytes,
            self.token_embd.ggml_type,
            self.tokenizer.bos_token_id as usize,
            self.config.n_embd,
            &mut buf,
        );
        if buf.iter().any(|v| !v.is_finite()) {
            return Err(EngineError::InvalidDimensions(
                "Embedding self-check produced non-finite values".to_string(),
            ));
        }
        Ok(())
    }

    /// Forward pass for a single token at position `state.pos`.
    /// When `compute_logits` is false (prompt prefill tokens before the last token),
    /// skips the expensive vocabulary output projection for much faster time-to-first-token!
    pub fn forward(
        &self,
        token: u32,
        state: &mut InferenceState,
        compute_logits: bool,
        n_threads: usize,
    ) -> Result<(), EngineError> {
        let c = &self.config;
        let pos = state.pos;
        if pos >= state.context_length {
            return Err(EngineError::ContextOverflow(state.context_length));
        }

        let tok_id = (token as usize).min(c.vocab_size - 1);
        let emb_bytes = self.weight_slice(&self.token_embd);
        dequant_row(emb_bytes, self.token_embd.ggml_type, tok_id, c.n_embd, &mut state.x);

        let eps = c.rms_norm_eps;
        let l_cache = c.shortconv_l_cache;
        let conv_hist = l_cache.saturating_sub(1);

        for layer in &self.layers {
            // 1. Pre-operator RMSNorm
            rms_norm(&mut state.xb, &state.x, &layer.attn_norm, eps);

            // 2. Hybrid operator: ShortConv OR Grouped-Query Attention
            match &layer.op {
                BlockOperator::ShortConv {
                    conv_w,
                    in_proj,
                    out_proj,
                    cache_idx,
                } => {
                    let in_bytes = self.weight_slice(in_proj);
                    matvec(
                        &mut state.bcx,
                        in_bytes,
                        in_proj.ggml_type,
                        &state.xb,
                        in_proj.rows,
                        in_proj.cols,
                        n_threads,
                    );

                    // LFM2 in_proj output layout: [B, C, x] each of length d_model
                    let d = c.n_embd;
                    let b_slice = &state.bcx[0..d];
                    let c_slice = &state.bcx[d..2 * d];
                    let x_slice = &state.bcx[2 * d..3 * d];

                    let cstate = &mut state.conv_state[*cache_idx];
                    // Depthwise causal 1D conv (kernel = l_cache = 3)
                    for i in 0..d {
                        let bx = b_slice[i] * x_slice[i];
                        let w_off = i * l_cache;
                        let mut acc = conv_w[w_off + l_cache - 1] * bx;
                        for k in 0..conv_hist {
                            acc += conv_w[w_off + k] * cstate[k * d + i];
                        }
                        // Shift state window left and append current bx
                        if conv_hist >= 2 {
                            for k in 0..conv_hist - 1 {
                                cstate[k * d + i] = cstate[(k + 1) * d + i];
                            }
                        }
                        if conv_hist >= 1 {
                            cstate[(conv_hist - 1) * d + i] = bx;
                        }
                        state.conv_y[i] = c_slice[i] * acc;
                    }

                    let out_bytes = self.weight_slice(out_proj);
                    matvec(
                        &mut state.xb2,
                        out_bytes,
                        out_proj.ggml_type,
                        &state.conv_y,
                        out_proj.rows,
                        out_proj.cols,
                        n_threads,
                    );
                }
                BlockOperator::Attention {
                    n_kv_heads,
                    q_proj,
                    k_proj,
                    v_proj,
                    out_proj,
                    q_norm,
                    k_norm,
                    cache_idx,
                } => {
                    let head_dim = c.head_dim;
                    let n_heads = c.n_heads;
                    let kv_heads = *n_kv_heads;
                    let kv_dim = kv_heads * head_dim;
                    let gqa_ratio = n_heads / kv_heads;
                    let half_dim = head_dim / 2;

                    matvec(
                        &mut state.q,
                        self.weight_slice(q_proj),
                        q_proj.ggml_type,
                        &state.xb,
                        q_proj.rows,
                        q_proj.cols,
                        n_threads,
                    );
                    matvec(
                        &mut state.k[..kv_dim],
                        self.weight_slice(k_proj),
                        k_proj.ggml_type,
                        &state.xb,
                        k_proj.rows,
                        k_proj.cols,
                        n_threads,
                    );
                    matvec(
                        &mut state.v[..kv_dim],
                        self.weight_slice(v_proj),
                        v_proj.ggml_type,
                        &state.xb,
                        v_proj.rows,
                        v_proj.cols,
                        n_threads,
                    );

                    // Per-head Q/K RMSNorm + NeoX (split-half) RoPE
                    let cos_row = &state.rope_cos[pos * half_dim..(pos + 1) * half_dim];
                    let sin_row = &state.rope_sin[pos * half_dim..(pos + 1) * half_dim];

                    for h in 0..n_heads {
                        let qh = &mut state.q[h * head_dim..(h + 1) * head_dim];
                        rms_norm_inplace(qh, q_norm, eps);
                        for i in 0..half_dim {
                            let x0 = qh[i];
                            let x1 = qh[i + half_dim];
                            let cs = cos_row[i];
                            let sn = sin_row[i];
                            qh[i] = x0 * cs - x1 * sn;
                            qh[i + half_dim] = x0 * sn + x1 * cs;
                        }
                    }

                    for h in 0..kv_heads {
                        let kh = &mut state.k[h * head_dim..(h + 1) * head_dim];
                        rms_norm_inplace(kh, k_norm, eps);
                        for i in 0..half_dim {
                            let x0 = kh[i];
                            let x1 = kh[i + half_dim];
                            let cs = cos_row[i];
                            let sn = sin_row[i];
                            kh[i] = x0 * cs - x1 * sn;
                            kh[i + half_dim] = x0 * sn + x1 * cs;
                        }
                    }

                    // Store K, V into cache at `pos`
                    let k_dst = &mut state.k_cache[*cache_idx][pos * kv_dim..(pos + 1) * kv_dim];
                    k_dst.copy_from_slice(&state.k[..kv_dim]);
                    let v_dst = &mut state.v_cache[*cache_idx][pos * kv_dim..(pos + 1) * kv_dim];
                    v_dst.copy_from_slice(&state.v[..kv_dim]);

                    // Grouped-Query Attention over positions 0..=pos
                    let k_all = &state.k_cache[*cache_idx];
                    let v_all = &state.v_cache[*cache_idx];
                    let scale = 1.0f32 / (head_dim as f32).sqrt();
                    let seq_len = pos + 1;

                    for h in 0..n_heads {
                        let kv_h = h / gqa_ratio;
                        let qh = &state.q[h * head_dim..(h + 1) * head_dim];
                        let scores = &mut state.att_scores[..seq_len];

                        for t in 0..seq_len {
                            let kh = &k_all[t * kv_dim + kv_h * head_dim..t * kv_dim + (kv_h + 1) * head_dim];
                            let mut dot = 0.0f32;
                            for i in 0..head_dim {
                                dot += qh[i] * kh[i];
                            }
                            scores[t] = dot * scale;
                        }

                        softmax_inplace(scores);

                        let oh = &mut state.att_out[h * head_dim..(h + 1) * head_dim];
                        oh.fill(0.0);
                        for t in 0..seq_len {
                            let w = scores[t];
                            let vh = &v_all[t * kv_dim + kv_h * head_dim..t * kv_dim + (kv_h + 1) * head_dim];
                            for i in 0..head_dim {
                                oh[i] += w * vh[i];
                            }
                        }
                    }

                    matvec(
                        &mut state.xb2,
                        self.weight_slice(out_proj),
                        out_proj.ggml_type,
                        &state.att_out,
                        out_proj.rows,
                        out_proj.cols,
                        n_threads,
                    );
                }
            }

            // 3. Residual add
            for i in 0..c.n_embd {
                state.x[i] += state.xb2[i];
            }

            // 4. FFN RMSNorm + SwiGLU
            rms_norm(&mut state.xb, &state.x, &layer.ffn_norm, eps);
            matvec(
                &mut state.gate,
                self.weight_slice(&layer.ffn_gate),
                layer.ffn_gate.ggml_type,
                &state.xb,
                layer.ffn_gate.rows,
                layer.ffn_gate.cols,
                n_threads,
            );
            matvec(
                &mut state.up,
                self.weight_slice(&layer.ffn_up),
                layer.ffn_up.ggml_type,
                &state.xb,
                layer.ffn_up.rows,
                layer.ffn_up.cols,
                n_threads,
            );
            for i in 0..c.n_ff {
                state.gate[i] = silu(state.gate[i]) * state.up[i];
            }
            matvec(
                &mut state.ffn_out,
                self.weight_slice(&layer.ffn_down),
                layer.ffn_down.ggml_type,
                &state.gate,
                layer.ffn_down.rows,
                layer.ffn_down.cols,
                n_threads,
            );

            // 5. Residual add
            for i in 0..c.n_embd {
                state.x[i] += state.ffn_out[i];
            }
        }

        state.pos += 1;
        state.tokens.push(token);

        if compute_logits {
            rms_norm(&mut state.xb, &state.x, &self.token_embd_norm, eps);
            matvec(
                &mut state.logits,
                self.weight_slice(&self.output_weight),
                self.output_weight.ggml_type,
                &state.xb,
                self.output_weight.rows,
                self.output_weight.cols,
                n_threads,
            );
        }

        Ok(())
    }
}

impl InferenceState {
    pub fn reset(&mut self) {
        self.pos = 0;
        self.tokens.clear();
        for c in &mut self.conv_state {
            c.fill(0.0);
        }
    }
}

/// Format a conversation history into the LFM2 ChatML prompt format.
pub fn format_chat_prompt(system_prompt: &str, messages: &[ChatMessage]) -> String {
    let mut prompt = String::new();
    if !system_prompt.trim().is_empty() {
        prompt.push_str("<|im_start|>system\n");
        prompt.push_str(system_prompt.trim());
        prompt.push_str("<|im_end|>\n");
    }
    for msg in messages {
        prompt.push_str("<|im_start|>");
        prompt.push_str(&msg.role);
        prompt.push('\n');
        prompt.push_str(&msg.content);
        prompt.push_str("<|im_end|>\n");
    }
    prompt.push_str("<|im_start|>assistant\n");
    prompt
}

/// Generation timing summary.
#[derive(Debug, Clone, Copy)]
pub struct GenerationStats {
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub generated_tokens: usize,
    pub prefill_time: Duration,
    pub decode_time: Duration,
    pub first_token_latency: Duration,
    pub interrupted: bool,
}

impl GenerationStats {
    pub fn tokens_per_sec(&self) -> f64 {
        let secs = self.decode_time.as_secs_f64();
        if secs > 0.0 && self.generated_tokens > 0 {
            self.generated_tokens as f64 / secs
        } else {
            0.0
        }
    }
}

/// Convenience helper to generate a full response with streaming callback and Ctrl+C abort flag.
pub fn generate_stream<F>(
    model: &mut Lfm2Model,
    state: &mut InferenceState,
    prompt_tokens: &[u32],
    max_tokens: usize,
    sampler: &mut crate::sampling::Sampler,
    params: &crate::sampling::SamplingParams,
    n_threads: usize,
    cancel_flag: &AtomicBool,
    mut on_text: F,
) -> Result<(String, GenerationStats), EngineError>
where
    F: FnMut(&str),
{
    let t_start = Instant::now();
    let mut interrupted = false;

    if prompt_tokens.is_empty() {
        return Ok((
            String::new(),
            GenerationStats {
                prompt_tokens: 0,
                cached_tokens: 0,
                generated_tokens: 0,
                prefill_time: Duration::ZERO,
                decode_time: Duration::ZERO,
                first_token_latency: Duration::ZERO,
                interrupted: false,
            },
        ));
    }

    // Reuse KV + ShortConv cache when the new prompt strictly extends the existing state.
    let cached_tokens = if !state.tokens.is_empty()
        && prompt_tokens.len() > state.tokens.len()
        && prompt_tokens[..state.tokens.len()] == state.tokens[..]
    {
        state.tokens.len()
    } else {
        state.reset();
        0
    };

    // Prefill only uncached prompt tokens (compute logits only on the final token)
    for (i, &tok) in prompt_tokens[cached_tokens..].iter().enumerate() {
        if cancel_flag.load(Ordering::Relaxed) {
            interrupted = true;
            break;
        }
        let is_last = cached_tokens + i + 1 == prompt_tokens.len();
        model.forward(tok, state, is_last, n_threads)?;
    }

    let prefill_time = t_start.elapsed();
    let mut first_token_latency = prefill_time;
    let mut full_output = String::new();
    let mut generated_tokens = 0usize;

    if interrupted {
        return Ok((
            full_output,
            GenerationStats {
                prompt_tokens: prompt_tokens.len(),
                cached_tokens,
                generated_tokens: 0,
                prefill_time,
                decode_time: Duration::ZERO,
                first_token_latency,
                interrupted: true,
            },
        ));
    }

    model.tokenizer.reset_stream();
    let t_decode = Instant::now();
    let mut next_tok = sampler.sample(&mut state.logits, &state.tokens, params);
    let token_limit = if max_tokens == 0 {
        state.context_length.saturating_sub(state.pos)
    } else {
        max_tokens
    };

    for step in 0..token_limit {
        if cancel_flag.load(Ordering::Relaxed) {
            interrupted = true;
            break;
        }
        if model.tokenizer.is_stop_token(next_tok) {
            break;
        }

        if step == 0 {
            first_token_latency = t_start.elapsed();
        }

        let piece = model.tokenizer.decode_token_stream(next_tok);
        if !piece.is_empty() {
            on_text(&piece);
            full_output.push_str(&piece);
        }
        generated_tokens += 1;

        if step + 1 >= token_limit || state.pos >= state.context_length {
            break;
        }

        model.forward(next_tok, state, true, n_threads)?;
        next_tok = sampler.sample(&mut state.logits, &state.tokens, params);
    }

    let decode_time = t_decode.elapsed();
    Ok((
        full_output,
        GenerationStats {
            prompt_tokens: prompt_tokens.len(),
            cached_tokens,
            generated_tokens,
            prefill_time,
            decode_time,
            first_token_latency,
            interrupted,
        },
    ))
}
