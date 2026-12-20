//! Token sampling algorithms: Temperature, Top-K, Top-P (nucleus),
//! Repetition penalty, Frequency penalty, and greedy argmax.

#[derive(Debug, Clone)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub repeat_penalty: f32,
    pub frequency_penalty: f32,
    pub repeat_last_n: usize,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.7,
            top_k: 40,
            top_p: 0.9,
            repeat_penalty: 1.1,
            frequency_penalty: 0.0,
            repeat_last_n: 128,
        }
    }
}

pub struct Sampler {
    rng_state: u64,
    candidates: Vec<(u32, f32)>,
}

impl Sampler {
    pub fn new(seed: u64) -> Self {
        let s = if seed == 0 { 0x9e37_79b9_7f4a_7c15 } else { seed };
        Self {
            rng_state: s,
            candidates: Vec::with_capacity(256),
        }
    }

    #[inline]
    fn next_f32(&mut self) -> f32 {
        // xorshift64*
        let mut x = self.rng_state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.rng_state = x;
        let v = x.wrapping_mul(0x2545_f491_4f6c_dd1d);
        ((v >> 40) as f32) / ((1u32 << 24) as f32)
    }

    pub fn sample(
        &mut self,
        logits: &mut [f32],
        recent_tokens: &[u32],
        params: &SamplingParams,
    ) -> u32 {
        // Apply repetition and frequency penalties over the recent window
        let window_start = recent_tokens.len().saturating_sub(params.repeat_last_n);
        let window = &recent_tokens[window_start..];

        if params.repeat_penalty > 1.0 || params.frequency_penalty > 0.0 {
            let mut counts: Vec<(u32, u32)> = Vec::new();
            for &tok in window {
                if let Some(entry) = counts.iter_mut().find(|(id, _)| *id == tok) {
                    entry.1 += 1;
                } else {
                    counts.push((tok, 1));
                }
            }
            for (tok, count) in counts {
                let idx = tok as usize;
                if idx < logits.len() {
                    if params.repeat_penalty > 1.0 {
                        if logits[idx] > 0.0 {
                            logits[idx] /= params.repeat_penalty;
                        } else {
                            logits[idx] *= params.repeat_penalty;
                        }
                    }
                    if params.frequency_penalty > 0.0 {
                        logits[idx] -= params.frequency_penalty * (count as f32);
                    }
                }
            }
        }

        // Greedy decoding when temperature <= 0
        if params.temperature <= 1e-5 {
            let mut best_id = 0u32;
            let mut best_val = f32::NEG_INFINITY;
            for (i, &v) in logits.iter().enumerate() {
                if v > best_val {
                    best_val = v;
                    best_id = i as u32;
                }
            }
            return best_id;
        }

        let inv_temp = 1.0 / params.temperature;
        self.candidates.clear();
        self.candidates.reserve(logits.len());
        for (i, &v) in logits.iter().enumerate() {
            self.candidates.push((i as u32, v * inv_temp));
        }

        // Sort descending by logit value (partial sort when top_k is small)
        let k = if params.top_k > 0 && params.top_k < self.candidates.len() {
            params.top_k
        } else {
            self.candidates.len()
        };

        if k < self.candidates.len() {
            self.candidates
                .select_nth_unstable_by(k, |a, b| b.1.total_cmp(&a.1));
            self.candidates.truncate(k);
        }
        self.candidates.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));

        // Softmax over top-k candidates
        let max_logit = self.candidates[0].1;
        let mut sum = 0.0f32;
        for c in self.candidates.iter_mut() {
            c.1 = (c.1 - max_logit).exp();
            sum += c.1;
        }
        let inv_sum = 1.0 / sum;
        for c in self.candidates.iter_mut() {
            c.1 *= inv_sum;
        }

        // Top-P (nucleus) truncation
        if params.top_p > 0.0 && params.top_p < 1.0 {
            let mut cumulative = 0.0f32;
            let mut cutoff = self.candidates.len();
            for (i, c) in self.candidates.iter().enumerate() {
                cumulative += c.1;
                if cumulative >= params.top_p {
                    cutoff = i + 1;
                    break;
                }
            }
            self.candidates.truncate(cutoff.max(1));
            let renorm: f32 = self.candidates.iter().map(|c| c.1).sum();
            let inv_renorm = 1.0 / renorm;
            for c in self.candidates.iter_mut() {
                c.1 *= inv_renorm;
            }
        }

        // Sample from discrete distribution
        let r = self.next_f32();
        let mut cdf = 0.0f32;
        for &(id, p) in &self.candidates {
            cdf += p;
            if r <= cdf {
                return id;
            }
        }
        self.candidates.last().map(|&(id, _)| id).unwrap_or(0)
    }
}
