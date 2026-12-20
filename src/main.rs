//! SREE - Ultra-lightweight standalone local AI CLI.
//! Intelligence That Powers Possibility | powered by HS AI Solutions.

mod cli;
mod config;
mod gguf;
mod gpu;
mod inference;
mod memory;
mod sampling;
mod search;
mod tensor;
mod tokenizer;

fn main() {
    let code = cli::run();
    std::process::exit(code);
}

#[cfg(test)]
mod tests {
    use super::memory::Sha256;
    use super::tensor::{
        dequant_q4_k_block, dequant_q6_k_block, dot_q4_k, dot_q6_k, f16_to_f32, rms_norm,
        softmax_inplace, Q4_K_BLOCK_BYTES, Q6_K_BLOCK_BYTES, QK_K,
    };

    #[test]
    fn test_f16_conversion() {
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xbc00), -1.0);
        assert_eq!(f16_to_f32(0x4000), 2.0);
        assert!((f16_to_f32(0x3800) - 0.5).abs() < 1e-6);
    }

    #[test]
    fn test_q4_k_dot_matches_dequant() {
        let mut block = [0u8; Q4_K_BLOCK_BYTES];
        // d = 1.0 (0x3c00), dmin = 0.5 (0x3800)
        block[0..2].copy_from_slice(&0x3c00u16.to_le_bytes());
        block[2..4].copy_from_slice(&0x3800u16.to_le_bytes());
        for i in 0..12 {
            block[4 + i] = ((i * 5 + 3) & 0x3f) as u8;
        }
        for i in 0..128 {
            block[16 + i] = ((i * 7 + 11) & 0xff) as u8;
        }
        let mut deq = [0.0f32; QK_K];
        dequant_q4_k_block(&block, &mut deq);
        let x: Vec<f32> = (0..QK_K).map(|i| ((i as f32) - 128.0) * 0.01).collect();
        let ref_dot: f32 = deq.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
        let fused = dot_q4_k(&block, &x);
        assert!((ref_dot - fused).abs() < 1e-2, "ref={} fused={}", ref_dot, fused);
    }

    #[test]
    fn test_q6_k_dot_matches_dequant() {
        let mut block = [0u8; Q6_K_BLOCK_BYTES];
        for i in 0..128 {
            block[i] = ((i * 13 + 5) & 0xff) as u8;
        }
        for i in 0..64 {
            block[128 + i] = ((i * 17 + 1) & 0xff) as u8;
        }
        for i in 0..16 {
            block[192 + i] = (i as i8 - 8) as u8;
        }
        // d = 0.5 (0x3800)
        block[208..210].copy_from_slice(&0x3800u16.to_le_bytes());

        let mut deq = [0.0f32; QK_K];
        dequant_q6_k_block(&block, &mut deq);
        let x: Vec<f32> = (0..QK_K).map(|i| ((i as f32) - 100.0) * 0.02).collect();
        let ref_dot: f32 = deq.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
        let fused = dot_q6_k(&block, &x);
        assert!((ref_dot - fused).abs() < 1e-2, "ref={} fused={}", ref_dot, fused);
    }

    #[test]
    fn test_rms_norm_and_softmax() {
        let x = [1.0f32, 2.0, 3.0, 4.0];
        let w = [1.0f32; 4];
        let mut out = [0.0f32; 4];
        rms_norm(&mut out, &x, &w, 1e-5);
        let mean_sq: f32 = out.iter().map(|v| v * v).sum::<f32>() / 4.0;
        assert!((mean_sq - 1.0).abs() < 1e-3);

        let mut s = [1.0f32, 2.0, 3.0];
        softmax_inplace(&mut s);
        let sum: f32 = s.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5);
        assert!(s[2] > s[1] && s[1] > s[0]);
    }

    #[test]
    fn test_sha256_vector() {
        let mut h = Sha256::new();
        h.update(b"abc");
        assert_eq!(
            h.finalize_hex(),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn test_search_parse_and_encode() {
        assert_eq!(super::search::url_encode("rust ai cli"), "rust+ai+cli");
        let sample = r##"
            <a rel="nofollow" class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fdocs">Example &amp; Docs</a>
            <a class="result__snippet" href="#">Fast <b>local</b> AI guide.</a>
        "##;
        let res = super::search::parse_ddg_html(sample, 5);
        assert_eq!(res.len(), 1);
        assert_eq!(res[0].title, "Example & Docs");
        assert_eq!(res[0].url, "https://example.com/docs");
        assert_eq!(res[0].snippet, "Fast local AI guide.");

        assert!(super::search::should_auto_search("who is the CEO of NVIDIA?"));
        assert!(super::search::should_auto_search("when did Rust 1.0 release?"));
        assert!(super::search::should_auto_search("what is the latest news today?"));
        assert!(!super::search::should_auto_search("hello"));
        assert!(!super::search::should_auto_search("write a linked list in C++"));
        assert!(!super::search::should_auto_search("who are you?"));
    }
}
