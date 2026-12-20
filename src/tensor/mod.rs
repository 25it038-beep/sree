//! Native Rust tensor operations and quantized block kernels (F32, Q4_K, Q6_K).
//!
//! Optimized for fast CPU inference with:
//! 1. Runtime-dispatched AVX2 + FMA SIMD kernels (with exact scalar fallback).
//! 2. Persistent reusable worker thread pool (eliminates per-matvec OS thread creation).
//! 3. Zero-allocation hot loops.

use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread;

use crate::gguf::GgmlType;

pub const QK_K: usize = 256;
pub const Q4_K_BLOCK_BYTES: usize = 144;
pub const Q6_K_BLOCK_BYTES: usize = 210;

/// Fast IEEE-754 binary16 (f16) to binary32 (f32) conversion.
#[inline(always)]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let frac = (bits & 0x03ff) as u32;

    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        let mut e = 127 - 15 + 1;
        let mut m = frac;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03ff;
        f32::from_bits(sign | (e << 23) | (m << 13))
    } else if exp == 31 {
        f32::from_bits(sign | 0x7f80_0000 | (frac << 13))
    } else {
        let e = exp + (127 - 15);
        f32::from_bits(sign | (e << 23) | (frac << 13))
    }
}

#[inline(always)]
fn read_f16_le(bytes: &[u8], offset: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([bytes[offset], bytes[offset + 1]]))
}

/// Unpack the 6-bit scale and min for sub-block `j` (0..8) in a Q4_K block.
#[inline(always)]
fn get_scale_min_k4(j: usize, scales: &[u8; 12]) -> (f32, f32) {
    if j < 4 {
        ((scales[j] & 63) as f32, (scales[j + 4] & 63) as f32)
    } else {
        let sc = (scales[j + 4] & 0x0f) | ((scales[j - 4] >> 6) << 4);
        let mn = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
        (sc as f32, mn as f32)
    }
}

/// Dequantize a single Q4_K block (144 bytes -> 256 f32).
#[inline]
pub fn dequant_q4_k_block(block: &[u8], out: &mut [f32]) {
    let d = read_f16_le(block, 0);
    let dmin = read_f16_le(block, 2);
    let scales: &[u8; 12] = block[4..16].try_into().unwrap();
    let qs = &block[16..144];

    let mut out_idx = 0;
    let mut is = 0;
    for q_off in (0..128).step_by(32) {
        let (sc1, m1) = get_scale_min_k4(is, scales);
        let d1 = d * sc1;
        let min1 = dmin * m1;
        let (sc2, m2) = get_scale_min_k4(is + 1, scales);
        let d2 = d * sc2;
        let min2 = dmin * m2;

        for l in 0..32 {
            out[out_idx + l] = d1 * ((qs[q_off + l] & 0x0f) as f32) - min1;
        }
        for l in 0..32 {
            out[out_idx + 32 + l] = d2 * ((qs[q_off + l] >> 4) as f32) - min2;
        }
        out_idx += 64;
        is += 2;
    }
}

/// Dequantize a single Q6_K block (210 bytes -> 256 f32).
#[inline]
pub fn dequant_q6_k_block(block: &[u8], out: &mut [f32]) {
    let ql = &block[0..128];
    let qh = &block[128..192];
    let scales = &block[192..208];
    let d = read_f16_le(block, 208);

    for half in 0..2 {
        let n = half * 128;
        let ql_off = half * 64;
        let qh_off = half * 32;
        let sc_off = half * 8;
        for l in 0..32 {
            let is = l / 16;
            let qh_byte = qh[qh_off + l];
            let ql_lo = ql[ql_off + l];
            let ql_hi = ql[ql_off + l + 32];

            let q1 = ((ql_lo & 0x0f) | ((qh_byte & 3) << 4)) as i32 - 32;
            let q2 = ((ql_hi & 0x0f) | (((qh_byte >> 2) & 3) << 4)) as i32 - 32;
            let q3 = ((ql_lo >> 4) | (((qh_byte >> 4) & 3) << 4)) as i32 - 32;
            let q4 = ((ql_hi >> 4) | (((qh_byte >> 6) & 3) << 4)) as i32 - 32;

            out[n + l] = d * (scales[sc_off + is] as i8 as f32) * (q1 as f32);
            out[n + l + 32] = d * (scales[sc_off + is + 2] as i8 as f32) * (q2 as f32);
            out[n + l + 64] = d * (scales[sc_off + is + 4] as i8 as f32) * (q3 as f32);
            out[n + l + 96] = d * (scales[sc_off + is + 6] as i8 as f32) * (q4 as f32);
        }
    }
}

/// Scalar fallback dot product for Q4_K.
#[inline]
pub fn dot_q4_k_scalar(row: &[u8], x: &[f32]) -> f32 {
    let n_blocks = x.len() / QK_K;
    let mut total = 0.0f32;
    for b in 0..n_blocks {
        let block = &row[b * Q4_K_BLOCK_BYTES..(b + 1) * Q4_K_BLOCK_BYTES];
        let d = read_f16_le(block, 0);
        let dmin = read_f16_le(block, 2);
        let scales: &[u8; 12] = block[4..16].try_into().unwrap();
        let qs = &block[16..144];
        let xb = &x[b * QK_K..(b + 1) * QK_K];

        let mut acc_scale = 0.0f32;
        let mut acc_min = 0.0f32;
        let mut is = 0;
        let mut x_off = 0;

        for q_off in (0..128).step_by(32) {
            let (sc1, m1) = get_scale_min_k4(is, scales);
            let (sc2, m2) = get_scale_min_k4(is + 1, scales);

            let mut sum_qx1 = 0.0f32;
            let mut sum_x1 = 0.0f32;
            let mut sum_qx2 = 0.0f32;
            let mut sum_x2 = 0.0f32;

            for l in 0..32 {
                let q = qs[q_off + l];
                let x1 = xb[x_off + l];
                let x2 = xb[x_off + 32 + l];
                sum_qx1 += ((q & 0x0f) as f32) * x1;
                sum_x1 += x1;
                sum_qx2 += ((q >> 4) as f32) * x2;
                sum_x2 += x2;
            }

            acc_scale += sc1 * sum_qx1 + sc2 * sum_qx2;
            acc_min += m1 * sum_x1 + m2 * sum_x2;
            x_off += 64;
            is += 2;
        }
        total += d * acc_scale - dmin * acc_min;
    }
    total
}

/// Scalar fallback dot product for Q6_K.
#[inline]
pub fn dot_q6_k_scalar(row: &[u8], x: &[f32]) -> f32 {
    let n_blocks = x.len() / QK_K;
    let mut total = 0.0f32;
    for b in 0..n_blocks {
        let block = &row[b * Q6_K_BLOCK_BYTES..(b + 1) * Q6_K_BLOCK_BYTES];
        let ql = &block[0..128];
        let qh = &block[128..192];
        let scales = &block[192..208];
        let d = read_f16_le(block, 208);
        let xb = &x[b * QK_K..(b + 1) * QK_K];

        let mut block_sum = 0.0f32;
        for half in 0..2 {
            let n = half * 128;
            let ql_off = half * 64;
            let qh_off = half * 32;
            let sc_off = half * 8;

            let s0 = scales[sc_off] as i8 as f32;
            let s1 = scales[sc_off + 1] as i8 as f32;
            let s2 = scales[sc_off + 2] as i8 as f32;
            let s3 = scales[sc_off + 3] as i8 as f32;
            let s4 = scales[sc_off + 4] as i8 as f32;
            let s5 = scales[sc_off + 5] as i8 as f32;
            let s6 = scales[sc_off + 6] as i8 as f32;
            let s7 = scales[sc_off + 7] as i8 as f32;

            let mut a0 = 0.0f32;
            let mut a1 = 0.0f32;
            let mut a2 = 0.0f32;
            let mut a3 = 0.0f32;
            let mut a4 = 0.0f32;
            let mut a5 = 0.0f32;
            let mut a6 = 0.0f32;
            let mut a7 = 0.0f32;

            for l in 0..16 {
                let qh_b = qh[qh_off + l];
                let ql_lo = ql[ql_off + l];
                let ql_hi = ql[ql_off + l + 32];
                a0 += (((ql_lo & 0x0f) | ((qh_b & 3) << 4)) as i32 - 32) as f32 * xb[n + l];
                a2 += (((ql_hi & 0x0f) | (((qh_b >> 2) & 3) << 4)) as i32 - 32) as f32 * xb[n + l + 32];
                a4 += (((ql_lo >> 4) | (((qh_b >> 4) & 3) << 4)) as i32 - 32) as f32 * xb[n + l + 64];
                a6 += (((ql_hi >> 4) | (((qh_b >> 6) & 3) << 4)) as i32 - 32) as f32 * xb[n + l + 96];
            }
            for l in 16..32 {
                let qh_b = qh[qh_off + l];
                let ql_lo = ql[ql_off + l];
                let ql_hi = ql[ql_off + l + 32];
                a1 += (((ql_lo & 0x0f) | ((qh_b & 3) << 4)) as i32 - 32) as f32 * xb[n + l];
                a3 += (((ql_hi & 0x0f) | (((qh_b >> 2) & 3) << 4)) as i32 - 32) as f32 * xb[n + l + 32];
                a5 += (((ql_lo >> 4) | (((qh_b >> 4) & 3) << 4)) as i32 - 32) as f32 * xb[n + l + 64];
                a7 += (((ql_hi >> 4) | (((qh_b >> 6) & 3) << 4)) as i32 - 32) as f32 * xb[n + l + 96];
            }
            block_sum += s0 * a0 + s1 * a1 + s2 * a2 + s3 * a3 + s4 * a4 + s5 * a5 + s6 * a6 + s7 * a7;
        }
        total += d * block_sum;
    }
    total
}

// ---------- AVX2 + FMA accelerated kernels (x86_64) ----------

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn hsum_m256(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q4_k_avx2(row: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;

    let n_blocks = x.len() / QK_K;
    let mask_lo = _mm256_set1_epi32(0x0f);
    let mut total_v = _mm256_setzero_ps();
    let row_ptr = row.as_ptr();
    let x_ptr = x.as_ptr();

    for b in 0..n_blocks {
        let bp = row_ptr.add(b * Q4_K_BLOCK_BYTES);
        let d = f16_to_f32(u16::from_le_bytes([*bp, *bp.add(1)]));
        let dmin = f16_to_f32(u16::from_le_bytes([*bp.add(2), *bp.add(3)]));
        let v_d = _mm256_set1_ps(d);
        let v_neg_dmin = _mm256_set1_ps(-dmin);
        let scales: &[u8; 12] = &*(bp.add(4) as *const [u8; 12]);
        let qp = bp.add(16);
        let xp = x_ptr.add(b * QK_K);

        let mut acc_scale = _mm256_setzero_ps();
        let mut acc_min = _mm256_setzero_ps();

        for chunk in 0..4 {
            let is = chunk * 2;
            let (sc1, m1) = get_scale_min_k4(is, scales);
            let (sc2, m2) = get_scale_min_k4(is + 1, scales);
            let v_sc1 = _mm256_set1_ps(sc1);
            let v_m1 = _mm256_set1_ps(m1);
            let v_sc2 = _mm256_set1_ps(sc2);
            let v_m2 = _mm256_set1_ps(m2);

            let q_base = qp.add(chunk * 32);
            let x1_base = xp.add(chunk * 64);
            let x2_base = xp.add(chunk * 64 + 32);

            let mut sum_qx1 = _mm256_setzero_ps();
            let mut sum_x1 = _mm256_setzero_ps();
            let mut sum_qx2 = _mm256_setzero_ps();
            let mut sum_x2 = _mm256_setzero_ps();

            for g in 0..4 {
                let q8 = _mm_loadl_epi64(q_base.add(g * 8) as *const __m128i);
                let q32 = _mm256_cvtepu8_epi32(q8);
                let q_lo = _mm256_cvtepi32_ps(_mm256_and_si256(q32, mask_lo));
                let q_hi = _mm256_cvtepi32_ps(_mm256_srli_epi32(q32, 4));

                let xv1 = _mm256_loadu_ps(x1_base.add(g * 8));
                let xv2 = _mm256_loadu_ps(x2_base.add(g * 8));

                sum_qx1 = _mm256_fmadd_ps(q_lo, xv1, sum_qx1);
                sum_x1 = _mm256_add_ps(xv1, sum_x1);
                sum_qx2 = _mm256_fmadd_ps(q_hi, xv2, sum_qx2);
                sum_x2 = _mm256_add_ps(xv2, sum_x2);
            }

            acc_scale = _mm256_fmadd_ps(v_sc1, sum_qx1, acc_scale);
            acc_scale = _mm256_fmadd_ps(v_sc2, sum_qx2, acc_scale);
            acc_min = _mm256_fmadd_ps(v_m1, sum_x1, acc_min);
            acc_min = _mm256_fmadd_ps(v_m2, sum_x2, acc_min);
        }

        total_v = _mm256_fmadd_ps(v_d, acc_scale, total_v);
        total_v = _mm256_fmadd_ps(v_neg_dmin, acc_min, total_v);
    }

    hsum_m256(total_v)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q4_k_2rows_avx2(row0: &[u8], row1: &[u8], x: &[f32]) -> (f32, f32) {
    use std::arch::x86_64::*;

    let n_blocks = x.len() / QK_K;
    let mask_lo = _mm256_set1_epi32(0x0f);
    let mut tot0 = _mm256_setzero_ps();
    let mut tot1 = _mm256_setzero_ps();
    let r0_ptr = row0.as_ptr();
    let r1_ptr = row1.as_ptr();
    let x_ptr = x.as_ptr();

    for b in 0..n_blocks {
        let bp0 = r0_ptr.add(b * Q4_K_BLOCK_BYTES);
        let bp1 = r1_ptr.add(b * Q4_K_BLOCK_BYTES);
        let d0 = _mm256_set1_ps(f16_to_f32(u16::from_le_bytes([*bp0, *bp0.add(1)])));
        let dm0 = _mm256_set1_ps(-f16_to_f32(u16::from_le_bytes([*bp0.add(2), *bp0.add(3)])));
        let d1 = _mm256_set1_ps(f16_to_f32(u16::from_le_bytes([*bp1, *bp1.add(1)])));
        let dm1 = _mm256_set1_ps(-f16_to_f32(u16::from_le_bytes([*bp1.add(2), *bp1.add(3)])));
        let sc_arr0: &[u8; 12] = &*(bp0.add(4) as *const [u8; 12]);
        let sc_arr1: &[u8; 12] = &*(bp1.add(4) as *const [u8; 12]);
        let qp0 = bp0.add(16);
        let qp1 = bp1.add(16);
        let xp = x_ptr.add(b * QK_K);

        let mut acc_s0 = _mm256_setzero_ps();
        let mut acc_m0 = _mm256_setzero_ps();
        let mut acc_s1 = _mm256_setzero_ps();
        let mut acc_m1 = _mm256_setzero_ps();

        for chunk in 0..4 {
            let is = chunk * 2;
            let (s0a, m0a) = get_scale_min_k4(is, sc_arr0);
            let (s0b, m0b) = get_scale_min_k4(is + 1, sc_arr0);
            let (s1a, m1a) = get_scale_min_k4(is, sc_arr1);
            let (s1b, m1b) = get_scale_min_k4(is + 1, sc_arr1);

            let q0_base = qp0.add(chunk * 32);
            let q1_base = qp1.add(chunk * 32);
            let x1_base = xp.add(chunk * 64);
            let x2_base = xp.add(chunk * 64 + 32);

            let mut sx1 = _mm256_setzero_ps();
            let mut sx2 = _mm256_setzero_ps();
            let mut qx0a = _mm256_setzero_ps();
            let mut qx0b = _mm256_setzero_ps();
            let mut qx1a = _mm256_setzero_ps();
            let mut qx1b = _mm256_setzero_ps();

            for g in 0..4 {
                let xv1 = _mm256_loadu_ps(x1_base.add(g * 8));
                let xv2 = _mm256_loadu_ps(x2_base.add(g * 8));
                sx1 = _mm256_add_ps(sx1, xv1);
                sx2 = _mm256_add_ps(sx2, xv2);

                let q0_32 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(q0_base.add(g * 8) as *const __m128i));
                let q1_32 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(q1_base.add(g * 8) as *const __m128i));

                qx0a = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_and_si256(q0_32, mask_lo)), xv1, qx0a);
                qx0b = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_srli_epi32(q0_32, 4)), xv2, qx0b);
                qx1a = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_and_si256(q1_32, mask_lo)), xv1, qx1a);
                qx1b = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_srli_epi32(q1_32, 4)), xv2, qx1b);
            }

            acc_s0 = _mm256_fmadd_ps(_mm256_set1_ps(s0a), qx0a, acc_s0);
            acc_s0 = _mm256_fmadd_ps(_mm256_set1_ps(s0b), qx0b, acc_s0);
            acc_m0 = _mm256_fmadd_ps(_mm256_set1_ps(m0a), sx1, acc_m0);
            acc_m0 = _mm256_fmadd_ps(_mm256_set1_ps(m0b), sx2, acc_m0);

            acc_s1 = _mm256_fmadd_ps(_mm256_set1_ps(s1a), qx1a, acc_s1);
            acc_s1 = _mm256_fmadd_ps(_mm256_set1_ps(s1b), qx1b, acc_s1);
            acc_m1 = _mm256_fmadd_ps(_mm256_set1_ps(m1a), sx1, acc_m1);
            acc_m1 = _mm256_fmadd_ps(_mm256_set1_ps(m1b), sx2, acc_m1);
        }

        tot0 = _mm256_fmadd_ps(d0, acc_s0, tot0);
        tot0 = _mm256_fmadd_ps(dm0, acc_m0, tot0);
        tot1 = _mm256_fmadd_ps(d1, acc_s1, tot1);
        tot1 = _mm256_fmadd_ps(dm1, acc_m1, tot1);
    }

    (hsum_m256(tot0), hsum_m256(tot1))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_q6_k_avx2(row: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;

    let n_blocks = x.len() / QK_K;
    let mask_lo = _mm256_set1_epi32(0x0f);
    let mask_2b = _mm256_set1_epi32(0x03);
    let bias32 = _mm256_set1_epi32(32);
    let mut total_v = _mm256_setzero_ps();
    let row_ptr = row.as_ptr();
    let x_ptr = x.as_ptr();

    for b in 0..n_blocks {
        let bp = row_ptr.add(b * Q6_K_BLOCK_BYTES);
        let ql = bp;
        let qh = bp.add(128);
        let scales = bp.add(192);
        let v_d = _mm256_set1_ps(f16_to_f32(u16::from_le_bytes([*bp.add(208), *bp.add(209)])));
        let xp = x_ptr.add(b * QK_K);

        let mut acc = _mm256_setzero_ps();
        for half in 0..2 {
            let n = half * 128;
            let ql_off = half * 64;
            let qh_off = half * 32;
            let sc_off = half * 8;

            for sub in 0..2 {
                let l_off = sub * 16;
                let s0 = _mm256_set1_ps(*scales.add(sc_off + sub) as i8 as f32);
                let s2 = _mm256_set1_ps(*scales.add(sc_off + sub + 2) as i8 as f32);
                let s4 = _mm256_set1_ps(*scales.add(sc_off + sub + 4) as i8 as f32);
                let s6 = _mm256_set1_ps(*scales.add(sc_off + sub + 6) as i8 as f32);

                let mut a0 = _mm256_setzero_ps();
                let mut a2 = _mm256_setzero_ps();
                let mut a4 = _mm256_setzero_ps();
                let mut a6 = _mm256_setzero_ps();

                for g in 0..2 {
                    let l = l_off + g * 8;
                    let qh_i = _mm256_cvtepu8_epi32(_mm_loadl_epi64(qh.add(qh_off + l) as *const __m128i));
                    let ql_lo_i = _mm256_cvtepu8_epi32(_mm_loadl_epi64(ql.add(ql_off + l) as *const __m128i));
                    let ql_hi_i = _mm256_cvtepu8_epi32(_mm_loadl_epi64(ql.add(ql_off + l + 32) as *const __m128i));

                    let q1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(
                        _mm256_or_si256(
                            _mm256_and_si256(ql_lo_i, mask_lo),
                            _mm256_slli_epi32(_mm256_and_si256(qh_i, mask_2b), 4),
                        ),
                        bias32,
                    ));
                    let q2 = _mm256_cvtepi32_ps(_mm256_sub_epi32(
                        _mm256_or_si256(
                            _mm256_and_si256(ql_hi_i, mask_lo),
                            _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(qh_i, 2), mask_2b), 4),
                        ),
                        bias32,
                    ));
                    let q3 = _mm256_cvtepi32_ps(_mm256_sub_epi32(
                        _mm256_or_si256(
                            _mm256_srli_epi32(ql_lo_i, 4),
                            _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(qh_i, 4), mask_2b), 4),
                        ),
                        bias32,
                    ));
                    let q4 = _mm256_cvtepi32_ps(_mm256_sub_epi32(
                        _mm256_or_si256(
                            _mm256_srli_epi32(ql_hi_i, 4),
                            _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(qh_i, 6), mask_2b), 4),
                        ),
                        bias32,
                    ));

                    a0 = _mm256_fmadd_ps(q1, _mm256_loadu_ps(xp.add(n + l)), a0);
                    a2 = _mm256_fmadd_ps(q2, _mm256_loadu_ps(xp.add(n + l + 32)), a2);
                    a4 = _mm256_fmadd_ps(q3, _mm256_loadu_ps(xp.add(n + l + 64)), a4);
                    a6 = _mm256_fmadd_ps(q4, _mm256_loadu_ps(xp.add(n + l + 96)), a6);
                }

                acc = _mm256_fmadd_ps(s0, a0, acc);
                acc = _mm256_fmadd_ps(s2, a2, acc);
                acc = _mm256_fmadd_ps(s4, a4, acc);
                acc = _mm256_fmadd_ps(s6, a6, acc);
            }
        }
        total_v = _mm256_fmadd_ps(v_d, acc, total_v);
    }

    hsum_m256(total_v)
}

#[inline]
fn has_avx2_fma() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        static CACHED: OnceLock<bool> = OnceLock::new();
        *CACHED.get_or_init(|| {
            is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
        })
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Dispatched Q4_K dot product (AVX2+FMA when supported, else scalar).
#[cfg(test)]
#[inline]
pub fn dot_q4_k(row: &[u8], x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        return unsafe { dot_q4_k_avx2(row, x) };
    }
    dot_q4_k_scalar(row, x)
}

/// Dispatched Q6_K dot product (AVX2+FMA when supported, else scalar).
#[cfg(test)]
#[inline]
pub fn dot_q6_k(row: &[u8], x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        return unsafe { dot_q6_k_avx2(row, x) };
    }
    dot_q6_k_scalar(row, x)
}

/// Fused dot product between an F32 row (little-endian bytes) and an f32 vector.
#[inline]
pub fn dot_f32_bytes(row: &[u8], x: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (i, &xv) in x.iter().enumerate() {
        let off = i * 4;
        let w = f32::from_le_bytes([row[off], row[off + 1], row[off + 2], row[off + 3]]);
        sum += w * xv;
    }
    sum
}

/// Byte length of one row of length `cols` for a supported tensor type.
#[inline]
pub fn row_byte_len(ggml_type: GgmlType, cols: usize) -> usize {
    match ggml_type {
        GgmlType::F32 => cols * 4,
        GgmlType::Q4K => (cols / QK_K) * Q4_K_BLOCK_BYTES,
        GgmlType::Q6K => (cols / QK_K) * Q6_K_BLOCK_BYTES,
        _ => panic!("Unsupported tensor quantization type: {:?}", ggml_type),
    }
}

/// Decode a single embedding row into `out[0..cols]`.
pub fn dequant_row(data: &[u8], ggml_type: GgmlType, row_idx: usize, cols: usize, out: &mut [f32]) {
    let rbytes = row_byte_len(ggml_type, cols);
    let row = &data[row_idx * rbytes..(row_idx + 1) * rbytes];
    match ggml_type {
        GgmlType::F32 => {
            for i in 0..cols {
                let off = i * 4;
                out[i] = f32::from_le_bytes([row[off], row[off + 1], row[off + 2], row[off + 3]]);
            }
        }
        GgmlType::Q4K => {
            let n_blocks = cols / QK_K;
            for b in 0..n_blocks {
                dequant_q4_k_block(
                    &row[b * Q4_K_BLOCK_BYTES..(b + 1) * Q4_K_BLOCK_BYTES],
                    &mut out[b * QK_K..(b + 1) * QK_K],
                );
            }
        }
        GgmlType::Q6K => {
            let n_blocks = cols / QK_K;
            for b in 0..n_blocks {
                dequant_q6_k_block(
                    &row[b * Q6_K_BLOCK_BYTES..(b + 1) * Q6_K_BLOCK_BYTES],
                    &mut out[b * QK_K..(b + 1) * QK_K],
                );
            }
        }
        _ => panic!("Unsupported tensor type: {:?}", ggml_type),
    }
}

// ---------- Persistent reusable worker thread pool ----------

#[derive(Clone, Copy)]
struct MatvecTask {
    out_ptr: usize,
    w_ptr: usize,
    x_ptr: usize,
    x_len: usize,
    rows: usize,
    rbytes: usize,
    ggml_type: GgmlType,
    use_avx2: bool,
    n_workers: usize,
}

struct PoolState {
    generation: u64,
    completed: usize,
    active_workers: usize,
    task: Option<MatvecTask>,
    shutdown: bool,
}

struct PoolShared {
    state: Mutex<PoolState>,
    work_cv: Condvar,
    done_cv: Condvar,
}

struct ThreadPool {
    shared: Arc<PoolShared>,
    n_workers: usize,
}

impl ThreadPool {
    fn new(n_threads: usize) -> Self {
        let n_workers = n_threads.saturating_sub(1);
        let shared = Arc::new(PoolShared {
            state: Mutex::new(PoolState {
                generation: 0,
                completed: 0,
                active_workers: 0,
                task: None,
                shutdown: false,
            }),
            work_cv: Condvar::new(),
            done_cv: Condvar::new(),
        });

        for worker_idx in 0..n_workers {
            let sh = Arc::clone(&shared);
            let _ = thread::Builder::new()
                .name(format!("sree-w{}", worker_idx))
                .spawn(move || {
                    let mut seen_gen = 0u64;
                    loop {
                        let task = {
                            let mut st = sh.state.lock().unwrap();
                            while st.generation == seen_gen && !st.shutdown {
                                st = sh.work_cv.wait(st).unwrap();
                            }
                            if st.shutdown {
                                return;
                            }
                            seen_gen = st.generation;
                            let t = st.task;
                            let active = st.active_workers;
                            if worker_idx < active {
                                t
                            } else {
                                None
                            }
                        };

                        if let Some(t) = task {
                            run_worker_slice(&t, worker_idx + 1);
                            let mut st = sh.state.lock().unwrap();
                            st.completed += 1;
                            if st.completed == st.active_workers {
                                sh.done_cv.notify_one();
                            }
                        }
                    }
                });
        }

        Self { shared, n_workers }
    }

    fn execute(&self, task: MatvecTask) {
        if self.n_workers == 0 || task.n_workers <= 1 {
            run_worker_slice(&task, 0);
            return;
        }
        let active_workers = (task.n_workers - 1).min(self.n_workers);
        let full_task = MatvecTask {
            n_workers: active_workers + 1,
            ..task
        };

        {
            let mut st = self.shared.state.lock().unwrap();
            st.task = Some(full_task);
            st.active_workers = active_workers;
            st.completed = 0;
            st.generation = st.generation.wrapping_add(1);
            self.shared.work_cv.notify_all();
        }

        // Main thread processes slice 0 immediately in parallel
        run_worker_slice(&full_task, 0);

        // Wait cleanly until all active workers finish this exact generation
        let mut st = self.shared.state.lock().unwrap();
        while st.completed < active_workers {
            st = self.shared.done_cv.wait(st).unwrap();
        }
    }
}

#[inline]
fn run_worker_slice(task: &MatvecTask, worker_id: usize) {
    let total_workers = task.n_workers;
    let chunk = (task.rows + total_workers - 1) / total_workers;
    let start = worker_id * chunk;
    if start >= task.rows {
        return;
    }
    let end = (start + chunk).min(task.rows);

    unsafe {
        let out = std::slice::from_raw_parts_mut(task.out_ptr as *mut f32, task.rows);
        let x = std::slice::from_raw_parts(task.x_ptr as *const f32, task.x_len);
        let w_base = task.w_ptr as *const u8;
        let rbytes = task.rbytes;

        match task.ggml_type {
            GgmlType::Q4K => {
                #[cfg(target_arch = "x86_64")]
                if task.use_avx2 {
                    let mut r = start;
                    while r + 1 < end {
                        let row0 = std::slice::from_raw_parts(w_base.add(r * rbytes), rbytes);
                        let row1 = std::slice::from_raw_parts(w_base.add((r + 1) * rbytes), rbytes);
                        let (v0, v1) = dot_q4_k_2rows_avx2(row0, row1, x);
                        out[r] = v0;
                        out[r + 1] = v1;
                        r += 2;
                    }
                    if r < end {
                        let row = std::slice::from_raw_parts(w_base.add(r * rbytes), rbytes);
                        out[r] = dot_q4_k_avx2(row, x);
                    }
                    return;
                }
                for r in start..end {
                    let row = std::slice::from_raw_parts(w_base.add(r * rbytes), rbytes);
                    out[r] = dot_q4_k_scalar(row, x);
                }
            }
            GgmlType::Q6K => {
                #[cfg(target_arch = "x86_64")]
                if task.use_avx2 {
                    for r in start..end {
                        let row = std::slice::from_raw_parts(w_base.add(r * rbytes), rbytes);
                        out[r] = dot_q6_k_avx2(row, x);
                    }
                    return;
                }
                for r in start..end {
                    let row = std::slice::from_raw_parts(w_base.add(r * rbytes), rbytes);
                    out[r] = dot_q6_k_scalar(row, x);
                }
            }
            GgmlType::F32 => {
                for r in start..end {
                    let row = std::slice::from_raw_parts(w_base.add(r * rbytes), rbytes);
                    out[r] = dot_f32_bytes(row, x);
                }
            }
            _ => {}
        }
    }
}

fn global_pool(desired_threads: usize) -> &'static ThreadPool {
    static POOL: OnceLock<ThreadPool> = OnceLock::new();
    POOL.get_or_init(|| {
        let auto = std::thread::available_parallelism()
            .map(|n| n.get().min(16))
            .unwrap_or(4);
        ThreadPool::new(desired_threads.max(auto).max(1))
    })
}

/// Multi-threaded quantized matrix-vector multiplication: `out[r] = dot(W[r], x)`.
/// Uses a persistent worker thread pool + AVX2/FMA SIMD kernels.
pub fn matvec(
    out: &mut [f32],
    w_bytes: &[u8],
    ggml_type: GgmlType,
    x: &[f32],
    rows: usize,
    cols: usize,
    n_threads: usize,
) {
    let rbytes = row_byte_len(ggml_type, cols);
    let use_avx2 = has_avx2_fma();
    let threads = if rows < 256 {
        1
    } else {
        n_threads.max(1).min(rows)
    };

    let task = MatvecTask {
        out_ptr: out.as_mut_ptr() as usize,
        w_ptr: w_bytes.as_ptr() as usize,
        x_ptr: x.as_ptr() as usize,
        x_len: x.len(),
        rows,
        rbytes,
        ggml_type,
        use_avx2,
        n_workers: threads,
    };

    if threads <= 1 {
        run_worker_slice(&task, 0);
    } else {
        global_pool(threads).execute(task);
    }
}

/// Read an F32 tensor slice into a Vec<f32>.
pub fn read_f32_vec(bytes: &[u8]) -> Vec<f32> {
    let n = bytes.len() / 4;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let off = i * 4;
        out.push(f32::from_le_bytes([
            bytes[off],
            bytes[off + 1],
            bytes[off + 2],
            bytes[off + 3],
        ]));
    }
    out
}

/// RMSNorm: `out[i] = x[i] / sqrt(mean(x^2) + eps) * weight[i]`.
#[inline]
pub fn rms_norm(out: &mut [f32], x: &[f32], weight: &[f32], eps: f32) {
    let mut ss = 0.0f32;
    for &v in x {
        ss += v * v;
    }
    let inv = 1.0 / (ss / x.len() as f32 + eps).sqrt();
    for i in 0..x.len() {
        out[i] = x[i] * inv * weight[i];
    }
}

/// In-place RMSNorm on a slice (e.g. Q or K head vector).
#[inline]
pub fn rms_norm_inplace(x: &mut [f32], weight: &[f32], eps: f32) {
    let mut ss = 0.0f32;
    for &v in x.iter() {
        ss += v * v;
    }
    let inv = 1.0 / (ss / x.len() as f32 + eps).sqrt();
    for i in 0..x.len() {
        x[i] = x[i] * inv * weight[i];
    }
}

#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// In-place numerically stable softmax.
#[inline]
pub fn softmax_inplace(x: &mut [f32]) {
    if x.is_empty() {
        return;
    }
    let mut max_val = x[0];
    for &v in &x[1..] {
        if v > max_val {
            max_val = v;
        }
    }
    let mut sum = 0.0f32;
    for v in x.iter_mut() {
        *v = (*v - max_val).exp();
        sum += *v;
    }
    let inv = 1.0 / sum;
    for v in x.iter_mut() {
        *v *= inv;
    }
}
