//! Products of quantized matrices with vectors, on one core.
//!
//! Four rows are stored together, in blocks of 32 columns: their four scales (f32), then the numbers, by 8 columns
//! and two rows at a time. That is the order in which both `sdot` and `smmla` read them.

pub const COLS: usize = 32;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Isa { Plain, Neon, Dot, Mmla }

pub fn isa() -> Isa {
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::is_aarch64_feature_detected as has;
        // DUPLEX_ISA=dot or neon shows how a processor without the newer instructions would do.
        let most = std::env::var("DUPLEX_ISA").unwrap_or_default();
        if has!("i8mm") && has!("dotprod") && !["dot", "neon"].contains(&&most[..]) { return Isa::Mmla; }
        if has!("dotprod") && most != "neon" { return Isa::Dot; }
        return Isa::Neon;
    }
    #[allow(unreachable_code)]
    Isa::Plain
}

/// Bytes of a block of four rows.
pub const fn block(bits: u32) -> usize { 16 + 4 * COLS * bits as usize / 8 }

/// Where a number is: its byte within the block, and whether it is the upper half of that.
#[inline(always)]
fn place(bits: u32, row: usize, col: usize) -> (usize, bool) {
    let (chunk, upper) = if bits == 4 { (col / 8 % 2, col >= 16) } else { (col / 8, false) };
    (16 + chunk * 32 + row * 8 + col % 8, upper)
}

/// Scale and numbers of 32 values: of a few scales, the one that comes closest.
fn quantize(v: &[f32], bits: u32) -> (f32, [i8; COLS]) {
    let low = if bits == 4 { -8.0f32 } else { -127.0 };
    let peak = v.iter().fold(0.0f32, |m, &x| if x.abs() > m.abs() { x } else { m });
    if peak == 0.0 { return (0.0, [0; COLS]); }
    let mut best = (f32::MAX, 0.0, [0i8; COLS]);
    for t in 0..if bits == 4 { 24 } else { 1 } {
        let mut scale = peak * (1.0 - t as f32 * 0.02) / low;
        for _ in 0..2 {  // the numbers for this scale, then the best scale for these numbers
            let mut q = [0i8; COLS];
            let (mut err, mut xn, mut nn) = (0.0, 0.0, 0.0);
            for (q, &x) in q.iter_mut().zip(v) {
                let n = (x / scale).round().clamp(low, -low - (bits == 4) as u8 as f32);
                *q = n as i8;
                err += (x - n * scale) * (x - n * scale);
                xn += x * n;
                nn += n * n;
            }
            if err < best.0 { best = (err, scale, q); }
            if nn == 0.0 || xn == 0.0 || bits == 8 { break; }
            scale = xn / nn;
        }
    }
    (best.1, best.2)
}

/// Packs up to four rows of ``cols`` values each; what is missing is zero.
pub fn pack(rows: &[&[f32]], cols: usize, bits: u32, out: &mut Vec<u8>) {
    for b in 0..cols.div_ceil(COLS) {
        let at = out.len();
        out.resize(at + block(bits), 0);
        let out = &mut out[at..];
        for (r, row) in rows.iter().enumerate() {
            let mut v = [0.0f32; COLS];
            let part = &row[b * COLS..cols.min((b + 1) * COLS)];
            v[..part.len()].copy_from_slice(part);
            let (scale, q) = quantize(&v, bits);
            out[r * 4..r * 4 + 4].copy_from_slice(&scale.to_le_bytes());
            for (c, &n) in q.iter().enumerate() {
                let (at, upper) = place(bits, r, c);
                if bits == 8 { out[at] = n as u8 } else { out[at] |= (n as u8 & 15) << (4 * upper as u8) }
            }
        }
    }
}

/// One row, as it was before packing.
pub fn unpack(panel: &[u8], row: usize, bits: u32, out: &mut [f32]) {
    for (b, out) in out.chunks_mut(COLS).enumerate() {
        let p = &panel[b * block(bits)..];
        let scale = f32::from_le_bytes(p[row * 4..row * 4 + 4].try_into().unwrap());
        for (c, o) in out.iter_mut().enumerate() {
            let (at, upper) = place(bits, row, c);
            let n = if bits == 8 { p[at] as i8 } else if upper { p[at] as i8 >> 4 } else { (p[at] << 4) as i8 >> 4 };
            *o = n as f32 * scale;
        }
    }
}

/// A vector in whole numbers, with a scale for each 32.
#[derive(Default, Clone)]
pub struct Ints { pub q: Vec<i8>, pub s: Vec<f32> }

impl Ints {
    pub fn set(&mut self, x: &[f32]) {
        let blocks = x.len().div_ceil(COLS);
        self.q.clear();
        self.q.resize(blocks * COLS, 0);
        self.s.resize(blocks, 0.0);
        for ((x, q), s) in x.chunks(COLS).zip(self.q.chunks_mut(COLS)).zip(&mut self.s) {
            let peak = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            *s = peak / 127.0;
            let by = if peak > 0.0 { 127.0 / peak } else { 0.0 };
            for (q, v) in q.iter_mut().zip(x) { *q = (v * by).round() as i8; }
        }
    }
}

/// Four rows times one vector.
fn plain(p: &[u8], bits: u32, x: &Ints) -> [f32; 4] {
    let mut out = [0.0f32; 4];
    for (b, p) in p.chunks_exact(block(bits)).enumerate() {
        let q = &x.q[b * COLS..][..COLS];
        for (r, out) in out.iter_mut().enumerate() {
            let mut sum = 0i32;
            for part in 0..bits as usize / 2 {
                let w = &p[16 + part * 32 + r * 8..][..8];
                for i in 0..8 {
                    sum += if bits == 8 { w[i] as i8 as i32 * q[part * 8 + i] as i32 } else {
                        ((w[i] << 4) as i8 >> 4) as i32 * q[part * 8 + i] as i32 + (w[i] as i8 >> 4) as i32 * q[part * 8 + 16 + i] as i32
                    };
                }
            }
            *out += sum as f32 * f32::from_le_bytes(p[r * 4..r * 4 + 4].try_into().unwrap()) * x.s[b];
        }
    }
    out
}

#[cfg(target_arch = "aarch64")]
mod arm {
    use super::*;
    use std::arch::aarch64::*;
    use std::arch::asm;

    /// ``sdot`` for processors without it, such as the Cortex-A53 and A72.
    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn dot_neon(sum: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
        let low = vpaddlq_s16(vmull_s8(vget_low_s8(a), vget_low_s8(b)));
        vaddq_s32(sum, vpaddq_s32(low, vpaddlq_s16(vmull_high_s8(a, b))))
    }

    #[inline]
    #[target_feature(enable = "neon,dotprod")]
    unsafe fn dot_sdot(sum: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t { vdotq_s32(sum, a, b) }

    #[inline]
    #[target_feature(enable = "neon,i8mm")]
    unsafe fn smmla(mut sum: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
        asm!("smmla {0:v}.4s, {1:v}.16b, {2:v}.16b", inout(vreg) sum, in(vreg) a, in(vreg) b, options(pure, nomem, nostack));
        sum
    }

    macro_rules! one {
        ($name:ident, $features:literal, $dot:ident) => {
            #[target_feature(enable = $features)]
            pub unsafe fn $name(p: &[u8], bits: u32, x: &Ints) -> [f32; 4] {
                let (mut acc, size) = (vdupq_n_f32(0.0), block(bits));
                let (mut p, mut q) = (p.as_ptr(), x.q.as_ptr());
                for &s in &x.s {
                    let w = p.add(16) as *const i8;
                    let (mut a, mut b) = (vdupq_n_s32(0), vdupq_n_s32(0));
                    let at = |i: usize| vreinterpretq_s8_s64(vld1q_dup_s64(q.add(i * 8) as *const i64));
                    if bits == 4 {
                        let high = vdupq_n_s8(0xF0u8 as i8);
                        for j in 0..2 {
                            let (v0, v1, x0, x1) = (vld1q_s8(w.add(j * 32)), vld1q_s8(w.add(j * 32 + 16)), at(j), at(j + 2));
                            a = $dot($dot(a, vshlq_n_s8::<4>(v0), x0), vandq_s8(v0, high), x1);
                            b = $dot($dot(b, vshlq_n_s8::<4>(v1), x0), vandq_s8(v1, high), x1);
                        }
                    } else {
                        for j in 0..4 {
                            a = $dot(a, vld1q_s8(w.add(j * 32)), at(j));
                            b = $dot(b, vld1q_s8(w.add(j * 32 + 16)), at(j));
                        }
                    }
                    let by = if bits == 4 { s / 16.0 } else { s };  // the numbers were read 16 times too large
                    acc = vfmaq_f32(acc, vcvtq_f32_s32(vpaddq_s32(a, b)), vmulq_n_f32(vld1q_f32(p as *const f32), by));
                    p = p.add(size);
                    q = q.add(COLS);
                }
                let mut out = [0.0; 4];
                vst1q_f32(out.as_mut_ptr(), acc);
                out
            }
        };
    }
    one!(one_neon, "neon", dot_neon);
    one!(one_dot, "neon,dotprod", dot_sdot);

    /// Four rows times two vectors.
    #[target_feature(enable = "neon,i8mm")]
    pub unsafe fn two(p: &[u8], bits: u32, x: &Ints, y: &Ints) -> [[f32; 4]; 2] {
        let (mut ax, mut ay, size) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0), block(bits));
        let (mut p, mut q, mut r) = (p.as_ptr(), x.q.as_ptr(), y.q.as_ptr());
        for (&s, &t) in x.s.iter().zip(&y.s) {
            let w = p.add(16) as *const i8;
            let (mut a, mut b) = (vdupq_n_s32(0), vdupq_n_s32(0));
            let at = |i: usize| vcombine_s8(vld1_s8(q.add(i * 8)), vld1_s8(r.add(i * 8)));
            if bits == 4 {
                let high = vdupq_n_s8(0xF0u8 as i8);
                for j in 0..2 {
                    let (v0, v1, x0, x1) = (vld1q_s8(w.add(j * 32)), vld1q_s8(w.add(j * 32 + 16)), at(j), at(j + 2));
                    a = smmla(smmla(a, vshlq_n_s8::<4>(v0), x0), vandq_s8(v0, high), x1);
                    b = smmla(smmla(b, vshlq_n_s8::<4>(v1), x0), vandq_s8(v1, high), x1);
                }
            } else {
                for j in 0..4 {
                    a = smmla(a, vld1q_s8(w.add(j * 32)), at(j));
                    b = smmla(b, vld1q_s8(w.add(j * 32 + 16)), at(j));
                }
            }
            let (scale, by) = (vld1q_f32(p as *const f32), if bits == 4 { 1.0 / 16.0 } else { 1.0 });
            ax = vfmaq_f32(ax, vcvtq_f32_s32(vuzp1q_s32(a, b)), vmulq_n_f32(scale, s * by));
            ay = vfmaq_f32(ay, vcvtq_f32_s32(vuzp2q_s32(a, b)), vmulq_n_f32(scale, t * by));
            p = p.add(size);
            q = q.add(COLS);
            r = r.add(COLS);
        }
        let mut out = [[0.0; 4]; 2];
        vst1q_f32(out[0].as_mut_ptr(), ax);
        vst1q_f32(out[1].as_mut_ptr(), ay);
        out
    }
}

/// Four rows times each of ``xs``.
pub fn panel(isa: Isa, p: &[u8], bits: u32, xs: &[Ints], mut put: impl FnMut(usize, [f32; 4])) {
    assert!(xs.iter().all(|x| x.s.len() * block(bits) == p.len() && x.q.len() == x.s.len() * COLS));
    #[allow(unused_mut)]
    let mut i = 0;
    #[cfg(target_arch = "aarch64")]
    if isa == Isa::Mmla {
        while i + 1 < xs.len() {
            let [a, b] = unsafe { arm::two(p, bits, &xs[i], &xs[i + 1]) };
            put(i, a);
            put(i + 1, b);
            i += 2;
        }
    }
    for (i, x) in xs.iter().enumerate().skip(i) {
        put(i, match isa {
            #[cfg(target_arch = "aarch64")]
            Isa::Dot | Isa::Mmla => unsafe { arm::one_dot(p, bits, x) },
            #[cfg(target_arch = "aarch64")]
            Isa::Neon => unsafe { arm::one_neon(p, bits, x) },
            _ => plain(p, bits, x),
        });
    }
}

pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut sum = [0.0f32; 16];
    let (x, y) = (a.chunks_exact(16), b.chunks_exact(16));
    let rest: f32 = x.remainder().iter().zip(y.remainder()).map(|(a, b)| a * b).sum();
    for (x, y) in x.zip(y) { for i in 0..16 { sum[i] += x[i] * y[i]; } }
    sum.iter().sum::<f32>() + rest
}

pub fn add_times(out: &mut [f32], x: &[f32], by: f32) { for (o, x) in out.iter_mut().zip(x) { *o += x * by; } }

/// e to the x, to about 2 in 10 million, in a form that compilers turn into vector instructions.
#[inline(always)]
pub fn exp(x: f32) -> f32 {
    let x = x.clamp(-87.0, 88.0);
    let n = (x * std::f32::consts::LOG2_E + 12582912.0) - 12582912.0;  // to the nearest whole number
    let r = x - n * 0.693_359_4 + n * 2.121_944_4e-4;
    let e = 1.0 + r * (1.0 + r * (0.5 + r * (0.166_666_67 + r * (0.041_665_8 + r * (0.008_333_6 + r * 0.001_39)))));
    e * f32::from_bits(((n as i32 + 127) << 23) as u32)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(n: usize, mut seed: u32) -> Vec<f32> {
        (0..n).map(|_| { seed = seed.wrapping_mul(1664525).wrapping_add(1013904223); (seed >> 8) as f32 / 8388608.0 - 1.0 }).collect()
    }

    #[test]
    fn every_kernel_agrees_with_the_plain_one() {
        for bits in [4, 8] {
            let rows: Vec<_> = (0..4).map(|i| noise(200, i + 1)).collect();
            let mut p = vec![];
            pack(&rows.iter().map(|r| &r[..]).collect::<Vec<_>>(), 200, bits, &mut p);
            let xs: Vec<_> = (0..3).map(|i| { let mut q = Ints::default(); q.set(&noise(200, 50 + i)); q }).collect();
            let kinds: &[Isa] = match isa() { Isa::Mmla => &[Isa::Neon, Isa::Dot, Isa::Mmla], Isa::Dot => &[Isa::Neon, Isa::Dot], Isa::Neon => &[Isa::Neon], _ => &[] };
            for &kind in kinds {
                panel(kind, &p, bits, &xs, |i, got| for (a, b) in got.iter().zip(plain(&p, bits, &xs[i])) { assert!((a - b).abs() < 1e-3, "{kind:?} {a} {b}") });
            }
            let mut back = vec![0.0; 200];
            for (r, row) in rows.iter().enumerate() {
                unpack(&p, r, bits, &mut back);
                let off = row.iter().zip(&back).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
                assert!(off < if bits == 4 { 0.35 } else { 0.005 }, "{off}");
                let exact = dot(&back, &noise(200, 50));
                assert!((plain(&p, bits, &xs[0])[r] - exact).abs() < 0.3);
            }
        }
    }

    #[test]
    fn exp_is_close() { for i in -800..800 { let x = i as f32 / 10.0; assert!((exp(x) / x.exp() - 1.0).abs() < 1e-5, "{x}"); } }
}
