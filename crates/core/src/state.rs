//! One token in, logits out: `Golden.step` with its KV cache.
//!
//! Fixed point: the residual stream has 12 fraction bits, norm gains 10, `mu` 8, scores 8.
//! `>>` on signed integers rounds down, as in Python and as `>>>` does in Verilog.

use crate::model::{DIM, HEAD_DIM, Model, Ternary};

const FRAC: u32 = 12;
const GAIN_FRAC: u32 = 10;
const MU_FRAC: u32 = 8;
const SCORE_FRAC: u32 = 8;
/// Vector maxima are kept in 20 bits on the chip.
const M_SAT: i64 = (1 << 20) - 1;

/// The KV cache of one story and the next free position in it.
pub struct State {
    pos: usize,
    keys: Vec<i8>,
    values: Vec<i8>,
    key_max: Vec<i64>,
    value_max: Vec<i64>,
}

/// The raw output of a step.
pub struct Logits {
    /// `embedding · h`, one per vocabulary entry.
    pub raw: Vec<i64>,
    /// The real size of `h` in fixed point; turns `raw` into real units.
    pub mu: i64,
}

fn abs_max(v: &[i64]) -> i64 {
    v.iter().map(|x| x.abs()).max().unwrap_or(0)
}

/// Scale a vector so that its largest value becomes 127. Returns it and the old maximum.
fn quant8(v: &[i64]) -> (Vec<i8>, i64) {
    let m = abs_max(v);
    if m == 0 {
        return (vec![0; v.len()], 0);
    }
    let bits = 64 - m.leading_zeros() as i32;
    let norm = |x: i64| if bits > 16 { x >> (bits - 16) } else { x << (16 - bits) };
    let r = (127 << 24) / norm(m);
    let q = v.iter().map(|&x| ((norm(x) * r + (1 << 23)) >> 24).clamp(-127, 127) as i8).collect();
    (q, m)
}

/// `T · q`, times the row scale and the input's real size `mu`, rounded.
fn linear(t: &Ternary, q: &[i8], mu: i64) -> impl Iterator<Item = i64> {
    let shift = t.shift + MU_FRAC;
    let q: Vec<i16> = q.iter().map(|&x| x as i16).collect();
    debug_assert_eq!(q.len(), t.cols);
    t.values.chunks_exact(t.cols).zip(&t.row_scale).map(move |(row, &scale)| {
        let sum: i32 = row.iter().zip(&q).map(|(&w, &x)| w as i32 * x as i32).sum();
        (sum as i64 * scale as i64 * mu + (1 << (shift - 1))) >> shift
    })
}

/// Largest r with r * r <= x.
fn isqrt(x: u128) -> u128 {
    if x < 2 {
        return x;
    }
    // Newton from above: decreases until it reaches the floor of the root
    let mut r = 1u128 << (128 - x.leading_zeros()).div_ceil(2);
    loop {
        let next = (r + x / r) >> 1;
        if next >= r {
            return r;
        }
        r = next;
    }
}

/// The input of a layer block: `x * gain` as int8, and the real size of one step of it.
fn norm_quant(x: &[i64], gain: &[i16]) -> (Vec<i8>, i64) {
    let scaled: Vec<i64> = x.iter().zip(gain).map(|(&x, &g)| x * g as i64).collect();
    let (q, m) = quant8(&scaled);
    let square_sum: u128 = x.iter().map(|&x| (x * x) as u128).sum();
    if square_sum == 0 || m == 0 {
        return (q, 0);
    }
    let half_log_dim = DIM.ilog2() / 2;
    let mu = ((m as u128) << (half_log_dim + FRAC + MU_FRAC + 16 - GAIN_FRAC)) / isqrt(square_sum << 32);
    (q, mu.min((1 << 30) - 1) as i64)
}

/// Rotary position embedding: turn each pair of values by its angle at this position.
fn rotate(v: &mut [i64], angles: &[i16]) {
    for (i, pair) in v.as_chunks_mut::<2>().0.iter_mut().enumerate() {
        let k = i % (HEAD_DIM / 2);
        let (c, s) = (angles[2 * k] as i64, angles[2 * k + 1] as i64);
        let (a, b) = (pair[0], pair[1]);
        pair[0] = (a * c - b * s + 8192) >> 14;
        pair[1] = (a * s + b * c + 8192) >> 14;
    }
}

impl Model {
    /// exp(-d / 16) from the chip's table, 0 beyond its end.
    pub(crate) fn exp_of(&self, d: i64) -> i64 {
        self.exp.get(d as usize).copied().unwrap_or(0) as i64
    }

    /// Logits in real units with 8 fraction bits (`Golden.scaled_logits`).
    pub fn scaled_logits(&self, logits: &Logits) -> Vec<i64> {
        let k = (logits.mu << 16) / 127;
        let row = |(&l, &m): (&i64, &u16)| (((l * m as i64) >> self.emb_shift) * k) >> (2 * FRAC + MU_FRAC + 16 - 8);
        logits.raw.iter().zip(&self.emb_mult).map(row).collect()
    }
}

impl State {
    pub fn new(model: &Model) -> State {
        let slots = model.layers.len() * model.context;
        let kvd = model.n_kv_heads * HEAD_DIM;
        State {
            pos: 0,
            keys: vec![0; slots * kvd],
            values: vec![0; slots * kvd],
            key_max: vec![0; slots],
            value_max: vec![0; slots],
        }
    }

    /// Tokens fed so far.
    pub fn pos(&self) -> usize {
        self.pos
    }

    /// Forget everything. Old cache entries are never read: a step only looks back to position 0.
    pub fn reset(&mut self) {
        self.pos = 0;
    }

    /// The filled part of the KV cache, in the order golden.py's K, V, Ks, Vs flatten to.
    #[doc(hidden)]
    pub fn cache(&self, model: &Model) -> Vec<i64> {
        let kvd = model.n_kv_heads * HEAD_DIM;
        let mut out = Vec::new();
        for part in [&self.keys, &self.values] {
            for layer in part.chunks_exact(model.context * kvd) {
                out.extend(layer[..self.pos * kvd].iter().map(|&x| x as i64));
            }
        }
        for part in [&self.key_max, &self.value_max] {
            for layer in part.chunks_exact(model.context) {
                out.extend(&layer[..self.pos]);
            }
        }
        out
    }

    /// Feed one token. Panics when the context is full or the token is not in the vocabulary.
    pub fn step(&mut self, model: &Model, token: u16) -> Logits {
        let (x, token) = (self.layers(model, token), token as usize);
        debug_assert!(token < model.vocab);
        let gain = &model.norm_gains[2 * model.layers.len() * DIM..];
        let (h, mu) = norm_quant(&x, gain);
        let dot = |row: &[i8; DIM]| row.iter().zip(&h).map(|(&e, &h)| e as i32 * h as i32).sum::<i32>() as i64;
        Logits { raw: model.embedding.as_chunks::<DIM>().0.iter().map(dot).collect(), mu }
    }

    /// Feed one token whose prediction is not needed.
    pub fn feed(&mut self, model: &Model, token: u16) {
        self.layers(model, token);
    }

    fn layers(&mut self, model: &Model, token: u16) -> Vec<i64> {
        let pos = self.pos;
        assert!(pos < model.context, "context full");
        let token = token as usize;
        let mult = model.emb_mult[token] as i64;
        let row = &model.embedding[token * DIM..(token + 1) * DIM];
        let mut x: Vec<i64> = row.iter().map(|&e| (e as i64 * mult) >> model.emb_shift).collect();
        let angles = &model.rope[pos * HEAD_DIM..(pos + 1) * HEAD_DIM];
        let kvd = model.n_kv_heads * HEAD_DIM;

        for (l, layer) in model.layers.iter().enumerate() {
            let gains = &model.norm_gains[2 * l * DIM..(2 * l + 2) * DIM];

            // attention
            let (h, mu) = norm_quant(&x, &gains[..DIM]);
            let mut q: Vec<i64> = linear(&layer.wq, &h, mu).collect();
            let mut k: Vec<i64> = linear(&layer.wk, &h, mu).collect();
            let v: Vec<i64> = linear(&layer.wv, &h, mu).collect();
            rotate(&mut q, angles);
            rotate(&mut k, angles);
            let ((q, q_max), (k, k_max), (v, v_max)) = (quant8(&q), quant8(&k), quant8(&v));
            let first = l * model.context;
            let slot = first + pos;
            self.keys[slot * kvd..(slot + 1) * kvd].copy_from_slice(&k);
            self.values[slot * kvd..(slot + 1) * kvd].copy_from_slice(&v);
            self.key_max[slot] = k_max.min(M_SAT);
            self.value_max[slot] = v_max.min(M_SAT);

            let q_scale = (q_max.min(M_SAT) * model.c0) >> 16;
            let mut attended = Vec::with_capacity(DIM);
            for (head, q) in q.as_chunks::<HEAD_DIM>().0.iter().enumerate() {
                let group = head / (model.n_heads / model.n_kv_heads) * HEAD_DIM;
                let at = |slot: usize| slot * kvd + group..slot * kvd + group + HEAD_DIM;
                let scores: Vec<i64> = (first..=slot)
                    .map(|i| {
                        let dot: i32 = self.keys[at(i)].iter().zip(q).map(|(&k, &q)| k as i32 * q as i32).sum();
                        (((dot as i64 * self.key_max[i]) >> 6) * q_scale) >> (2 * FRAC + 10)
                    })
                    .collect();
                let top = *scores.iter().max().expect("at least one position");
                let exps: Vec<i64> = scores.iter().map(|s| model.exp_of((top - s) >> (SCORE_FRAC - 4))).collect();
                let reciprocal = (1i64 << 32) / exps.iter().sum::<i64>();
                let mut sums = [0i64; HEAD_DIM];
                for (i, e) in (first..=slot).zip(&exps) {
                    let weight = (((e * reciprocal) >> 16) * self.value_max[i]) >> 10;
                    for (sum, &v) in sums.iter_mut().zip(&self.values[at(i)]) {
                        *sum += weight * v as i64;
                    }
                }
                attended.extend(sums.map(|n| (n * 33026 + (1 << 27)) >> 28));
            }
            let (out, out_max) = quant8(&attended);
            for (x, y) in x.iter_mut().zip(linear(&layer.wo, &out, out_max.min(M_SAT) << MU_FRAC)) {
                *x += y;
            }

            // MLP: silu(w1 h) * (w3 h)
            let (h, mu) = norm_quant(&x, &gains[DIM..]);
            let gated: Vec<i64> = linear(&layer.w1, &h, mu)
                .zip(linear(&layer.w3, &h, mu))
                .map(|(a, b)| {
                    let silu = match (a >> (FRAC - 4)) + 128 {
                        i if i > 255 => a,
                        i if i < 0 => 0,
                        i => (a * model.sigmoid[i as usize] as i64) >> 8,
                    };
                    (silu * b) >> FRAC
                })
                .collect();
            let (f, f_max) = quant8(&gated);
            for (x, y) in x.iter_mut().zip(linear(&layer.w2, &f, f_max.min(M_SAT) << MU_FRAC)) {
                *x += y;
            }
        }
        self.pos += 1;
        x
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn isqrt_is_the_floor_of_the_root() {
        for x in (0..5000).chain([u64::MAX as u128, 1 << 100, (1 << 100) - 1, (1 << 126) + 12345]) {
            let r = isqrt(x);
            assert!(r * r <= x && (r + 1) * (r + 1) > x, "{x}");
        }
    }

    #[test]
    fn quant8_keeps_the_largest_value_at_127() {
        assert_eq!(quant8(&[0, 0]), (vec![0, 0], 0));
        assert_eq!(quant8(&[1, -1]), (vec![127, -127], 1));
        assert_eq!(quant8(&[1 << 40, 1 << 39]), (vec![127, 64], 1 << 40));
    }
}
