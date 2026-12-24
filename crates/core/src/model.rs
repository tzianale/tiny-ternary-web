//! The model file (`model/model.bin`, layout in `tools/convert_model.py`).

use std::fmt;

/// Size of one attention head. The chip's rounding constants assume it.
pub(crate) const HEAD_DIM: usize = 8;
/// Width of the residual stream; `norm_quant` uses log2(sqrt(64)) = 3.
pub(crate) const DIM: usize = 64;

/// One ternary matrix: values in -1, 0, +1 and a scale per row.
pub(crate) struct Ternary {
    pub cols: usize,
    pub values: Vec<i8>,
    pub row_scale: Vec<u16>,
    pub shift: u32,
}

pub(crate) struct Layer {
    pub wq: Ternary,
    pub wk: Ternary,
    pub wv: Ternary,
    pub wo: Ternary,
    pub w1: Ternary,
    pub w3: Ternary,
    pub w2: Ternary,
}

pub struct Model {
    pub(crate) n_heads: usize,
    pub(crate) n_kv_heads: usize,
    pub(crate) vocab: usize,
    pub(crate) context: usize,
    pub(crate) emb_shift: u32,
    pub(crate) bos: u16,
    pub(crate) c0: i64,
    pub(crate) layers: Vec<Layer>,
    pub(crate) embedding: Vec<i8>,
    pub(crate) emb_mult: Vec<u16>,
    pub(crate) norm_gains: Vec<i16>,
    pub(crate) rope: Vec<i16>,
    pub(crate) exp: Vec<u16>,
    pub(crate) sigmoid: Vec<u8>,
    text_offsets: Vec<u16>,
    text: String,
}

/// The bytes are not a model file this version can read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LoadError(&'static str);

impl fmt::Display for LoadError {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "bad model file: {}", self.0)
    }
}

impl std::error::Error for LoadError {}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn bytes(&mut self, n: usize) -> Result<&'a [u8], LoadError> {
        if n > self.0.len() {
            return Err(LoadError("too short"));
        }
        let (head, rest) = self.0.split_at(n);
        self.0 = rest;
        Ok(head)
    }

    fn u8(&mut self) -> Result<usize, LoadError> {
        Ok(self.bytes(1)?[0] as usize)
    }

    fn u16s(&mut self, n: usize) -> Result<Vec<u16>, LoadError> {
        let bytes = self.bytes(2 * n)?;
        Ok(bytes.as_chunks().0.iter().map(|&b| u16::from_le_bytes(b)).collect())
    }

    fn i16s(&mut self, n: usize) -> Result<Vec<i16>, LoadError> {
        Ok(self.u16s(n)?.into_iter().map(|v| v as i16).collect())
    }
}

/// Base 3, five values per byte, lowest digit first; digits 0, 1, 2 mean -1, 0, +1.
fn unpack_trits(bytes: &[u8], cols: usize) -> Vec<i8> {
    let mut values = Vec::with_capacity(bytes.len() * 5);
    for row in bytes.chunks_exact(cols.div_ceil(5)) {
        let digits = row.iter().flat_map(|&b| [1u8, 3, 9, 27, 81].map(|p| (b / p % 3) as i8 - 1));
        values.extend(digits.take(cols));
    }
    values
}

impl Model {
    pub fn from_bytes(bytes: &[u8]) -> Result<Model, LoadError> {
        let mut r = Reader(bytes);
        if r.bytes(4)? != b"TTLM" {
            return Err(LoadError("wrong signature"));
        }
        if r.u8()? != 1 {
            return Err(LoadError("unknown version"));
        }
        let (n_layers, n_heads, n_kv_heads) = (r.u8()?, r.u8()?, r.u8()?);
        let sizes = r.u16s(4)?;
        let (dim, hidden, vocab, context) =
            (sizes[0] as usize, sizes[1] as usize, sizes[2] as usize, sizes[3] as usize);
        let (emb_shift, bos) = (r.u8()? as u32, r.u8()? as u16);
        let text_len = r.u16s(1)?[0] as usize;
        let c0 = r.bytes(4)?;
        let c0 = u32::from_le_bytes([c0[0], c0[1], c0[2], c0[3]]) as i64;
        if dim != DIM || n_heads * HEAD_DIM != DIM || n_kv_heads == 0 || n_heads % n_kv_heads != 0 {
            return Err(LoadError("unsupported shape"));
        }
        if n_layers == 0 || hidden == 0 || bos as usize >= vocab || context <= KEEP_MIN || emb_shift > 31 {
            return Err(LoadError("unsupported shape"));
        }

        let kvd = n_kv_heads * HEAD_DIM;
        let shapes = [(dim, dim), (kvd, dim), (kvd, dim), (dim, dim), (hidden, dim), (hidden, dim), (dim, hidden)];
        let shifts = r.bytes(7 * n_layers)?;
        if shifts.iter().any(|&s| s > 40) {
            return Err(LoadError("bad scale shift"));
        }
        let mut matrices = Vec::with_capacity(7 * n_layers);
        for (i, &shift) in shifts.iter().enumerate() {
            let (rows, cols) = shapes[i % 7];
            let values = unpack_trits(r.bytes(rows * cols.div_ceil(5))?, cols);
            matrices.push(Ternary { cols, values, row_scale: Vec::new(), shift: shift as u32 });
        }
        for (i, m) in matrices.iter_mut().enumerate() {
            m.row_scale = r.u16s(shapes[i % 7].0)?;
        }
        let mut matrices = matrices.into_iter();
        let mut next = || matrices.next().expect("seven matrices per layer");
        let layers = (0..n_layers)
            .map(|_| Layer { wq: next(), wk: next(), wv: next(), wo: next(), w1: next(), w3: next(), w2: next() })
            .collect();

        let nibble = |b: u8| ((b << 4) as i8) >> 4;
        let embedding = r.bytes(vocab * dim / 2)?.iter().flat_map(|&b| [nibble(b), nibble(b >> 4)]).collect();
        let model = Model {
            n_heads,
            n_kv_heads,
            vocab,
            context,
            emb_shift,
            bos,
            c0,
            layers,
            embedding,
            emb_mult: r.u16s(vocab)?,
            norm_gains: r.i16s((2 * n_layers + 1) * dim)?,
            rope: r.i16s(context * HEAD_DIM)?,
            exp: r.u16s(256)?,
            sigmoid: r.bytes(256)?.to_vec(),
            text_offsets: r.u16s(vocab + 1)?,
            text: String::from_utf8(r.bytes(text_len)?.to_vec()).map_err(|_| LoadError("bad vocabulary"))?,
        };
        if !r.0.is_empty() {
            return Err(LoadError("too long"));
        }
        let ends = &model.text_offsets;
        if !model.text.is_ascii() || ends.windows(2).any(|w| w[0] > w[1]) || ends[vocab] as usize != text_len {
            return Err(LoadError("bad vocabulary"));
        }
        Ok(model)
    }

    /// The text of one token (empty for control tokens).
    pub fn piece(&self, token: u16) -> &str {
        let i = token as usize;
        &self.text[self.text_offsets[i] as usize..self.text_offsets[i + 1] as usize]
    }

    /// All ternary weights, in the order the chip stores them.
    pub fn weights(&self) -> impl Iterator<Item = i8> {
        let matrices = |l: &'_ Layer| [&l.wq, &l.wk, &l.wv, &l.wo, &l.w1, &l.w3, &l.w2].map(|m| m.values.clone());
        self.layers.iter().flat_map(matrices).flatten()
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab
    }

    pub fn context(&self) -> usize {
        self.context
    }

    /// The token that starts every story, and ends it when the model picks it.
    pub fn bos(&self) -> u16 {
        self.bos
    }
}

/// The context must hold a typed line (BOS + 48) and more than the tokens kept on a restart.
const KEEP_MIN: usize = 1 + crate::LINE_MAX;
