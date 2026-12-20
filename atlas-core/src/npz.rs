//! NumPy `.npz` reader and writer for the headless bakes and tools that exchange arrays with
//! Python (Periscope's raster pipeline).
//!
//! Reads stored or deflated members of archives written by `np.savez` / `np.savez_compressed`,
//! zip64 included: NumPy forces the zip64 extra field on every member, and Python's `zipfile`
//! moves sizes, offsets and the end record to zip64 once they pass 2 GiB - 1. Members are
//! streamed from the file, so reading an array holds one copy of it. Writes deflated members, as
//! `np.savez_compressed` does, with zip64 records where `zipfile` would write them. Only
//! little-endian C-order arrays of the dtypes below are handled.

use anyhow::{anyhow, bail, Context, Result};
use flate2::{Compression, Crc};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

/// One array: its NumPy dtype string (`<f4`, `<i8`, `|b1`, ...), shape and raw bytes.
pub struct Array {
    pub descr: String,
    pub shape: Vec<usize>,
    pub data: Vec<u8>,
}

impl Array {
    pub fn len(&self) -> usize {
        self.shape.iter().product()
    }

    pub fn f32(&self) -> Result<Vec<f32>> {
        if self.descr != "<f4" {
            bail!("expected <f4, found {}", self.descr);
        }
        Ok(self.data.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())
    }

    /// Values of an `<f8` array.
    pub fn f64(&self) -> Result<Vec<f64>> {
        if self.descr != "<f8" {
            bail!("expected <f8, found {}", self.descr);
        }
        Ok(self.data.chunks_exact(8).map(|b| f64::from_le_bytes(b.try_into().unwrap())).collect())
    }

    /// Values of an `<i4` array.
    pub fn i32(&self) -> Result<Vec<i32>> {
        if self.descr != "<i4" {
            bail!("expected <i4, found {}", self.descr);
        }
        Ok(self.data.chunks_exact(4).map(|b| i32::from_le_bytes(b.try_into().unwrap())).collect())
    }

    /// Signed integers of any width, widened to i64.
    pub fn i64(&self) -> Result<Vec<i64>> {
        let out = match self.descr.as_str() {
            "<i8" => self.data.chunks_exact(8).map(|b| i64::from_le_bytes(b.try_into().unwrap())).collect(),
            "<i4" => self.data.chunks_exact(4).map(|b| i32::from_le_bytes(b.try_into().unwrap()) as i64).collect(),
            other => bail!("expected <i8 or <i4, found {other}"),
        };
        Ok(out)
    }

    /// Bytes of a `|u1` or `|b1` array.
    pub fn u8(&self) -> Result<&[u8]> {
        match self.descr.as_str() {
            "|u1" | "|b1" => Ok(&self.data),
            other => bail!("expected |u1 or |b1, found {other}"),
        }
    }

    /// Values of a `|b1` array.
    pub fn bool(&self) -> Result<Vec<bool>> {
        if self.descr != "|b1" {
            bail!("expected |b1, found {}", self.descr);
        }
        Ok(self.data.iter().map(|&v| v != 0).collect())
    }

    pub fn from_f32(shape: &[usize], values: &[f32]) -> Array {
        Array::from_values(shape, values)
    }

    /// An `<f8` array.
    pub fn from_f64(shape: &[usize], values: &[f64]) -> Array {
        Array::from_values(shape, values)
    }

    /// An `<i4` array.
    pub fn from_i32(shape: &[usize], values: &[i32]) -> Array {
        Array::from_values(shape, values)
    }

    /// An `<i8` array.
    pub fn from_i64(shape: &[usize], values: &[i64]) -> Array {
        Array::from_values(shape, values)
    }

    /// An `|i1` array.
    pub fn from_i8(shape: &[usize], values: &[i8]) -> Array {
        Array::from_values(shape, values)
    }

    /// A `|u1` array.
    pub fn from_u8(shape: &[usize], values: &[u8]) -> Array {
        Array::from_values(shape, values)
    }

    pub fn from_bool(shape: &[usize], values: &[bool]) -> Array {
        Array { descr: "|b1".into(), shape: shape.to_vec(), data: values.iter().map(|&v| v as u8).collect() }
    }

    /// An array of `T`'s dtype holding `values`.
    pub fn from_values<T: Element>(shape: &[usize], values: &[T]) -> Array {
        let mut data = Vec::with_capacity(std::mem::size_of_val(values));
        for v in values {
            data.extend_from_slice(bytemuck::bytes_of(&v.to_le()));
        }
        Array { descr: T::DESCR.into(), shape: shape.to_vec(), data }
    }

    fn item_size(&self) -> Result<usize> {
        item_size(&self.descr)
    }
}

fn item_size(descr: &str) -> Result<usize> {
    match descr {
        "|b1" | "|u1" | "|i1" => Ok(1),
        "<f4" | "<i4" | "<u4" => Ok(4),
        "<f8" | "<i8" | "<u8" => Ok(8),
        other => bail!("unsupported dtype {other}"),
    }
}

/// A numeric type an array can be read into directly, and written from.
pub trait Element: bytemuck::Pod {
    /// The dtype whose items are this type's little-endian bytes.
    const DESCR: &'static str;
    /// Other dtypes read into this type, each item converted from its little-endian bytes.
    const WIDENS: &'static [(&'static str, fn(&[u8]) -> Self)] = &[];
    /// The value with its bytes in little-endian order (or back).
    fn to_le(self) -> Self;
}

macro_rules! element {
    ($t:ty, $descr:literal, |$v:ident| $to_le:expr $(, $from:literal => $widen:expr)*) => {
        impl Element for $t {
            const DESCR: &'static str = $descr;
            const WIDENS: &'static [(&'static str, fn(&[u8]) -> Self)] = &[$(($from, $widen)),*];
            fn to_le(self) -> Self {
                let $v = self;
                $to_le
            }
        }
    };
}

element!(f32, "<f4", |v| f32::from_bits(v.to_bits().to_le()));
element!(f64, "<f8", |v| f64::from_bits(v.to_bits().to_le()));
element!(i32, "<i4", |v| v.to_le());
element!(i64, "<i8", |v| v.to_le(), "<i4" => |b| i32::from_le_bytes(b.try_into().unwrap()) as i64);
element!(i8, "|i1", |v| v);
element!(u8, "|u1", |v| v, "|b1" => |b| b[0]);

/// A member's dtype and shape, from its npy header.
pub struct Header {
    pub descr: String,
    pub shape: Vec<usize>,
}

impl Header {
    /// Item count.
    pub fn len(&self) -> usize {
        self.shape.iter().product()
    }
}

/// Typed values of one array and its shape.
pub struct Values<T> {
    pub shape: Vec<usize>,
    pub data: Vec<T>,
}

struct Member {
    key: String,
    method: u16,
    crc: u32,
    compressed: u64,
    size: u64,
    local: u64,
}

/// An archive opened for reading: its member index is read once, members on demand.
pub struct Archive {
    path: PathBuf,
    file: File,
    members: Vec<Member>,
}

const EOCD: u32 = 0x0605_4b50;
const EOCD64: u32 = 0x0606_4b50;
const EOCD64_LOCATOR: u32 = 0x0706_4b50;
const CENTRAL: u32 = 0x0201_4b50;
const LOCAL: u32 = 0x0403_4b50;
/// Python's `zipfile.ZIP64_LIMIT`: sizes and offsets above it go to zip64 fields.
const ZIP64_LIMIT: u64 = (1 << 31) - 1;

fn u16_at(b: &[u8], o: usize) -> Result<u16> {
    b.get(o..o + 2).map(|s| u16::from_le_bytes([s[0], s[1]])).ok_or_else(|| anyhow!("truncated zip"))
}

fn u32_at(b: &[u8], o: usize) -> Result<u32> {
    b.get(o..o + 4).map(|s| u32::from_le_bytes(s.try_into().unwrap())).ok_or_else(|| anyhow!("truncated zip"))
}

fn u64_at(b: &[u8], o: usize) -> Result<u64> {
    b.get(o..o + 8).map(|s| u64::from_le_bytes(s.try_into().unwrap())).ok_or_else(|| anyhow!("truncated zip"))
}

fn read_at(file: &mut File, offset: u64, len: usize) -> Result<Vec<u8>> {
    let mut buf = vec![0u8; len];
    file.seek(SeekFrom::Start(offset))?;
    file.read_exact(&mut buf)?;
    Ok(buf)
}

impl Archive {
    /// Opens `path` and reads its member index.
    pub fn open(path: &Path) -> Result<Archive> {
        let mut file = File::open(path).with_context(|| format!("reading {}", path.display()))?;
        let members = read_index(&mut file).with_context(|| format!("reading {}", path.display()))?;
        Ok(Archive { path: path.to_path_buf(), file, members })
    }

    /// Member names without `.npy`, in archive order.
    pub fn keys(&self) -> impl Iterator<Item = &str> {
        self.members.iter().map(|m| m.key.as_str())
    }

    /// Whether the archive has a member `key`.
    pub fn contains(&self, key: &str) -> bool {
        self.members.iter().any(|m| m.key == key)
    }

    /// Dtype and shape of `key`, reading only its npy header.
    pub fn header(&mut self, key: &str) -> Result<Header> {
        let path = self.path.clone();
        let (_, _, mut stream) = self.open_member(key)?;
        read_npy_header(&mut stream).with_context(|| format!("{}: parsing {key}", path.display()))
    }

    /// `key` with its raw bytes.
    pub fn read(&mut self, key: &str) -> Result<Array> {
        let path = self.path.clone();
        self.read_member(key, |header, stream| {
            let mut data = vec![0u8; header.len() * item_size(&header.descr)?];
            stream.read_exact(&mut data)?;
            Ok(Array { descr: header.descr.clone(), shape: header.shape.clone(), data })
        })
        .with_context(|| format!("{}: reading {key}", path.display()))
    }

    /// `key`'s values as `T`, read straight from the archive into the returned vector. Accepts
    /// `T::DESCR` and the dtypes `T` widens.
    pub fn read_as<T: Element>(&mut self, key: &str) -> Result<Values<T>> {
        let path = self.path.clone();
        self.read_member(key, |header, stream| {
            let n = header.len();
            let mut data: Vec<T> = vec![T::zeroed(); n];
            if header.descr == T::DESCR {
                stream.read_exact(bytemuck::cast_slice_mut(&mut data))?;
                if cfg!(target_endian = "big") {
                    data.iter_mut().for_each(|v| *v = v.to_le());
                }
            } else if let Some(&(_, widen)) = T::WIDENS.iter().find(|(d, _)| *d == header.descr) {
                let size = item_size(&header.descr)?;
                let mut chunk = vec![0u8; size * 65536];
                for out in data.chunks_mut(65536) {
                    let bytes = &mut chunk[..out.len() * size];
                    stream.read_exact(bytes)?;
                    for (o, b) in out.iter_mut().zip(bytes.chunks_exact(size)) {
                        *o = widen(b);
                    }
                }
            } else {
                let mut accepted = vec![T::DESCR];
                accepted.extend(T::WIDENS.iter().map(|(d, _)| *d));
                bail!("expected {}, found {}", accepted.join(" or "), header.descr);
            }
            Ok(Values { shape: header.shape.clone(), data })
        })
        .with_context(|| format!("{}: reading {key}", path.display()))
    }

    /// `key`'s items at the ascending flat indices `at`, as `T` (its dtype or one it widens),
    /// with the array's shape; the member is streamed, never held whole.
    pub fn read_at<T: Element>(&mut self, key: &str, at: &[u32]) -> Result<Values<T>> {
        let path = self.path.clone();
        self.read_member(key, |header, stream| {
            let convert: fn(&[u8]) -> T = if header.descr == T::DESCR {
                |b| bytemuck::pod_read_unaligned::<T>(b).to_le()
            } else if let Some(&(_, widen)) = T::WIDENS.iter().find(|(d, _)| *d == header.descr) {
                widen
            } else {
                bail!("expected {} or a dtype it widens, found {}", T::DESCR, header.descr);
            };
            if at.windows(2).any(|w| w[0] >= w[1]) || at.last().is_some_and(|&i| i as usize >= header.len()) {
                bail!("indices must ascend within the array");
            }
            let size = item_size(&header.descr)?;
            let mut chunk = vec![0u8; size * 65536];
            let (mut data, mut next, mut start) = (Vec::with_capacity(at.len()), 0usize, 0usize);
            while next < at.len() {
                let n = 65536.min(header.len() - start);
                stream.read_exact(&mut chunk[..n * size])?;
                while next < at.len() && (at[next] as usize) < start + n {
                    let i = at[next] as usize - start;
                    data.push(convert(&chunk[i * size..(i + 1) * size]));
                    next += 1;
                }
                start += n;
            }
            Ok(Values { shape: header.shape.clone(), data })
        })
        .with_context(|| format!("{}: reading {key}", path.display()))
    }

    /// `key`'s values as bool, from a `|b1` array.
    pub fn read_bool(&mut self, key: &str) -> Result<Values<bool>> {
        let path = self.path.clone();
        self.read_member(key, |header, stream| {
            if header.descr != "|b1" {
                bail!("expected |b1, found {}", header.descr);
            }
            let mut data = vec![0u8; header.len()];
            stream.read_exact(&mut data)?;
            if let Some(bad) = data.iter().find(|&&v| v > 1) {
                bail!("bool byte {bad}");
            }
            let mut data = std::mem::ManuallyDrop::new(data);
            // SAFETY: bool has u8's size and alignment, and every byte is 0 or 1.
            let data = unsafe { Vec::from_raw_parts(data.as_mut_ptr() as *mut bool, data.len(), data.capacity()) };
            Ok(Values { shape: header.shape.clone(), data })
        })
        .with_context(|| format!("{}: reading {key}", path.display()))
    }

    /// The member's CRC, uncompressed size and its decompressed bytes from the start.
    fn open_member(&mut self, key: &str) -> Result<(u32, u64, Box<dyn Read + '_>)> {
        let m = self
            .members
            .iter()
            .find(|m| m.key == key)
            .ok_or_else(|| anyhow!("{} has no '{key}'", self.path.display()))?;
        let (method, crc, compressed, size, local) = (m.method, m.crc, m.compressed, m.size, m.local);
        let head = read_at(&mut self.file, local, 30)?;
        if u32_at(&head, 0)? != LOCAL {
            bail!("bad local header for {key}");
        }
        let start = local + 30 + u16_at(&head, 26)? as u64 + u16_at(&head, 28)? as u64;
        self.file.seek(SeekFrom::Start(start))?;
        let raw = (&mut self.file).take(compressed);
        let stream: Box<dyn Read> = match method {
            0 => Box::new(raw),
            8 => Box::new(flate2::bufread::DeflateDecoder::new(BufReader::with_capacity(1 << 20, raw))),
            other => bail!("{key}: unsupported zip method {other}"),
        };
        Ok((crc, size, stream))
    }

    /// Runs `body` on the member's stream after its npy header, then reads the rest of the
    /// member and checks its size and CRC.
    fn read_member<R>(&mut self, key: &str, body: impl FnOnce(&Header, &mut dyn Read) -> Result<R>) -> Result<R> {
        let (crc, size, stream) = self.open_member(key)?;
        let mut stream = flate2::CrcReader::new(stream);
        let header = read_npy_header(&mut stream)?;
        let left = size.saturating_sub(stream.crc().amount() as u64);
        let need = item_size(&header.descr)
            .ok()
            .and_then(|item| header.shape.iter().try_fold(item as u64, |a, &d| a.checked_mul(d as u64)));
        if need.is_some_and(|n| n > left) {
            bail!("{key}: shape {:?} needs more bytes than the member holds", header.shape);
        }
        let out = body(&header, &mut stream)?;
        std::io::copy(&mut stream, &mut std::io::sink())?;
        let got = stream.crc();
        if got.sum() != crc || (got.amount() as u64) != (size & 0xFFFF_FFFF) {
            bail!("{key}: CRC or size mismatch, the archive is damaged");
        }
        Ok(out)
    }
}

/// The central directory, located from the end record (zip64 when present).
fn read_index(file: &mut File) -> Result<Vec<Member>> {
    let len = file.seek(SeekFrom::End(0))?;
    let tail_len = len.min(22 + 65535 + 20) as usize;
    let tail_at = len - tail_len as u64;
    let tail = read_at(file, tail_at, tail_len)?;
    let eocd = (0..tail_len.saturating_sub(21))
        .rev()
        .find(|&o| {
            u32_at(&tail, o).ok() == Some(EOCD)
                && u16_at(&tail, o + 20).is_ok_and(|c| o + 22 + c as usize <= tail_len)
        })
        .ok_or_else(|| anyhow!("not a zip archive"))?;
    let mut entries = u16_at(&tail, eocd + 10)? as u64;
    let mut cd_size = u32_at(&tail, eocd + 12)? as u64;
    let mut cd_offset = u32_at(&tail, eocd + 16)? as u64;
    if eocd >= 20 && u32_at(&tail, eocd - 20)? == EOCD64_LOCATOR {
        let at = u64_at(&tail, eocd - 20 + 8)?;
        let rec = read_at(file, at, 56)?;
        if u32_at(&rec, 0)? != EOCD64 {
            bail!("bad zip64 end record");
        }
        entries = u64_at(&rec, 32)?;
        cd_size = u64_at(&rec, 40)?;
        cd_offset = u64_at(&rec, 48)?;
    }
    let cd = read_at(file, cd_offset, cd_size as usize)?;
    let mut members = Vec::with_capacity(entries as usize);
    let mut at = 0usize;
    for _ in 0..entries {
        if u32_at(&cd, at)? != CENTRAL {
            bail!("bad central directory entry");
        }
        if u16_at(&cd, at + 8)? & 1 != 0 {
            bail!("encrypted members are not supported");
        }
        let method = u16_at(&cd, at + 10)?;
        let crc = u32_at(&cd, at + 16)?;
        let mut compressed = u32_at(&cd, at + 20)? as u64;
        let mut size = u32_at(&cd, at + 24)? as u64;
        let name_len = u16_at(&cd, at + 28)? as usize;
        let extra_len = u16_at(&cd, at + 30)? as usize;
        let comment_len = u16_at(&cd, at + 32)? as usize;
        let mut local = u32_at(&cd, at + 42)? as u64;
        let name = String::from_utf8_lossy(cd.get(at + 46..at + 46 + name_len).ok_or_else(|| anyhow!("truncated zip"))?)
            .into_owned();
        // Zip64: the saturated 32-bit fields are given, in this order, in extra field 0x0001.
        let mut e = at + 46 + name_len;
        let extra_end = e + extra_len;
        while e + 4 <= extra_end {
            let id = u16_at(&cd, e)?;
            let len = u16_at(&cd, e + 2)? as usize;
            if id == 1 {
                let mut f = e + 4;
                for field in [&mut size, &mut compressed, &mut local] {
                    if *field == 0xFFFF_FFFF {
                        *field = u64_at(&cd, f)?;
                        f += 8;
                    }
                }
            }
            e += 4 + len;
        }
        at = extra_end + comment_len;
        let key = name.strip_suffix(".npy").unwrap_or(&name).to_string();
        members.push(Member { key, method, crc, compressed, size, local });
    }
    Ok(members)
}

/// Every array in the archive, keyed by member name without `.npy`.
pub fn read(path: &Path) -> Result<Vec<(String, Array)>> {
    let mut archive = Archive::open(path)?;
    let keys: Vec<String> = archive.keys().map(str::to_string).collect();
    keys.into_iter()
        .map(|key| {
            let array = archive.read(&key)?;
            Ok((key, array))
        })
        .collect()
}

/// The value text after `'key':` in a NumPy header dict.
fn header_value<'a>(header: &'a str, key: &str) -> Result<&'a str> {
    let tag = format!("'{key}':");
    let at = header.find(&tag).ok_or_else(|| anyhow!("npy header has no {key}"))?;
    Ok(header[at + tag.len()..].trim_start())
}

fn read_npy_header(stream: &mut dyn Read) -> Result<Header> {
    let mut lead = [0u8; 10];
    stream.read_exact(&mut lead).context("not an npy array")?;
    if &lead[..6] != b"\x93NUMPY" {
        bail!("not an npy array");
    }
    let header_len = match lead[6] {
        1 => u16_at(&lead, 8)? as usize,
        2 | 3 => {
            let mut rest = [0u8; 2];
            stream.read_exact(&mut rest)?;
            u32::from_le_bytes([lead[8], lead[9], rest[0], rest[1]]) as usize
        }
        v => bail!("npy version {v}"),
    };
    let mut text = vec![0u8; header_len];
    stream.read_exact(&mut text).context("truncated npy")?;
    let header = std::str::from_utf8(&text)?;
    let descr = header_value(header, "descr")?;
    let descr = descr
        .strip_prefix('\'')
        .and_then(|s| s.split('\'').next())
        .ok_or_else(|| anyhow!("unreadable descr"))?
        .to_string();
    if header_value(header, "fortran_order")?.starts_with("True") {
        bail!("Fortran-order arrays are not supported");
    }
    let shape_text = header_value(header, "shape")?;
    let shape_text = shape_text
        .strip_prefix('(')
        .and_then(|s| s.split(')').next())
        .ok_or_else(|| anyhow!("unreadable shape"))?;
    let shape = shape_text
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.parse::<usize>().map_err(|e| anyhow!("shape {s}: {e}")))
        .collect::<Result<Vec<_>>>()?;
    Ok(Header { descr, shape })
}

/// The npy header of `array`, padded as NumPy pads it.
fn npy_header(array: &Array) -> Result<Vec<u8>> {
    if array.data.len() != array.len() * array.item_size()? {
        bail!("array data does not match its shape");
    }
    npy_header_of(&array.descr, &array.shape)
}

fn npy_header_of(descr: &str, shape: &[usize]) -> Result<Vec<u8>> {
    let shape = match shape.len() {
        1 => format!("({},)", shape[0]),
        _ => format!("({})", shape.iter().map(usize::to_string).collect::<Vec<_>>().join(", ")),
    };
    let mut header = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape}, }}");
    // NumPy pads the header with spaces so the data starts 64-byte aligned, ending in a newline.
    while (10 + header.len() + 1) % 64 != 0 {
        header.push(' ');
    }
    header.push('\n');
    let mut out = Vec::with_capacity(10 + header.len());
    out.extend_from_slice(b"\x93NUMPY\x01\x00");
    out.extend_from_slice(&(header.len() as u16).to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    Ok(out)
}

pub fn npy_bytes(array: &Array) -> Result<Vec<u8>> {
    let mut out = npy_header(array)?;
    out.extend_from_slice(&array.data);
    Ok(out)
}

/// Counts the bytes written through it.
struct Counted<W> {
    inner: W,
    n: u64,
}

impl<W: Write> Write for Counted<W> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let n = self.inner.write(buf)?;
        self.n += n as u64;
        Ok(n)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

/// Write `arrays` as a deflated archive, atomically: to `<path>.building`, then renamed.
pub fn write(path: &Path, arrays: &[(&str, &Array)]) -> Result<()> {
    let members = arrays
        .iter()
        .map(|(key, array)| Ok((format!("{key}.npy"), npy_header(array)?, array.data.len() as u64)))
        .collect::<Result<Vec<_>>>()?;
    atomic(path, |path| {
        write_archive(path, &members, |index, header, out| {
            let mut crc = Crc::new();
            crc.update(header);
            crc.update(&arrays[index].1.data);
            let mut encoder = flate2::write::DeflateEncoder::new(Counted { inner: out, n: 0 }, Compression::new(6));
            encoder.write_all(header)?;
            encoder.write_all(&arrays[index].1.data)?;
            Ok((encoder.finish()?.n, crc.sum()))
        })
    })
}

/// One member for [`write_members`]: its dtype, shape, and a function filling any byte range of
/// its data (little-endian items, C order), so that the data need not be held whole.
pub struct Source<'a> {
    key: String,
    descr: String,
    shape: Vec<usize>,
    body: Body<'a>,
}

enum Body<'a> {
    Fill(Box<dyn Fn(usize, &mut [u8]) + Sync + 'a>),
    Deflated(Deflating),
}

/// A member's stream deflated as its data arrives, for data made a piece at a time and not
/// kept: the npy header and each piece are deflated as [`write_members`] deflates a member,
/// every chunk ending in a sync flush; the archive adds the final block.
pub struct Deflating {
    descr: String,
    shape: Vec<usize>,
    level: u32,
    size: u64,
    crc: Crc,
    bytes: Vec<u8>,
}

impl Deflating {
    pub fn new<T: Element>(shape: &[usize], level: u32) -> Result<Deflating> {
        let header = npy_header_of(T::DESCR, shape)?;
        let mut deflating = Deflating { descr: T::DESCR.into(), shape: shape.to_vec(), level, size: 0, crc: Crc::new(), bytes: Vec::new() };
        let (_, crc) = deflate_chunks(&mut deflating.bytes, &header, 0, &|_, _| {}, level, false)?;
        deflating.crc = crc;
        Ok(deflating)
    }

    /// Append `values`, the next items in C order.
    pub fn push<T: Element + Sync>(&mut self, values: &[T]) -> Result<()> {
        if T::DESCR != self.descr {
            bail!("pushing {} items into a {} array", T::DESCR, self.descr);
        }
        let (_, crc) = deflate_chunks(&mut self.bytes, &[], std::mem::size_of_val(values), &|offset, out| copy_le(values, offset, out), self.level, false)?;
        self.crc.combine(&crc);
        self.size += std::mem::size_of_val(values) as u64;
        Ok(())
    }
}

impl<'a> Source<'a> {
    /// `fill(offset, out)` writes the data's bytes `offset..offset + out.len()` into `out`.
    pub fn new(key: &str, descr: &str, shape: &[usize], fill: impl Fn(usize, &mut [u8]) + Sync + 'a) -> Source<'a> {
        Source { key: key.into(), descr: descr.into(), shape: shape.to_vec(), body: Body::Fill(Box::new(fill)) }
    }

    /// A member deflated already; its pieces must make up the whole array.
    pub fn deflated(key: &str, deflating: Deflating) -> Source<'a> {
        Source { key: key.into(), descr: deflating.descr.clone(), shape: deflating.shape.clone(), body: Body::Deflated(deflating) }
    }

    /// An array of `T`'s dtype whose items are `parts` one after another.
    pub fn parts<T: Element + Sync>(key: &str, shape: &[usize], parts: Vec<&'a [T]>) -> Source<'a> {
        let size = std::mem::size_of::<T>();
        Source::new(key, T::DESCR, shape, move |offset, out| {
            let (mut start, mut done) = (0usize, 0usize);
            for part in &parts {
                let bytes = part.len() * size;
                if done < out.len() && offset + done < start + bytes {
                    let from = offset + done - start;
                    let n = (bytes - from).min(out.len() - done);
                    copy_le(part, from, &mut out[done..done + n]);
                    done += n;
                }
                start += bytes;
            }
        })
    }
}

/// `values`' little-endian bytes `from..from + out.len()`.
fn copy_le<T: Element>(values: &[T], from: usize, out: &mut [u8]) {
    if cfg!(target_endian = "little") {
        out.copy_from_slice(&bytemuck::cast_slice::<T, u8>(values)[from..from + out.len()]);
    } else {
        let size = std::mem::size_of::<T>();
        for (i, o) in out.iter_mut().enumerate() {
            let at = from + i;
            *o = bytemuck::bytes_of(&values[at / size].to_le())[at % size];
        }
    }
}

/// Input bytes each deflated on its own; a member's chunks join into one stream.
const CHUNK: usize = 1 << 20;

/// Write `members` as a deflated archive, atomically, deflating at `level` in parallel: each
/// member's stream is cut into 1 MiB chunks deflated independently on rayon's pool, every chunk
/// but the last ending in a sync flush, so they join into one deflate stream any reader takes.
/// The bytes depend only on the members and `level`; they differ from [`write`]'s.
pub fn write_members(path: &Path, members: &[Source], level: u32) -> Result<()> {
    let entries = members
        .iter()
        .map(|m| {
            let array = Array { descr: m.descr.clone(), shape: m.shape.clone(), data: Vec::new() };
            let size = (array.len() * array.item_size()?) as u64;
            Ok((format!("{}.npy", m.key), npy_header_of(&array.descr, &array.shape)?, size))
        })
        .collect::<Result<Vec<_>>>()?;
    atomic(path, |path| {
        write_archive(path, &entries, |index, header, out| match &members[index].body {
            Body::Fill(fill) => deflate_chunks(out, header, entries[index].2 as usize, &**fill, level, true).map(|(n, crc)| (n, crc.sum())),
            Body::Deflated(d) => {
                if d.size != entries[index].2 {
                    bail!("{}: {} bytes pushed for an array of {}", entries[index].0, d.size, entries[index].2);
                }
                let end = deflate_chunk(&[], level, true)?;
                out.write_all(&d.bytes)?;
                out.write_all(&end)?;
                Ok(((d.bytes.len() + end.len()) as u64, d.crc.sum()))
            }
        })
    })
}

/// Deflate `header` then `size` bytes from `fill` into `out`, the last chunk finishing the stream
/// when `finish`: (bytes written, CRC).
fn deflate_chunks(
    out: &mut dyn Write,
    header: &[u8],
    size: usize,
    fill: &(dyn Fn(usize, &mut [u8]) + Sync),
    level: u32,
    finish: bool,
) -> Result<(u64, Crc)> {
    use rayon::prelude::*;
    let total = header.len() + size;
    let chunks = total.div_ceil(CHUNK);
    let batch = 4 * rayon::current_num_threads();
    let (mut crc, mut written) = (Crc::new(), 0u64);
    for first in (0..chunks).step_by(batch) {
        let done: Vec<(Vec<u8>, Crc)> = (first..(first + batch).min(chunks))
            .into_par_iter()
            .map(|i| {
                let (a, b) = (i * CHUNK, ((i + 1) * CHUNK).min(total));
                let mut input = vec![0u8; b - a];
                if a < header.len() {
                    let end = header.len().min(b);
                    input[..end - a].copy_from_slice(&header[a..end]);
                }
                if b > header.len() {
                    let from = a.max(header.len());
                    fill(from - header.len(), &mut input[from - a..]);
                }
                let mut crc = Crc::new();
                crc.update(&input);
                let last = finish && i + 1 == chunks;
                Ok((deflate_chunk(&input, level, last)?, crc))
            })
            .collect::<Result<_>>()?;
        for (bytes, part) in done {
            out.write_all(&bytes)?;
            written += bytes.len() as u64;
            crc.combine(&part);
        }
    }
    Ok((written, crc))
}

/// Raw deflate of `input` with a fresh window, ended by a sync flush, or finished when `last`.
fn deflate_chunk(input: &[u8], level: u32, last: bool) -> Result<Vec<u8>> {
    use flate2::{Compress, FlushCompress, Status};
    let mut compress = Compress::new(Compression::new(level), false);
    let mut output = Vec::with_capacity(input.len() + input.len() / 8 + 1024);
    let flush = if last { FlushCompress::Finish } else { FlushCompress::Sync };
    loop {
        let consumed = compress.total_in() as usize;
        let status = compress.compress_vec(&input[consumed..], &mut output, flush)?;
        let flushed = compress.total_in() as usize == input.len() && output.len() < output.capacity();
        if (last && status == Status::StreamEnd) || (!last && flushed) {
            return Ok(output);
        }
        output.reserve(output.capacity());
    }
}

fn atomic(path: &Path, body: impl FnOnce(&Path) -> Result<()>) -> Result<()> {
    let mut building = path.as_os_str().to_owned();
    building.push(".building");
    let building = PathBuf::from(building);
    body(&building).with_context(|| format!("writing {}", building.display()))?;
    std::fs::rename(&building, path).with_context(|| format!("renaming to {}", path.display()))?;
    Ok(())
}

/// The zip around `members` (name, npy header, data size): `body(index, header, out)` writes a
/// member's deflated stream and returns its size and CRC, patched into the local header after.
fn write_archive(
    path: &Path,
    members: &[(String, Vec<u8>, u64)],
    mut body: impl FnMut(usize, &[u8], &mut dyn Write) -> Result<(u64, u32)>,
) -> Result<()> {
    let mut out = BufWriter::with_capacity(1 << 20, File::create(path)?);
    // Fixed 1980-01-01 timestamps: the bytes depend only on the arrays.
    let mut central: Vec<u8> = Vec::new();
    let mut offset = 0u64;
    for (index, (name, header, data_len)) in members.iter().enumerate() {
        let size = header.len() as u64 + data_len;
        // Deflate can grow incompressible data a little; reserve zip64 sizes for any member
        // that may end up over the limit, as the sizes are only known once it is written.
        let zip64_local = size + size / 1000 + 1024 > ZIP64_LIMIT;

        let fixed = |b: &mut Vec<u8>, version: u16, crc: u32, compressed: u32, size: u32, extra_len: u16| {
            b.extend_from_slice(&version.to_le_bytes()); // version needed
            b.extend_from_slice(&0u16.to_le_bytes()); // flags
            b.extend_from_slice(&8u16.to_le_bytes()); // deflate
            b.extend_from_slice(&0u16.to_le_bytes()); // time
            b.extend_from_slice(&0x21u16.to_le_bytes()); // date
            b.extend_from_slice(&crc.to_le_bytes());
            b.extend_from_slice(&compressed.to_le_bytes());
            b.extend_from_slice(&size.to_le_bytes());
            b.extend_from_slice(&(name.len() as u16).to_le_bytes());
            b.extend_from_slice(&extra_len.to_le_bytes());
        };

        let mut local = Vec::with_capacity(30 + name.len() + 20);
        local.extend_from_slice(&LOCAL.to_le_bytes());
        if zip64_local {
            fixed(&mut local, 45, 0, 0xFFFF_FFFF, 0xFFFF_FFFF, 20);
        } else {
            fixed(&mut local, 20, 0, 0, size as u32, 0);
        }
        local.extend_from_slice(name.as_bytes());
        if zip64_local {
            local.extend_from_slice(&1u16.to_le_bytes());
            local.extend_from_slice(&16u16.to_le_bytes());
            local.extend_from_slice(&size.to_le_bytes());
            local.extend_from_slice(&0u64.to_le_bytes());
        }
        out.write_all(&local)?;

        let (compressed, crc) = body(index, header, &mut out)?;
        let end = offset + local.len() as u64 + compressed;
        if compressed > ZIP64_LIMIT && !zip64_local {
            bail!("{name}: deflated size {compressed} needs zip64, not reserved");
        }
        // The CRC and compressed size are known now: patch them into the local header.
        out.seek(SeekFrom::Start(offset + 14))?;
        out.write_all(&crc.to_le_bytes())?;
        if zip64_local {
            out.seek(SeekFrom::Start(offset + 30 + name.len() as u64 + 12))?;
            out.write_all(&compressed.to_le_bytes())?;
        } else {
            out.write_all(&(compressed as u32).to_le_bytes())?;
        }
        out.seek(SeekFrom::Start(end))?;

        // Central directory entry, with zip64 fields where `zipfile._write_end_record` puts them.
        let mut extra: Vec<u64> = Vec::new();
        let (mut c32, mut s32, mut o32) = (compressed as u32, size as u32, offset as u32);
        if size > ZIP64_LIMIT || compressed > ZIP64_LIMIT {
            extra.extend([size, compressed]);
            (c32, s32) = (0xFFFF_FFFF, 0xFFFF_FFFF);
        }
        if offset > ZIP64_LIMIT {
            extra.push(offset);
            o32 = 0xFFFF_FFFF;
        }
        let version: u16 = if extra.is_empty() { 20 } else { 45 };
        let extra_len = if extra.is_empty() { 0 } else { 4 + 8 * extra.len() as u16 };
        central.extend_from_slice(&CENTRAL.to_le_bytes());
        central.extend_from_slice(&version.to_le_bytes()); // version made by
        fixed(&mut central, version, crc, c32, s32, extra_len);
        central.extend_from_slice(&0u16.to_le_bytes()); // comment length
        central.extend_from_slice(&0u16.to_le_bytes()); // disk
        central.extend_from_slice(&0u16.to_le_bytes()); // internal attributes
        central.extend_from_slice(&0u32.to_le_bytes()); // external attributes
        central.extend_from_slice(&o32.to_le_bytes());
        central.extend_from_slice(name.as_bytes());
        if !extra.is_empty() {
            central.extend_from_slice(&1u16.to_le_bytes());
            central.extend_from_slice(&(8 * extra.len() as u16).to_le_bytes());
            for v in extra {
                central.extend_from_slice(&v.to_le_bytes());
            }
        }
        offset = end;
    }
    let cd_offset = offset;
    let cd_size = central.len() as u64;
    let entries = members.len() as u64;
    out.write_all(&central)?;
    if entries > 0xFFFF || cd_offset > ZIP64_LIMIT || cd_size > ZIP64_LIMIT {
        let eocd64_at = cd_offset + cd_size;
        out.write_all(&EOCD64.to_le_bytes())?;
        out.write_all(&44u64.to_le_bytes())?; // record size after this field
        out.write_all(&45u16.to_le_bytes())?; // version made by
        out.write_all(&45u16.to_le_bytes())?; // version needed
        out.write_all(&0u32.to_le_bytes())?; // disk
        out.write_all(&0u32.to_le_bytes())?; // disk of the central directory
        out.write_all(&entries.to_le_bytes())?;
        out.write_all(&entries.to_le_bytes())?;
        out.write_all(&cd_size.to_le_bytes())?;
        out.write_all(&cd_offset.to_le_bytes())?;
        out.write_all(&EOCD64_LOCATOR.to_le_bytes())?;
        out.write_all(&0u32.to_le_bytes())?;
        out.write_all(&eocd64_at.to_le_bytes())?;
        out.write_all(&1u32.to_le_bytes())?;
    }
    out.write_all(&EOCD.to_le_bytes())?;
    out.write_all(&0u16.to_le_bytes())?;
    out.write_all(&0u16.to_le_bytes())?;
    out.write_all(&(entries.min(0xFFFF) as u16).to_le_bytes())?;
    out.write_all(&(entries.min(0xFFFF) as u16).to_le_bytes())?;
    out.write_all(&(cd_size.min(0xFFFF_FFFF) as u32).to_le_bytes())?;
    out.write_all(&(cd_offset.min(0xFFFF_FFFF) as u32).to_le_bytes())?;
    out.write_all(&0u16.to_le_bytes())?;
    out.flush()?;
    Ok(())
}
