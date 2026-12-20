//! Minimal NumPy `.npz` reader and writer for the headless bakes that exchange arrays with
//! Python tools (Periscope's raster pipeline).
//!
//! Reads stored or deflated members of archives written by `np.savez` / `np.savez_compressed`,
//! including the zip64 extra fields NumPy forces on every member. Writes deflated members, as
//! `np.savez_compressed` does. Only little-endian C-order arrays of the dtypes below are handled.

use anyhow::{anyhow, bail, Context, Result};
use flate2::{Compression, Crc};
use std::io::{Read, Write};
use std::path::Path;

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

    /// Signed integers of any width, widened to i64.
    pub fn i64(&self) -> Result<Vec<i64>> {
        let out = match self.descr.as_str() {
            "<i8" => self.data.chunks_exact(8).map(|b| i64::from_le_bytes(b.try_into().unwrap())).collect(),
            "<i4" => self.data.chunks_exact(4).map(|b| i32::from_le_bytes(b.try_into().unwrap()) as i64).collect(),
            other => bail!("expected <i8 or <i4, found {other}"),
        };
        Ok(out)
    }

    pub fn from_f32(shape: &[usize], values: &[f32]) -> Array {
        Array {
            descr: "<f4".into(),
            shape: shape.to_vec(),
            data: values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        }
    }

    pub fn from_bool(shape: &[usize], values: &[bool]) -> Array {
        Array { descr: "|b1".into(), shape: shape.to_vec(), data: values.iter().map(|&v| v as u8).collect() }
    }

    fn item_size(&self) -> Result<usize> {
        match self.descr.as_str() {
            "|b1" | "|u1" | "|i1" => Ok(1),
            "<f4" | "<i4" | "<u4" => Ok(4),
            "<f8" | "<i8" | "<u8" => Ok(8),
            other => bail!("unsupported dtype {other}"),
        }
    }
}

fn u16_at(b: &[u8], o: usize) -> Result<u16> {
    b.get(o..o + 2).map(|s| u16::from_le_bytes([s[0], s[1]])).ok_or_else(|| anyhow!("truncated zip"))
}

fn u32_at(b: &[u8], o: usize) -> Result<u32> {
    b.get(o..o + 4).map(|s| u32::from_le_bytes(s.try_into().unwrap())).ok_or_else(|| anyhow!("truncated zip"))
}

fn u64_at(b: &[u8], o: usize) -> Result<u64> {
    b.get(o..o + 8).map(|s| u64::from_le_bytes(s.try_into().unwrap())).ok_or_else(|| anyhow!("truncated zip"))
}

/// Every array in the archive, keyed by member name without `.npy`.
pub fn read(path: &Path) -> Result<Vec<(String, Array)>> {
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    let eocd = (0..bytes.len().saturating_sub(21))
        .rev()
        .find(|&o| bytes[o..o + 4] == [0x50, 0x4b, 0x05, 0x06])
        .ok_or_else(|| anyhow!("{} is not a zip archive", path.display()))?;
    let entries = u16_at(&bytes, eocd + 10)? as usize;
    let mut at = u32_at(&bytes, eocd + 16)? as usize;
    let mut out = Vec::with_capacity(entries);
    for _ in 0..entries {
        if u32_at(&bytes, at)? != 0x0201_4b50 {
            bail!("bad central directory entry");
        }
        let method = u16_at(&bytes, at + 10)?;
        let mut compressed = u32_at(&bytes, at + 20)? as u64;
        let mut size = u32_at(&bytes, at + 24)? as u64;
        let name_len = u16_at(&bytes, at + 28)? as usize;
        let extra_len = u16_at(&bytes, at + 30)? as usize;
        let comment_len = u16_at(&bytes, at + 32)? as usize;
        let mut local = u32_at(&bytes, at + 42)? as u64;
        let name = String::from_utf8_lossy(
            bytes.get(at + 46..at + 46 + name_len).ok_or_else(|| anyhow!("truncated zip"))?,
        )
        .into_owned();
        // Zip64: the saturated 32-bit fields are given, in this order, in extra field 0x0001.
        let mut e = at + 46 + name_len;
        let extra_end = e + extra_len;
        while e + 4 <= extra_end {
            let id = u16_at(&bytes, e)?;
            let len = u16_at(&bytes, e + 2)? as usize;
            if id == 1 {
                let mut f = e + 4;
                for field in [&mut size, &mut compressed, &mut local] {
                    if *field == 0xFFFF_FFFF {
                        *field = u64_at(&bytes, f)?;
                        f += 8;
                    }
                }
            }
            e += 4 + len;
        }
        at = extra_end + comment_len;

        let local = local as usize;
        if u32_at(&bytes, local)? != 0x0403_4b50 {
            bail!("bad local header for {name}");
        }
        let start = local + 30 + u16_at(&bytes, local + 26)? as usize + u16_at(&bytes, local + 28)? as usize;
        let raw = bytes
            .get(start..start + compressed as usize)
            .ok_or_else(|| anyhow!("truncated member {name}"))?;
        let data = match method {
            0 => raw.to_vec(),
            8 => {
                let mut data = Vec::with_capacity(size as usize);
                flate2::read::DeflateDecoder::new(raw).read_to_end(&mut data)?;
                data
            }
            other => bail!("{name}: unsupported zip method {other}"),
        };
        let key = name.strip_suffix(".npy").unwrap_or(&name).to_string();
        out.push((key.clone(), parse_npy(&data).with_context(|| format!("parsing {name}"))?));
    }
    Ok(out)
}

/// The value text after `'key':` in a NumPy header dict.
fn header_value<'a>(header: &'a str, key: &str) -> Result<&'a str> {
    let tag = format!("'{key}':");
    let at = header.find(&tag).ok_or_else(|| anyhow!("npy header has no {key}"))?;
    Ok(header[at + tag.len()..].trim_start())
}

fn parse_npy(data: &[u8]) -> Result<Array> {
    if data.len() < 10 || &data[..6] != b"\x93NUMPY" {
        bail!("not an npy array");
    }
    let (header_len, offset) = match data[6] {
        1 => (u16_at(data, 8)? as usize, 10),
        2 | 3 => (u32_at(data, 8)? as usize, 12),
        v => bail!("npy version {v}"),
    };
    let header = std::str::from_utf8(data.get(offset..offset + header_len).ok_or_else(|| anyhow!("truncated npy"))?)?;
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
    let mut array = Array { descr, shape, data: Vec::new() };
    let body = &data[offset + header_len..];
    let want = array.len() * array.item_size()?;
    if body.len() < want {
        bail!("npy body has {} bytes, shape needs {want}", body.len());
    }
    array.data = body[..want].to_vec();
    Ok(array)
}

pub fn npy_bytes(array: &Array) -> Result<Vec<u8>> {
    if array.data.len() != array.len() * array.item_size()? {
        bail!("array data does not match its shape");
    }
    let shape = match array.shape.len() {
        1 => format!("({},)", array.shape[0]),
        _ => format!("({})", array.shape.iter().map(usize::to_string).collect::<Vec<_>>().join(", ")),
    };
    let mut header = format!("{{'descr': '{}', 'fortran_order': False, 'shape': {shape}, }}", array.descr);
    // NumPy pads the header with spaces so the data starts 64-byte aligned, ending in a newline.
    while (10 + header.len() + 1) % 64 != 0 {
        header.push(' ');
    }
    header.push('\n');
    let mut out = Vec::with_capacity(10 + header.len() + array.data.len());
    out.extend_from_slice(b"\x93NUMPY\x01\x00");
    out.extend_from_slice(&(header.len() as u16).to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    out.extend_from_slice(&array.data);
    Ok(out)
}

/// Write `arrays` as a deflated archive, atomically: to `<path>.building`, then renamed.
pub fn write(path: &Path, arrays: &[(&str, &Array)]) -> Result<()> {
    let mut zip: Vec<u8> = Vec::new();
    let mut central: Vec<u8> = Vec::new();
    for (key, array) in arrays {
        let name = format!("{key}.npy");
        let raw = npy_bytes(array)?;
        let mut crc = Crc::new();
        crc.update(&raw);
        let mut encoder = flate2::write::DeflateEncoder::new(Vec::new(), Compression::new(6));
        encoder.write_all(&raw)?;
        let packed = encoder.finish()?;
        let offset = zip.len();
        if raw.len() > u32::MAX as usize || packed.len() > u32::MAX as usize || offset > u32::MAX as usize {
            bail!("{name} needs zip64, which this writer does not produce");
        }
        // Fixed 1980-01-01 timestamp: the bytes depend only on the arrays.
        let common = |b: &mut Vec<u8>| {
            b.extend_from_slice(&20u16.to_le_bytes()); // version needed
            b.extend_from_slice(&0u16.to_le_bytes()); // flags
            b.extend_from_slice(&8u16.to_le_bytes()); // deflate
            b.extend_from_slice(&0u16.to_le_bytes()); // time
            b.extend_from_slice(&0x21u16.to_le_bytes()); // date
            b.extend_from_slice(&crc.sum().to_le_bytes());
            b.extend_from_slice(&(packed.len() as u32).to_le_bytes());
            b.extend_from_slice(&(raw.len() as u32).to_le_bytes());
            b.extend_from_slice(&(name.len() as u16).to_le_bytes());
            b.extend_from_slice(&0u16.to_le_bytes()); // extra length
        };
        zip.extend_from_slice(&0x0403_4b50u32.to_le_bytes());
        common(&mut zip);
        zip.extend_from_slice(name.as_bytes());
        zip.extend_from_slice(&packed);

        central.extend_from_slice(&0x0201_4b50u32.to_le_bytes());
        central.extend_from_slice(&20u16.to_le_bytes()); // version made by
        common(&mut central);
        central.extend_from_slice(&0u16.to_le_bytes()); // comment length
        central.extend_from_slice(&0u16.to_le_bytes()); // disk
        central.extend_from_slice(&0u16.to_le_bytes()); // internal attributes
        central.extend_from_slice(&0u32.to_le_bytes()); // external attributes
        central.extend_from_slice(&(offset as u32).to_le_bytes());
        central.extend_from_slice(name.as_bytes());
    }
    let central_offset = zip.len();
    zip.extend_from_slice(&central);
    zip.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
    zip.extend_from_slice(&0u16.to_le_bytes());
    zip.extend_from_slice(&0u16.to_le_bytes());
    zip.extend_from_slice(&(arrays.len() as u16).to_le_bytes());
    zip.extend_from_slice(&(arrays.len() as u16).to_le_bytes());
    zip.extend_from_slice(&(central.len() as u32).to_le_bytes());
    zip.extend_from_slice(&(central_offset as u32).to_le_bytes());
    zip.extend_from_slice(&0u16.to_le_bytes());

    let mut building = path.as_os_str().to_owned();
    building.push(".building");
    let building = std::path::PathBuf::from(building);
    std::fs::write(&building, &zip).with_context(|| format!("writing {}", building.display()))?;
    std::fs::rename(&building, path).with_context(|| format!("renaming to {}", path.display()))?;
    Ok(())
}
