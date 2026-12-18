//! Blender project (`.blend`) embedded thumbnail reader.
//!
//! Blender writes a `TEST` block near the start of each `.blend` file holding an uncompressed
//! RGBA8 viewport preview (`i32` width, `i32` height, followed by bottom-up OpenGL RGBA pixels).
//! Blender 3.0+ compresses `.blend` files with Zstandard by default (older versions used Gzip or
//! uncompressed streams), and Blender 5.0 introduced a 17-byte header (`BLENDER17-...`) with
//! 32-byte `BHead` records.

use std::io::Read;

use flate2::read::GzDecoder;
use ruzstd::decoding::StreamingDecoder;

/// Maximum decompressed bytes scanned from the head of a `.blend` stream before giving up.
const MAX_BLEND_SCAN: u64 = 16 * 1024 * 1024;
/// Maximum thumbnail dimension accepted from a `TEST` block (Blender writes 128×128 or 256×256).
const MAX_BLEND_DIM: u32 = 2048;
/// Maximum blocks scanned while looking for `TEST`.
const MAX_BLEND_BLOCKS: usize = 256;

/// Decoded top-down RGBA8 thumbnail from a `.blend` file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlendThumbnail {
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// Straight-alpha RGBA8 pixels, rows top to bottom.
    pub rgba: Vec<u8>,
}

/// Extracts the embedded `TEST` viewport thumbnail from a Blender `.blend` stream (raw, Gzip, or
/// Zstandard compressed; Blender 2.x–5.x headers). Returns `None` when none is present.
pub fn blend_thumbnail(mut r: impl Read) -> Option<BlendThumbnail> {
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic).ok()?;
    let chained = std::io::Cursor::new(magic).chain(r);
    match magic {
        // Zstandard frame magic (Blender 3.0+ default)
        [0x28, 0xB5, 0x2F, 0xFD] => {
            let dec = StreamingDecoder::new(chained).ok()?;
            parse_blend_stream(&mut dec.take(MAX_BLEND_SCAN))
        }
        // Gzip magic (legacy compressed .blend)
        [0x1F, 0x8B, _, _] => {
            let dec = GzDecoder::new(chained);
            parse_blend_stream(&mut dec.take(MAX_BLEND_SCAN))
        }
        // Uncompressed .blend starts with "BLENDER"
        [b'B', b'L', b'E', b'N'] => parse_blend_stream(&mut chained.take(MAX_BLEND_SCAN)),
        _ => None,
    }
}

#[derive(Clone, Copy)]
enum BHeadLayout {
    /// Classic 12-byte header: 4-byte code, 4-byte len, pointer (4 or 8), 4-byte SDNAnr, 4-byte nr.
    Classic { ptr_size: usize, big_endian: bool },
    /// Blender 5.0+ 17-byte header (`BLENDER17-...`): 32-byte `BHead` (`code[4]`, `sdna_nr[4]`,
    /// `old[8]`, `len[8]`, `nr[8]`).
    Large64 { big_endian: bool },
}

fn read_exact_arr<const N: usize>(r: &mut impl Read) -> Option<[u8; N]> {
    let mut out = [0u8; N];
    r.read_exact(&mut out).ok()?;
    Some(out)
}

fn read_u32_e(b: &[u8], be: bool) -> u32 {
    let arr = [b[0], b[1], b[2], b[3]];
    if be {
        u32::from_be_bytes(arr)
    } else {
        u32::from_le_bytes(arr)
    }
}

fn read_i32_e(b: &[u8], be: bool) -> i32 {
    let arr = [b[0], b[1], b[2], b[3]];
    if be {
        i32::from_be_bytes(arr)
    } else {
        i32::from_le_bytes(arr)
    }
}

fn read_u64_e(b: &[u8], be: bool) -> u64 {
    let arr = [b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]];
    if be {
        u64::from_be_bytes(arr)
    } else {
        u64::from_le_bytes(arr)
    }
}

fn parse_blend_stream(r: &mut impl Read) -> Option<BlendThumbnail> {
    let head12 = read_exact_arr::<12>(r)?;
    if &head12[..7] != b"BLENDER" {
        return None;
    }
    let layout = if matches!(head12[7], b'_' | b'-') && matches!(head12[8], b'v' | b'V') {
        BHeadLayout::Classic {
            ptr_size: if head12[7] == b'-' { 8 } else { 4 },
            big_endian: head12[8] == b'V',
        }
    } else if head12[7].is_ascii_digit() && head12[8].is_ascii_digit() {
        // Blender 5.0+ format: `BLENDER<2-digit header size>-<2-digit format ver><endian><4-digit ver>`
        let header_size = std::str::from_utf8(&head12[7..9])
            .ok()?
            .parse::<usize>()
            .ok()?;
        if !(12..=64).contains(&header_size) {
            return None;
        }
        let extra_len = header_size - 12;
        let mut extra = vec![0u8; extra_len];
        r.read_exact(&mut extra).ok()?;
        let big_endian = extra.first().copied() == Some(b'V') || head12[11] == b'V';
        BHeadLayout::Large64 { big_endian }
    } else {
        return None;
    };

    for _ in 0..MAX_BLEND_BLOCKS {
        let (code, payload_len, be) = match layout {
            BHeadLayout::Classic {
                ptr_size,
                big_endian,
            } => {
                let code = read_exact_arr::<4>(r)?;
                let len_bytes = read_exact_arr::<4>(r)?;
                let len = u64::from(read_u32_e(&len_bytes, big_endian));
                // Skip old pointer (4 or 8) + SDNAnr (4) + nr (4).
                let skip_hdr = ptr_size + 8;
                let mut tmp = [0u8; 16];
                r.read_exact(&mut tmp[..skip_hdr]).ok()?;
                (code, len, big_endian)
            }
            BHeadLayout::Large64 { big_endian } => {
                let bh = read_exact_arr::<32>(r)?;
                let code = [bh[0], bh[1], bh[2], bh[3]];
                let len = read_u64_e(&bh[16..24], big_endian);
                (code, len, big_endian)
            }
        };

        if &code == b"ENDB" {
            return None;
        }
        if &code == b"TEST" {
            let max_payload = u64::from(MAX_BLEND_DIM) * u64::from(MAX_BLEND_DIM) * 4 + 8;
            if payload_len < 12 || payload_len > max_payload {
                return None;
            }
            let dim_bytes = read_exact_arr::<8>(r)?;
            let w = u32::try_from(read_i32_e(&dim_bytes[..4], be)).ok()?;
            let h = u32::try_from(read_i32_e(&dim_bytes[4..8], be)).ok()?;
            if w == 0 || h == 0 || w > MAX_BLEND_DIM || h > MAX_BLEND_DIM {
                return None;
            }
            let pixel_bytes = (w as usize).checked_mul(h as usize)?.checked_mul(4)?;
            if u64::try_from(pixel_bytes).ok()?.checked_add(8)? > payload_len {
                return None;
            }
            let mut raw = vec![0u8; pixel_bytes];
            r.read_exact(&mut raw).ok()?;
            // Blender stores TEST pixels bottom-to-top (OpenGL origin); flip vertically to top-down.
            let row_len = (w as usize) * 4;
            let mut rgba = vec![0u8; pixel_bytes];
            for y in 0..(h as usize) {
                let src = ((h as usize) - 1 - y) * row_len;
                let dst = y * row_len;
                rgba[dst..dst + row_len].copy_from_slice(&raw[src..src + row_len]);
            }
            return Some(BlendThumbnail {
                width: w,
                height: h,
                rgba,
            });
        }
        // Skip non-TEST block payload safely.
        if payload_len > MAX_BLEND_SCAN {
            return None;
        }
        let copied = std::io::copy(&mut r.take(payload_len), &mut std::io::sink()).ok()?;
        if copied < payload_len {
            return None;
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::Compression;
    use flate2::write::GzEncoder;
    use std::io::Write as _;

    fn make_classic_blend() -> Vec<u8> {
        let mut out = b"BLENDER-v402".to_vec();
        // REND block (empty, skipped before TEST)
        out.extend_from_slice(b"REND");
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&[0u8; 16]);
        // TEST block: 2x2 RGBA (bottom row red, top row blue in OpenGL order -> flipped to blue top, red bottom)
        let mut payload = Vec::new();
        payload.extend_from_slice(&2i32.to_le_bytes());
        payload.extend_from_slice(&2i32.to_le_bytes());
        payload.extend_from_slice(&[
            255, 0, 0, 255, 255, 0, 0, 255, // bottom row (red)
            0, 0, 255, 255, 0, 0, 255, 255, // top row (blue)
        ]);
        out.extend_from_slice(b"TEST");
        out.extend_from_slice(&u32::try_from(payload.len()).unwrap().to_le_bytes());
        out.extend_from_slice(&[0u8; 16]);
        out.extend_from_slice(&payload);
        out
    }

    #[test]
    fn decodes_raw_and_gzip_classic_blend_with_vertical_flip() {
        let raw = make_classic_blend();
        let thumb = blend_thumbnail(std::io::Cursor::new(&raw)).unwrap();
        assert_eq!((thumb.width, thumb.height), (2, 2));
        // Top row should now be blue, bottom row red.
        assert_eq!(&thumb.rgba[..4], &[0, 0, 255, 255]);
        assert_eq!(&thumb.rgba[8..12], &[255, 0, 0, 255]);

        let mut gz = GzEncoder::new(Vec::new(), Compression::fast());
        gz.write_all(&raw).unwrap();
        let compressed = gz.finish().unwrap();
        let thumb2 = blend_thumbnail(std::io::Cursor::new(&compressed)).unwrap();
        assert_eq!(thumb2, thumb);
    }

    #[test]
    fn decodes_blender5_17byte_header() {
        let mut out = b"BLENDER17-01v0500".to_vec();
        assert_eq!(out.len(), 17);
        let mut payload = Vec::new();
        payload.extend_from_slice(&1i32.to_le_bytes());
        payload.extend_from_slice(&1i32.to_le_bytes());
        payload.extend_from_slice(&[10, 20, 30, 255]);
        // 32-byte Large64 BHead: code(4), sdna(4), old(8), len(8), nr(8)
        out.extend_from_slice(b"TEST");
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        out.extend_from_slice(&u64::try_from(payload.len()).unwrap().to_le_bytes());
        out.extend_from_slice(&1u64.to_le_bytes());
        out.extend_from_slice(&payload);

        let thumb = blend_thumbnail(std::io::Cursor::new(&out)).unwrap();
        assert_eq!((thumb.width, thumb.height), (1, 1));
        assert_eq!(thumb.rgba, vec![10, 20, 30, 255]);
    }
}
