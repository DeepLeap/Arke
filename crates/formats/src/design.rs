//! The pictures design files carry of themselves, for thumbnails (#365). Nothing is rendered: a
//! file without a picture of its own has none, and gets its usual icon.
//!
//! - Photoshop (PSD, and PSB for large documents): the JPEG thumbnail in image resource 1036, or
//!   1033 in files from Photoshop 4 (red and blue swapped). The resources sit after a short header,
//!   so a file of any size costs a few small reads.
//! - Illustrator (AI): the JPEG thumbnail in the file's XMP metadata (`xmpGImg:image`, base64),
//!   which Illustrator writes near the start of the file.
//!
//! Every length read from the file is checked against what is left and against a cap before
//! anything is allocated, so a damaged or hostile file can't make these read far or panic.

use std::io::{Read, Seek, SeekFrom};

/// Largest image resource section read through ([`psd_thumbnail`]). Photoshop's is tens of
/// kilobytes to a few megabytes (ICC profiles, XMP, paths); past this it isn't one.
pub const MAX_RESOURCES: u64 = 64 * 1024 * 1024;
/// Largest thumbnail resource read. Photoshop's is at most 160 px, a few kilobytes.
const MAX_THUMBNAIL: u32 = 8 * 1024 * 1024;
/// Largest base64 thumbnail taken from XMP. Illustrator's is at most 256 px.
const MAX_XMP_THUMBNAIL: usize = 8 * 1024 * 1024;
/// Most image resources walked before giving up (a real file has a few dozen).
const MAX_RESOURCE_COUNT: usize = 4096;

/// Image resource id of Photoshop's thumbnail (Photoshop 5 and later).
const THUMBNAIL: u16 = 1036;
/// Image resource id of Photoshop 4's thumbnail: the same, but in BGR order.
const THUMBNAIL_PS4: u16 = 1033;
/// A thumbnail resource's header: format, width, height, row bytes, total size, compressed size,
/// bits per pixel, planes.
const THUMBNAIL_HEADER: usize = 28;
/// The thumbnail resource's format for JPEG data (`kJpegRGB`); the other, raw RGB, isn't used.
const JPEG_RGB: u32 = 1;

/// A picture embedded in a design file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Embedded {
    /// The picture, a JPEG file.
    pub jpeg: Vec<u8>,
    /// Red and blue are swapped (Photoshop 4's thumbnail resource).
    pub bgr: bool,
}

/// Decoded RGBA image from a design document's composited image section (e.g. PSD/PSB).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PsdComposite {
    /// Output preview width in pixels (downscaled to fit `max_side`).
    pub width: u32,
    /// Output preview height in pixels (downscaled to fit `max_side`).
    pub height: u32,
    /// Original Photoshop document width in pixels.
    pub doc_width: u32,
    /// Original Photoshop document height in pixels.
    pub doc_height: u32,
    /// Straight-alpha RGBA8 pixels, rows top to bottom.
    pub rgba: Vec<u8>,
}

/// Maximum scan range at the start of a `.c4d` file when falling back past the standard offset.
const MAX_C4D_SCAN: usize = 256 * 1024;
/// Maximum width or height accepted when decoding a PSD/PSB composited preview.
const MAX_PSD_DIM: u32 = 65_536;
/// Above this pixel count, sample one row per output row instead of averaging every source row so
/// huge gigabyte PSB files still preview in milliseconds.
const PSD_SAMPLE_THRESHOLD: u64 = 25_000_000;
/// Maximum byte-count table entries allocated when decoding a PackBits RLE PSD/PSB.
const MAX_PSD_RLE_ROWS: usize = 4 * 65_536;

/// Reads `len` bytes, or `None` if the stream ends first.
fn read_vec(r: &mut impl Read, len: usize) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    r.take(len as u64).read_to_end(&mut out).ok()?;
    (out.len() == len).then_some(out)
}

fn read_array<const N: usize>(r: &mut impl Read) -> Option<[u8; N]> {
    let mut out = [0u8; N];
    r.read_exact(&mut out).ok()?;
    Some(out)
}

fn read_u16(r: &mut impl Read) -> Option<u16> {
    read_array::<2>(r).map(u16::from_be_bytes)
}

fn read_u32(r: &mut impl Read) -> Option<u32> {
    read_array::<4>(r).map(u32::from_be_bytes)
}

/// Moves `by` bytes forward.
fn skip(r: &mut impl Seek, by: u64) -> Option<()> {
    let by = i64::try_from(by).ok()?;
    r.seek(SeekFrom::Current(by)).ok().map(|_| ())
}

/// The thumbnail a Photoshop document (PSD or PSB) holds, from its image resources; `None` when
/// it is not one, or has none. Reads the header and walks the resources only.
pub fn psd_thumbnail(r: &mut (impl Read + Seek)) -> Option<Embedded> {
    // Signature, version (1 PSD, 2 PSB), 6 reserved bytes, channels, height, width, depth, mode.
    let header = read_array::<26>(r)?;
    if &header[..4] != b"8BPS" || !matches!(u16::from_be_bytes([header[4], header[5]]), 1 | 2) {
        return None;
    }
    // Color mode data (a palette, duotone settings): skipped. Its length is 4 bytes in both.
    let color_mode = read_u32(r)?;
    skip(r, u64::from(color_mode))?;
    let section = u64::from(read_u32(r)?);
    if section > MAX_RESOURCES {
        return None;
    }
    let mut left = section;
    let mut older = None;
    for _ in 0..MAX_RESOURCE_COUNT {
        // Signature (4), id (2), the shortest name (2: empty, padded) and the size (4).
        if left < 12 {
            break;
        }
        let signature = read_array::<4>(r)?;
        if !matches!(&signature, b"8BIM" | b"MeSa" | b"PHUT" | b"AgHg" | b"DCSR") {
            break;
        }
        let id = read_u16(r)?;
        // A Pascal string padded to an even length, its length byte included.
        let name_len = u64::from(read_array::<1>(r)?[0]);
        let name_padded = (name_len + 1).next_multiple_of(2);
        skip(r, name_padded - 1)?;
        let size = read_u32(r)?;
        let used = 4 + 2 + name_padded + 4;
        let data_padded = u64::from(size).next_multiple_of(2);
        let Some(rest) = left.checked_sub(used + data_padded) else {
            break;
        };
        left = rest;
        if matches!(id, THUMBNAIL | THUMBNAIL_PS4) && size <= MAX_THUMBNAIL {
            let data = read_vec(r, size as usize)?;
            skip(r, data_padded - u64::from(size))?;
            let jpeg = thumbnail_jpeg(&data);
            if id == THUMBNAIL {
                if let Some(jpeg) = jpeg {
                    return Some(Embedded { jpeg, bgr: false });
                }
            } else if older.is_none() {
                older = jpeg;
            }
        } else {
            skip(r, data_padded)?;
        }
    }
    older.map(|jpeg| Embedded { jpeg, bgr: true })
}

/// The JPEG in a thumbnail resource, when it holds one.
fn thumbnail_jpeg(data: &[u8]) -> Option<Vec<u8>> {
    let header = data.get(..THUMBNAIL_HEADER)?;
    let format = u32::from_be_bytes([header[0], header[1], header[2], header[3]]);
    let jpeg = data.get(THUMBNAIL_HEADER..)?;
    (format == JPEG_RGB && jpeg.starts_with(&[0xFF, 0xD8])).then(|| jpeg.to_vec())
}

/// The preview JPEG a Cinema 4D project (`.c4d`) carries near its header; `None` when the file is
/// not a Cinema 4D scene or contains no recognizable JPEG preview.
pub fn c4d_thumbnail(r: &mut (impl Read + Seek)) -> Option<Embedded> {
    let head = read_array::<45>(r)?;
    // Modern Cinema 4D files (`QC4DC4D6` etc.) store the preview JPEG length as a big-endian u32
    // at bytes 41..45, immediately followed by the JPEG bytes at offset 45.
    if &head[..4] == b"QC4D" {
        let len = u32::from_be_bytes([head[41], head[42], head[43], head[44]]);
        if (16..=MAX_THUMBNAIL).contains(&len)
            && let Some(jpeg) = read_vec(r, len as usize)
            && jpeg.starts_with(&[0xFF, 0xD8, 0xFF])
        {
            return Some(Embedded { jpeg, bgr: false });
        }
    }
    // Fallback for older Cinema 4D revisions: verify a C4D signature in the first 16 bytes, then
    // locate the embedded JPEG preview within the initial header region.
    find(&head[..16], b"C4D")?;
    r.seek(SeekFrom::Start(0)).ok()?;
    let mut scan = Vec::new();
    r.take(MAX_C4D_SCAN as u64).read_to_end(&mut scan).ok()?;
    let start = find(&scan, &[0xFF, 0xD8, 0xFF])?;
    if start >= 4 {
        let len = u32::from_be_bytes([
            scan[start - 4],
            scan[start - 3],
            scan[start - 2],
            scan[start - 1],
        ]);
        if (16..=MAX_THUMBNAIL).contains(&len) {
            let end = start.checked_add(len as usize)?;
            if let Some(slice) = scan.get(start..end) {
                return Some(Embedded {
                    jpeg: slice.to_vec(),
                    bgr: false,
                });
            }
            // The length extends past MAX_C4D_SCAN: read the full JPEG directly from the stream.
            r.seek(SeekFrom::Start(start as u64)).ok()?;
            let jpeg = read_vec(r, len as usize)?;
            return Some(Embedded { jpeg, bgr: false });
        }
    }
    let tail = scan.get(start + 3..)?;
    let eoi = find(tail, &[0xFF, 0xD9])?;
    let jpeg = scan.get(start..start + 3 + eoi + 2)?.to_vec();
    Some(Embedded { jpeg, bgr: false })
}

fn read_u64(r: &mut impl Read) -> Option<u64> {
    read_array::<8>(r).map(u64::from_be_bytes)
}

/// Decodes the flattened composited image at the end of a Photoshop (`.psd` / `.psb`) document,
/// streaming planar channels directly into an RGBA buffer fitted within `max_side`.
///
/// Supports PSD (v1) and PSB (v2), 8-bit and 16-bit depth, Grayscale / RGB / CMYK color modes,
/// and Raw (0) or PackBits RLE (1) compression. Returns `None` for unsupported modes, 32-bit HDR,
/// ZIP compression, or files saved without Maximize Compatibility.
#[expect(clippy::too_many_lines, reason = "planar PSD/PSB decoder handles raw and RLE streaming in one pass")]
pub fn psd_composite_preview(
    r: &mut (impl Read + Seek),
    max_side: u32,
) -> Option<PsdComposite> {
    let header = read_array::<26>(r)?;
    if &header[..4] != b"8BPS" {
        return None;
    }
    let version = u16::from_be_bytes([header[4], header[5]]);
    if !matches!(version, 1 | 2) {
        return None;
    }
    let channels = usize::from(u16::from_be_bytes([header[12], header[13]]));
    let doc_height = u32::from_be_bytes([header[14], header[15], header[16], header[17]]);
    let doc_width = u32::from_be_bytes([header[18], header[19], header[20], header[21]]);
    let depth = u16::from_be_bytes([header[22], header[23]]);
    let color_mode = u16::from_be_bytes([header[24], header[25]]);

    if doc_width == 0
        || doc_height == 0
        || doc_width > MAX_PSD_DIM
        || doc_height > MAX_PSD_DIM
        || !matches!(depth, 8 | 16)
    {
        return None;
    }
    let needed_channels = match color_mode {
        // Grayscale
        1 => 1usize,
        // RGB
        3 => 3usize,
        // CMYK
        4 => 4usize,
        _ => return None,
    };
    if channels < needed_channels {
        return None;
    }

    // Skip Color Mode Data, Image Resources, and Layer & Mask Information sections.
    let color_mode_len = u64::from(read_u32(r)?);
    skip(r, color_mode_len)?;
    let resources_len = u64::from(read_u32(r)?);
    skip(r, resources_len)?;
    let layer_mask_len = if version == 2 {
        read_u64(r)?
    } else {
        u64::from(read_u32(r)?)
    };
    skip(r, layer_mask_len)?;

    let compression = read_u16(r)?;
    if !matches!(compression, 0 | 1) {
        return None;
    }

    let max_side = max_side.max(1);
    let (out_w, out_h) = fit_dimensions(doc_width, doc_height, max_side);
    let bytes_per_sample = usize::from(depth / 8);
    let row_bytes = (doc_width as usize).checked_mul(bytes_per_sample)?;
    let height_usize = doc_height as usize;
    let dst_w = out_w as usize;
    let dst_h = out_h as usize;

    let mut rgba = vec![255u8; dst_w.checked_mul(dst_h)?.checked_mul(4)?];
    let sample_only = u64::from(doc_width) * u64::from(doc_height) > PSD_SAMPLE_THRESHOLD;

    if compression == 0 {
        let data_start = r.stream_position().ok()?;
        let channel_bytes = (row_bytes as u64).checked_mul(u64::from(doc_height))?;
        let mut row_buf = vec![0u8; row_bytes];
        let mut acc = vec![0u64; dst_w];
        for ch in 0..needed_channels {
            let ch_offset = data_start.checked_add(channel_bytes.checked_mul(ch as u64)?)?;
            if sample_only {
                for oy in 0..dst_h {
                    let sy = ((oy as u64) * u64::from(doc_height) + u64::from(out_h) / 2)
                        / u64::from(out_h);
                    let sy = sy.min(u64::from(doc_height - 1));
                    let row_off = ch_offset.checked_add(sy.checked_mul(row_bytes as u64)?)?;
                    r.seek(SeekFrom::Start(row_off)).ok()?;
                    r.read_exact(&mut row_buf).ok()?;
                    write_sampled_row(&row_buf, doc_width as usize, bytes_per_sample, dst_w, oy, ch, &mut rgba);
                }
            } else {
                r.seek(SeekFrom::Start(ch_offset)).ok()?;
                for oy in 0..dst_h {
                    let (y0, y1) = row_span(oy, dst_h, height_usize);
                    acc.fill(0);
                    let rows_in_band = (y1 - y0) as u64;
                    for _ in y0..y1 {
                        r.read_exact(&mut row_buf).ok()?;
                        accumulate_row(&row_buf, doc_width as usize, bytes_per_sample, dst_w, &mut acc);
                    }
                    store_accumulated_row(&acc, rows_in_band, doc_width as usize, dst_w, oy, ch, &mut rgba);
                }
            }
        }
    } else {
        // PackBits RLE: row byte counts for all channels come first, then channel payloads.
        let total_rows = channels.checked_mul(height_usize)?;
        let needed_rows = needed_channels.checked_mul(height_usize)?;
        if needed_rows > MAX_PSD_RLE_ROWS {
            return None;
        }
        let count_size: u64 = if version == 2 { 4 } else { 2 };
        let mut counts = Vec::with_capacity(needed_rows);
        for _ in 0..needed_rows {
            let c = if version == 2 {
                read_u32(r)? as usize
            } else {
                usize::from(read_u16(r)?)
            };
            // Each RLE scanline expands to at most row_bytes; guard against corrupt headers.
            if c > row_bytes.saturating_mul(2).saturating_add(64) {
                return None;
            }
            counts.push(c);
        }
        let skipped_counts = (total_rows - needed_rows) as u64;
        skip(r, skipped_counts.checked_mul(count_size)?)?;

        let payload_start = r.stream_position().ok()?;
        let mut row_offsets = Vec::new();
        if sample_only {
            row_offsets.reserve(needed_rows);
            let mut off = payload_start;
            for &c in &counts {
                row_offsets.push(off);
                off = off.checked_add(c as u64)?;
            }
        }

        let mut comp_buf = Vec::new();
        let mut row_buf = vec![0u8; row_bytes];
        let mut acc = vec![0u64; dst_w];
        for ch in 0..needed_channels {
            let base_idx = ch * height_usize;
            if sample_only {
                for oy in 0..dst_h {
                    let sy = (((oy as u64) * u64::from(doc_height) + u64::from(out_h) / 2)
                        / u64::from(out_h))
                    .min(u64::from(doc_height - 1)) as usize;
                    let idx = base_idx + sy;
                    let c = counts[idx];
                    r.seek(SeekFrom::Start(row_offsets[idx])).ok()?;
                    comp_buf.resize(c, 0);
                    r.read_exact(&mut comp_buf).ok()?;
                    decode_packbits(&comp_buf, &mut row_buf)?;
                    write_sampled_row(&row_buf, doc_width as usize, bytes_per_sample, dst_w, oy, ch, &mut rgba);
                }
            } else {
                for oy in 0..dst_h {
                    let (y0, y1) = row_span(oy, dst_h, height_usize);
                    acc.fill(0);
                    let rows_in_band = (y1 - y0) as u64;
                    for y in y0..y1 {
                        let c = counts[base_idx + y];
                        comp_buf.resize(c, 0);
                        r.read_exact(&mut comp_buf).ok()?;
                        decode_packbits(&comp_buf, &mut row_buf)?;
                        accumulate_row(&row_buf, doc_width as usize, bytes_per_sample, dst_w, &mut acc);
                    }
                    store_accumulated_row(&acc, rows_in_band, doc_width as usize, dst_w, oy, ch, &mut rgba);
                }
            }
        }
    }

    match color_mode {
        1 => {
            for p in rgba.as_chunks_mut::<4>().0 {
                p[1] = p[0];
                p[2] = p[0];
                p[3] = 255;
            }
        }
        4 => {
            // Photoshop stores CMYK channels inverted (0 = full ink, 255 = no ink).
            for p in rgba.as_chunks_mut::<4>().0 {
                let (c, m, y, k) = (u16::from(p[0]), u16::from(p[1]), u16::from(p[2]), u16::from(p[3]));
                p[0] = ((c * k) / 255) as u8;
                p[1] = ((m * k) / 255) as u8;
                p[2] = ((y * k) / 255) as u8;
                p[3] = 255;
            }
        }
        _ => {}
    }

    Some(PsdComposite {
        width: out_w,
        height: out_h,
        doc_width,
        doc_height,
        rgba,
    })
}

fn fit_dimensions(w: u32, h: u32, max_side: u32) -> (u32, u32) {
    let long = w.max(h);
    if long <= max_side {
        return (w, h);
    }
    let out_w = ((u64::from(w) * u64::from(max_side) + u64::from(long) / 2) / u64::from(long))
        .max(1) as u32;
    let out_h = ((u64::from(h) * u64::from(max_side) + u64::from(long) / 2) / u64::from(long))
        .max(1) as u32;
    (out_w, out_h)
}

fn row_span(oy: usize, out_h: usize, src_h: usize) -> (usize, usize) {
    let y0 = oy * src_h / out_h;
    let y1 = ((oy + 1) * src_h / out_h).max(y0 + 1).min(src_h);
    (y0, y1)
}

fn accumulate_row(
    row: &[u8],
    src_w: usize,
    bytes_per_sample: usize,
    out_w: usize,
    acc: &mut [u64],
) {
    for (ox, slot) in acc.iter_mut().enumerate() {
        let x0 = ox * src_w / out_w;
        let x1 = ((ox + 1) * src_w / out_w).max(x0 + 1).min(src_w);
        let mut sum = 0u64;
        for x in x0..x1 {
            // For 16-bit big-endian samples, the high byte at x * 2 is the 8-bit value.
            sum += u64::from(row[x * bytes_per_sample]);
        }
        *slot += sum;
    }
}

fn store_accumulated_row(
    acc: &[u64],
    rows_in_band: u64,
    src_w: usize,
    out_w: usize,
    oy: usize,
    ch: usize,
    rgba: &mut [u8],
) {
    let base = oy * out_w * 4 + ch;
    for (ox, &sum) in acc.iter().enumerate() {
        let x0 = ox * src_w / out_w;
        let x1 = ((ox + 1) * src_w / out_w).max(x0 + 1).min(src_w);
        let denom = rows_in_band * ((x1 - x0) as u64);
        rgba[base + ox * 4] = ((sum + denom / 2) / denom).min(255) as u8;
    }
}

fn write_sampled_row(
    row: &[u8],
    src_w: usize,
    bytes_per_sample: usize,
    out_w: usize,
    oy: usize,
    ch: usize,
    rgba: &mut [u8],
) {
    let base = oy * out_w * 4 + ch;
    for ox in 0..out_w {
        let x0 = ox * src_w / out_w;
        let x1 = ((ox + 1) * src_w / out_w).max(x0 + 1).min(src_w);
        let mut sum = 0u64;
        for x in x0..x1 {
            sum += u64::from(row[x * bytes_per_sample]);
        }
        let count = (x1 - x0) as u64;
        rgba[base + ox * 4] = ((sum + count / 2) / count).min(255) as u8;
    }
}

fn decode_packbits(src: &[u8], dst: &mut [u8]) -> Option<()> {
    let mut si = 0usize;
    let mut di = 0usize;
    while di < dst.len() {
        let n = (*src.get(si)?).cast_signed();
        si += 1;
        if n >= 0 {
            let count = (n as usize) + 1;
            let chunk = src.get(si..si + count)?;
            let out = dst.get_mut(di..di + count)?;
            out.copy_from_slice(chunk);
            si += count;
            di += count;
        } else if n != -128 {
            let count = (1 - i32::from(n)) as usize;
            let val = *src.get(si)?;
            si += 1;
            let out = dst.get_mut(di..di + count)?;
            out.fill(val);
            di += count;
        }
    }
    Some(())
}

/// The XMP name of a thumbnail's picture (`xmpGImg:image`, the base64 of a JPEG).
const XMP_IMAGE: &[u8] = b"xmpGImg:image";

/// The thumbnail in the XMP metadata among `bytes` (Illustrator's, in the head of an `.ai` file),
/// written as an element or an attribute; `None` when there is none or it is not a JPEG.
pub fn xmp_thumbnail(bytes: &[u8]) -> Option<Embedded> {
    let mut from = 0;
    while let Some(at) = find(bytes.get(from..)?, XMP_IMAGE) {
        let after = from + at + XMP_IMAGE.len();
        from = after;
        let Some((start, end)) = xmp_value(bytes, after) else {
            continue;
        };
        let Some(text) = bytes.get(start..end) else {
            continue;
        };
        if let Some(jpeg) = base64(text).filter(|j| j.starts_with(&[0xFF, 0xD8])) {
            return Some(Embedded { jpeg, bgr: false });
        }
    }
    None
}

/// Where the value of the element or attribute whose name ends at `at` starts and ends: the text
/// up to the closing tag of `<xmpGImg:image>…`, or inside the quotes of `xmpGImg:image="…"`.
fn xmp_value(bytes: &[u8], at: usize) -> Option<(usize, usize)> {
    let rest = bytes.get(at..)?;
    let lead = rest.iter().take_while(|b| b.is_ascii_whitespace()).count();
    let (start, end_byte) = match *rest.get(lead)? {
        b'>' => (at + lead + 1, b'<'),
        b'=' => {
            let after_eq = rest.get(lead + 1..)?;
            let gap = after_eq
                .iter()
                .take_while(|b| b.is_ascii_whitespace())
                .count();
            let quote = *after_eq.get(gap).filter(|q| matches!(**q, b'"' | b'\''))?;
            (at + lead + 1 + gap + 1, quote)
        }
        _ => return None,
    };
    let len = bytes
        .get(start..)?
        .iter()
        .take(MAX_XMP_THUMBNAIL + 1)
        .position(|&b| b == end_byte)?;
    Some((start, start + len))
}

/// Where `needle` first appears in `haystack`.
fn find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

/// Base64 (standard alphabet) as XMP writes it: whitespace and XML character references such as
/// `&#xA;` between the characters are skipped. `None` for anything else that isn't base64.
fn base64(text: &[u8]) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(text.len() / 4 * 3);
    let mut acc = 0u32;
    let mut bits = 0u32;
    let mut i = 0;
    while let Some(&c) = text.get(i) {
        i += 1;
        let value = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            b'=' => break,
            b'&' => {
                // A character reference (a line break), up to its `;`.
                let end = text.get(i..)?.iter().take(10).position(|&b| b == b';')?;
                i += end + 1;
                continue;
            }
            c if c.is_ascii_whitespace() => continue,
            _ => return None,
        };
        acc = (acc << 6) | u32::from(value);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
            acc &= (1 << bits) - 1;
        }
    }
    (!out.is_empty()).then_some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    /// A tiny stand-in for a JPEG: what these readers check is the start.
    const JPEG: &[u8] = &[0xFF, 0xD8, 0xFF, 0xE0, 1, 2, 3, 0xFF, 0xD9];

    fn resource(id: u16, name: &[u8], data: &[u8]) -> Vec<u8> {
        let mut out = b"8BIM".to_vec();
        out.extend_from_slice(&id.to_be_bytes());
        out.push(u8::try_from(name.len()).unwrap());
        out.extend_from_slice(name);
        if (name.len() + 1) % 2 == 1 {
            out.push(0);
        }
        out.extend_from_slice(&u32::try_from(data.len()).unwrap().to_be_bytes());
        out.extend_from_slice(data);
        if data.len() % 2 == 1 {
            out.push(0);
        }
        out
    }

    fn thumbnail_resource(jpeg: &[u8]) -> Vec<u8> {
        let mut data = Vec::new();
        for v in [
            JPEG_RGB,
            160,
            90,
            480,
            43200,
            u32::try_from(jpeg.len()).unwrap(),
        ] {
            data.extend_from_slice(&v.to_be_bytes());
        }
        data.extend_from_slice(&24u16.to_be_bytes());
        data.extend_from_slice(&1u16.to_be_bytes());
        data.extend_from_slice(jpeg);
        data
    }

    /// A Photoshop file of `version` with these image resources and some image data after them.
    fn psd(version: u16, color_mode: &[u8], resources: &[Vec<u8>]) -> Vec<u8> {
        let mut out = b"8BPS".to_vec();
        out.extend_from_slice(&version.to_be_bytes());
        out.extend_from_slice(&[0; 6]);
        out.extend_from_slice(&3u16.to_be_bytes());
        out.extend_from_slice(&1000u32.to_be_bytes());
        out.extend_from_slice(&2000u32.to_be_bytes());
        out.extend_from_slice(&8u16.to_be_bytes());
        out.extend_from_slice(&3u16.to_be_bytes());
        out.extend_from_slice(&u32::try_from(color_mode.len()).unwrap().to_be_bytes());
        out.extend_from_slice(color_mode);
        let all: Vec<u8> = resources.concat();
        out.extend_from_slice(&u32::try_from(all.len()).unwrap().to_be_bytes());
        out.extend(all);
        out.extend_from_slice(&[0xAB; 64]);
        out
    }

    fn read(bytes: &[u8]) -> Option<Embedded> {
        psd_thumbnail(&mut Cursor::new(bytes))
    }

    #[test]
    fn the_thumbnail_resource_is_found_among_others() {
        let file = psd(
            1,
            &[7; 768],
            &[
                resource(1005, b"", &[1; 16]),
                resource(1039, b"ICC", &[2; 301]),
                resource(THUMBNAIL, b"", &thumbnail_resource(JPEG)),
                resource(1060, b"", b"<x:xmpmeta/>"),
            ],
        );
        assert_eq!(
            read(&file),
            Some(Embedded {
                jpeg: JPEG.to_vec(),
                bgr: false
            })
        );
        // A large document (PSB) lays its resources out the same way.
        let big = psd(
            2,
            &[],
            &[resource(THUMBNAIL, b"x", &thumbnail_resource(JPEG))],
        );
        assert_eq!(read(&big).map(|e| e.jpeg), Some(JPEG.to_vec()));
    }

    #[test]
    fn photoshop_4_thumbnails_are_bgr_and_lose_to_the_newer_one() {
        let old = psd(
            1,
            &[],
            &[resource(THUMBNAIL_PS4, b"", &thumbnail_resource(JPEG))],
        );
        assert_eq!(read(&old).map(|e| e.bgr), Some(true));
        let both = psd(
            1,
            &[],
            &[
                resource(THUMBNAIL_PS4, b"", &thumbnail_resource(&[0xFF, 0xD8, 9])),
                resource(THUMBNAIL, b"", &thumbnail_resource(JPEG)),
            ],
        );
        assert_eq!(
            read(&both),
            Some(Embedded {
                jpeg: JPEG.to_vec(),
                bgr: false
            })
        );
    }

    #[test]
    fn files_without_a_thumbnail_have_none() {
        assert_eq!(read(&psd(1, &[], &[resource(1005, b"", &[1; 16])])), None);
        assert_eq!(read(&psd(1, &[], &[])), None);
        // Raw RGB thumbnails (format 0) aren't decoded.
        let mut raw = thumbnail_resource(JPEG);
        raw[..4].copy_from_slice(&0u32.to_be_bytes());
        assert_eq!(read(&psd(1, &[], &[resource(THUMBNAIL, b"", &raw)])), None);
        // Not a Photoshop file, or a version that doesn't exist.
        assert_eq!(read(b"GIF89a"), None);
        let mut v3 = psd(
            1,
            &[],
            &[resource(THUMBNAIL, b"", &thumbnail_resource(JPEG))],
        );
        v3[5] = 3;
        assert_eq!(read(&v3), None);
    }

    /// Cut anywhere, or with lengths that point past the end or overflow, a file reads as having
    /// no thumbnail; nothing panics and nothing huge is allocated.
    #[test]
    fn damaged_files_never_panic() {
        let file = psd(
            1,
            &[7; 10],
            &[
                resource(1005, b"abc", &[1; 17]),
                resource(THUMBNAIL, b"", &thumbnail_resource(JPEG)),
            ],
        );
        for cut in 0..file.len() {
            let _ = read(&file[..cut]);
        }
        for at in 26..file.len().min(120) {
            for byte in [0x00, 0x7F, 0xFF] {
                let mut bad = file.clone();
                bad[at] = byte;
                let _ = read(&bad);
            }
        }
        // A resource section claiming 4 GB, and a thumbnail resource claiming 4 GB.
        let mut huge = psd(
            1,
            &[],
            &[resource(THUMBNAIL, b"", &thumbnail_resource(JPEG))],
        );
        huge[30..34].copy_from_slice(&u32::MAX.to_be_bytes());
        assert_eq!(read(&huge), None);
        let mut claim = psd(
            1,
            &[],
            &[resource(THUMBNAIL, b"", &thumbnail_resource(JPEG))],
        );
        let size_at = 34 + 4 + 2 + 2;
        claim[size_at..size_at + 4].copy_from_slice(&u32::MAX.to_be_bytes());
        assert_eq!(read(&claim), None);
        // A color mode section claiming more than the file has.
        let mut color = file;
        color[26..30].copy_from_slice(&u32::MAX.to_be_bytes());
        assert_eq!(read(&color), None);
    }

    fn b64(bytes: &[u8]) -> String {
        const ABC: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::new();
        for chunk in bytes.chunks(3) {
            let n = chunk
                .iter()
                .enumerate()
                .fold(0u32, |n, (i, &b)| n | (u32::from(b) << (16 - 8 * i)));
            for i in 0..4 {
                if i <= chunk.len() {
                    out.push(char::from(ABC[(n >> (18 - 6 * i)) as usize & 63]));
                } else {
                    out.push('=');
                }
            }
        }
        out
    }

    /// Illustrator's XMP: the picture as an element, its base64 broken into lines by character
    /// references; other packets write it as an attribute.
    #[test]
    fn the_xmp_thumbnail_is_read_from_an_element_or_an_attribute() {
        let encoded = b64(JPEG);
        let (head, tail) = encoded.split_at(5);
        let element = format!(
            "%PDF-1.6\n%\u{e2}\u{e3}\n1 0 obj<</Type/Metadata>>stream\n<x:xmpmeta xmlns:xmpGImg=\"http://ns.adobe.com/xap/1.0/g/img/\">\
             <xmp:Thumbnails><rdf:Alt><rdf:li rdf:parseType=\"Resource\">\
             <xmpGImg:width>256</xmpGImg:width><xmpGImg:format>JPEG</xmpGImg:format>\
             <xmpGImg:image>{head}&#xA;{tail}</xmpGImg:image></rdf:li></rdf:Alt></xmp:Thumbnails>"
        );
        assert_eq!(
            xmp_thumbnail(element.as_bytes()).map(|e| e.jpeg),
            Some(JPEG.to_vec())
        );
        let attribute = format!("<rdf:li xmpGImg:width='256' xmpGImg:image = '{encoded}'/>");
        assert_eq!(
            xmp_thumbnail(attribute.as_bytes()).map(|e| e.jpeg),
            Some(JPEG.to_vec())
        );
    }

    #[test]
    fn xmp_without_a_usable_thumbnail_has_none() {
        assert_eq!(xmp_thumbnail(b"%PDF-1.4 no metadata here"), None);
        assert_eq!(
            xmp_thumbnail(b"<xmpGImg:image>not base64!</xmpGImg:image>"),
            None
        );
        // Base64 of something that isn't a JPEG.
        let png = format!("<xmpGImg:image>{}</xmpGImg:image>", b64(b"\x89PNG\r\n"));
        assert_eq!(xmp_thumbnail(png.as_bytes()), None);
        // Cut before the value ends, or the name with nothing after it.
        let cut = format!("<xmpGImg:image>{}", b64(JPEG));
        assert_eq!(xmp_thumbnail(cut.as_bytes()), None);
        assert_eq!(xmp_thumbnail(b"xmpGImg:image"), None);
        assert_eq!(xmp_thumbnail(b"xmpGImg:image="), None);
        assert_eq!(xmp_thumbnail(b"<xmpGImg:image>&#xA"), None);
        // A name that only starts the same is passed over for the real one after it.
        let later = format!(
            "xmpGImg:imagery <xmpGImg:image>{}</xmpGImg:image>",
            b64(JPEG)
        );
        assert_eq!(
            xmp_thumbnail(later.as_bytes()).map(|e| e.jpeg),
            Some(JPEG.to_vec())
        );
    }

    #[test]
    fn base64_decodes_with_and_without_padding() {
        assert_eq!(base64(b"TWFu").as_deref(), Some(&b"Man"[..]));
        assert_eq!(base64(b"TWE=").as_deref(), Some(&b"Ma"[..]));
        assert_eq!(base64(b"TQ==").as_deref(), Some(&b"M"[..]));
        assert_eq!(base64(b"TW\r\n Fu").as_deref(), Some(&b"Man"[..]));
        assert_eq!(base64(b"TW&#10;Fu").as_deref(), Some(&b"Man"[..]));
        assert_eq!(base64(b""), None);
        assert_eq!(base64(b"TW*u"), None);
    }

    #[test]
    fn c4d_header_jpeg_is_extracted_at_standard_offset() {
        let mut bytes = vec![0u8; 45];
        bytes[..8].copy_from_slice(b"QC4DC4D6");
        let jpeg = [0xFFu8, 0xD8, 0xFF, 0xE0, 0x00, 0x10, 0x4A, 0x46, 0x49, 0x46, 0, 1, 2, 3, 0xFF, 0xD9];
        bytes[41..45].copy_from_slice(&u32::try_from(jpeg.len()).unwrap().to_be_bytes());
        bytes.extend_from_slice(&jpeg);
        bytes.extend_from_slice(&[0xAB; 32]);
        let found = c4d_thumbnail(&mut Cursor::new(&bytes)).unwrap();
        assert_eq!(found.jpeg, jpeg);
        assert!(!found.bgr);
    }

    #[test]
    fn psd_composite_decodes_16bit_raw_and_8bit_rle_rgb() {
        // 2x2 16-bit raw RGB PSD (red pixel, green pixel, blue pixel, white pixel)
        let mut raw = b"8BPS".to_vec();
        raw.extend_from_slice(&1u16.to_be_bytes()); // v1
        raw.extend_from_slice(&[0; 6]);
        raw.extend_from_slice(&3u16.to_be_bytes()); // 3 channels
        raw.extend_from_slice(&2u32.to_be_bytes()); // height
        raw.extend_from_slice(&2u32.to_be_bytes()); // width
        raw.extend_from_slice(&16u16.to_be_bytes()); // 16-bit
        raw.extend_from_slice(&3u16.to_be_bytes()); // RGB
        raw.extend_from_slice(&0u32.to_be_bytes()); // color mode len
        raw.extend_from_slice(&0u32.to_be_bytes()); // resources len
        raw.extend_from_slice(&0u32.to_be_bytes()); // layer/mask len
        raw.extend_from_slice(&0u16.to_be_bytes()); // compression = raw
        // Channel R: [255, 0, 0, 255], G: [0, 255, 0, 255], B: [0, 0, 255, 255]
        for ch in [[255u8, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255]] {
            for v in ch {
                raw.extend_from_slice(&[v, 0x7F]);
            }
        }
        let img = psd_composite_preview(&mut Cursor::new(&raw), 1600).unwrap();
        assert_eq!((img.width, img.height), (2, 2));
        assert_eq!((img.doc_width, img.doc_height), (2, 2));
        assert_eq!(
            img.rgba,
            vec![
                255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255
            ]
        );

        // 2x1 8-bit PackBits RLE RGB PSD
        let mut rle = b"8BPS".to_vec();
        rle.extend_from_slice(&1u16.to_be_bytes());
        rle.extend_from_slice(&[0; 6]);
        rle.extend_from_slice(&3u16.to_be_bytes());
        rle.extend_from_slice(&1u32.to_be_bytes()); // height
        rle.extend_from_slice(&2u32.to_be_bytes()); // width
        rle.extend_from_slice(&8u16.to_be_bytes());
        rle.extend_from_slice(&3u16.to_be_bytes());
        rle.extend_from_slice(&0u32.to_be_bytes());
        rle.extend_from_slice(&0u32.to_be_bytes());
        rle.extend_from_slice(&0u32.to_be_bytes());
        rle.extend_from_slice(&1u16.to_be_bytes()); // compression = PackBits RLE
        // 3 rows (1 per channel), each encoded as [-1 (repeat 2x), value] = 2 bytes
        for _ in 0..3 {
            rle.extend_from_slice(&2u16.to_be_bytes());
        }
        rle.extend_from_slice(&[0xFF, 10, 0xFF, 20, 0xFF, 30]);
        let img = psd_composite_preview(&mut Cursor::new(&rle), 1600).unwrap();
        assert_eq!(img.rgba, vec![10, 20, 30, 255, 10, 20, 30, 255]);
    }
}
