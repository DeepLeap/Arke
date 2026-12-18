//! Streaming flattened-composite decoder for Adobe Photoshop (`.psd` / `.psb`) documents.
//!
//! Decodes the pre-composited Image Data Section directly into an RGBA8 buffer fitted within
//! `max_side`, using monotonic forward seeking (`seek_relative` / sequential streaming) so large
//! multi-hundred-megabyte PSD/PSB files never flush read buffers or allocate full-resolution RGBA
//! frames.
//!
//! Supported features:
//! - PSD (v1) and PSB (v2, 64-bit section lengths and 32-bit RLE row byte counts)
//! - Bit depths: 1-bit Bitmap, 8-bit, 16-bit unsigned BE (`0..65535`), 32-bit IEEE 754 float HDR
//!   (with ACES Filmic tone mapping + sRGB transfer curve)
//! - Color modes: Bitmap (0), Grayscale (1), Indexed (2, 768-byte planar palette + Resource 1047
//!   transparent index), RGB (3), CMYK (4), Duotone (8, grayscale fallback), Lab (9 -> sRGB)
//! - Compression: Raw (0), PackBits RLE (1), ZIP (2), ZIP with prediction (3)
//! - Resource ID `1057` (`hasRealMergedData == 0`) detection so files saved without "Maximize
//!   Compatibility" return `None` instead of rendering Photoshop's white warning placeholder
//! - Transparent background detection via negative `layer_count` in Layer Info (or `Lr16`/`Lr32`
//!   tagged blocks for 16/32-bit documents), with white-matte un-premultiplication

use std::io::{BufRead, Read, Seek, SeekFrom};

use flate2::read::ZlibDecoder;

/// Maximum document width or height accepted for composite decoding.
const MAX_PSD_DIM: u32 = 65_536;
/// Maximum Image Resources section scanned for metadata (ID 1057 / 1047).
const MAX_RESOURCES: u64 = 64 * 1024 * 1024;
/// Maximum resource entries walked before stopping.
const MAX_RESOURCE_COUNT: usize = 4096;
/// Above this pixel count (or when vertical downscale ratio is `>= 4`), sample representative rows
/// per output band rather than decoding every scanline.
const PSD_SAMPLE_THRESHOLD: u64 = 25_000_000;
/// Maximum RLE row-count entries allocated.
const MAX_PSD_RLE_ROWS: usize = 5 * 65_536;
/// Maximum uncompressed bytes accepted from a single ZIP-compressed image data section.
const MAX_ZIP_DECOMPRESSED: u64 = 512 * 1024 * 1024;
/// Resource ID: Version Info (byte 4 = `hasRealMergedData`).
const RES_VERSION_INFO: u16 = 1057;
/// Resource ID: Transparency Index for Indexed color mode.
const RES_TRANSPARENCY_INDEX: u16 = 1047;

/// Decoded RGBA image from a Photoshop document's flattened composite section.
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

/// Reads the true `(width, height)` pixel dimensions from a PSD/PSB 26-byte header.
pub fn psd_dimensions<R: Read + ?Sized>(r: &mut R) -> Option<(u32, u32)> {
    let mut header = [0u8; 26];
    r.read_exact(&mut header).ok()?;
    if &header[..4] != b"8BPS" || !matches!(u16::from_be_bytes([header[4], header[5]]), 1 | 2) {
        return None;
    }
    let h = u32::from_be_bytes([header[14], header[15], header[16], header[17]]);
    let w = u32::from_be_bytes([header[18], header[19], header[20], header[21]]);
    (w > 0 && h > 0 && w <= MAX_PSD_DIM && h <= MAX_PSD_DIM).then_some((w, h))
}

/// Converts a linear HDR RGB float triplet to sRGB 8-bit using ACES Filmic tone mapping.
pub fn hdr_rgb_to_srgb8(r: f32, g: f32, b: f32) -> [u8; 3] {
    [tone_map_channel(r), tone_map_channel(g), tone_map_channel(b)]
}

fn tone_map_channel(x: f32) -> u8 {
    if !x.is_finite() || x <= 0.0 {
        return 0;
    }
    // ACES Filmic curve (Narkowicz 2015)
    let mapped = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14);
    let clamped = mapped.clamp(0.0, 1.0);
    // Standard sRGB OETF
    let srgb = if clamped <= 0.003_130_8 {
        clamped * 12.92
    } else {
        1.055 * clamped.powf(1.0 / 2.4) - 0.055
    };
    (srgb * 255.0 + 0.5).clamp(0.0, 255.0) as u8
}

/// Forward-only buffered reader tracker that advances via `BufRead::consume` or relative `Seek`
/// instead of `SeekFrom::Start`, preventing `BufReader` buffer flushes on sampled scans.
struct ForwardCursor<'a, R: BufRead + Seek> {
    inner: &'a mut R,
    pos: u64,
}

impl<'a, R: BufRead + Seek> ForwardCursor<'a, R> {
    fn new(inner: &'a mut R) -> Option<Self> {
        let pos = inner.stream_position().ok()?;
        Some(Self { inner, pos })
    }

    fn read_exact(&mut self, buf: &mut [u8]) -> Option<()> {
        self.inner.read_exact(buf).ok()?;
        self.pos = self.pos.checked_add(buf.len() as u64)?;
        Some(())
    }

    fn read_arr<const N: usize>(&mut self) -> Option<[u8; N]> {
        let mut out = [0u8; N];
        self.read_exact(&mut out)?;
        Some(out)
    }

    fn read_u16(&mut self) -> Option<u16> {
        self.read_arr::<2>().map(u16::from_be_bytes)
    }

    fn read_i16(&mut self) -> Option<i16> {
        self.read_arr::<2>().map(i16::from_be_bytes)
    }

    fn read_u32(&mut self) -> Option<u32> {
        self.read_arr::<4>().map(u32::from_be_bytes)
    }

    fn read_u64(&mut self) -> Option<u64> {
        self.read_arr::<8>().map(u64::from_be_bytes)
    }

    /// Advances forward by `delta` bytes without invalidating `BufReader`'s in-memory buffer when
    /// the skip fits inside what is already buffered.
    fn skip(&mut self, delta: u64) -> Option<()> {
        if delta == 0 {
            return Some(());
        }
        let mut rem = delta;
        if let Ok(avail) = self.inner.fill_buf() {
            let buffered = avail.len() as u64;
            if rem <= buffered {
                self.inner.consume(rem as usize);
                self.pos = self.pos.checked_add(rem)?;
                return Some(());
            }
            if buffered > 0 {
                self.inner.consume(buffered as usize);
                self.pos = self.pos.checked_add(buffered)?;
                rem -= buffered;
            }
        }
        let step = i64::try_from(rem).ok()?;
        self.inner.seek(SeekFrom::Current(step)).ok()?;
        self.pos = self.pos.checked_add(rem)?;
        Some(())
    }

    /// Advances forward to absolute byte offset `target` (`target >= self.pos`).
    fn advance_to(&mut self, target: u64) -> Option<()> {
        let delta = target.checked_sub(self.pos)?;
        self.skip(delta)
    }
}

#[derive(Default)]
struct ResourceMeta {
    has_real_merged_data: bool,
    transparent_index: Option<u8>,
}

fn parse_resources<R: BufRead + Seek>(cur: &mut ForwardCursor<'_, R>, len: u64) -> Option<ResourceMeta> {
    let end = cur.pos.checked_add(len)?;
    let mut meta = ResourceMeta {
        has_real_merged_data: true,
        transparent_index: None,
    };
    if len > MAX_RESOURCES {
        cur.advance_to(end)?;
        return Some(meta);
    }
    let mut left = len;
    for _ in 0..MAX_RESOURCE_COUNT {
        if left < 12 {
            break;
        }
        let sig = cur.read_arr::<4>()?;
        if !matches!(&sig, b"8BIM" | b"MeSa" | b"PHUT" | b"AgHg" | b"DCSR") {
            break;
        }
        let id = cur.read_u16()?;
        let name_len = u64::from(cur.read_arr::<1>()?[0]);
        let name_padded = (name_len + 1).next_multiple_of(2);
        cur.skip(name_padded - 1)?;
        let size = cur.read_u32()?;
        let used = 4 + 2 + name_padded + 4;
        let data_padded = u64::from(size).next_multiple_of(2);
        let Some(rest) = left.checked_sub(used + data_padded) else {
            break;
        };
        left = rest;

        if id == RES_VERSION_INFO && size >= 5 {
            let head5 = cur.read_arr::<5>()?;
            if head5[4] == 0 {
                meta.has_real_merged_data = false;
            }
            cur.skip(data_padded - 5)?;
        } else if id == RES_TRANSPARENCY_INDEX && size >= 2 {
            let idx = cur.read_u16()?;
            if let Ok(b) = u8::try_from(idx) {
                meta.transparent_index = Some(b);
            }
            cur.skip(data_padded - 2)?;
        } else {
            cur.skip(data_padded)?;
        }
    }
    cur.advance_to(end)?;
    Some(meta)
}

/// Result of scanning Layer & Mask Info for the signed `layer_count` (`< 0` = merged alpha).
struct LayerScan {
    layer_count: Option<i16>,
}

/// Reads the signed `layer_count` from Layer & Mask Info (falling back to `Lr16`/`Lr32` tagged
/// blocks when 16/32-bit files store a zero-length main Layer Info), then advances past the entire
/// Layer & Mask section.
fn read_layer_count_and_skip<R: BufRead + Seek>(
    cur: &mut ForwardCursor<'_, R>,
    version: u16,
    layer_mask_len: u64,
) -> Option<LayerScan> {
    let section_end = cur.pos.checked_add(layer_mask_len)?;
    if layer_mask_len < 4 {
        cur.advance_to(section_end)?;
        return Some(LayerScan { layer_count: None });
    }
    let len_bytes: u64 = if version == 2 { 8 } else { 4 };
    if layer_mask_len < len_bytes {
        cur.advance_to(section_end)?;
        return Some(LayerScan { layer_count: None });
    }
    let layer_info_len = if version == 2 {
        cur.read_u64()?
    } else {
        u64::from(cur.read_u32()?)
    };
    let mut layer_count: Option<i16> = None;
    if layer_info_len >= 2 && cur.pos.checked_add(layer_info_len)? <= section_end {
        layer_count = Some(cur.read_i16()?);
        cur.advance_to(section_end)?;
        return Some(LayerScan { layer_count });
    }
    // 16-bit / 32-bit PSDs often leave main Layer Info empty (length 0) and store layer count in
    // an Additional Layer Information block (`Lr16` or `Lr32`) after Global Layer Mask Info.
    if cur.pos.checked_add(layer_info_len)? <= section_end {
        cur.skip(layer_info_len)?;
        if section_end.saturating_sub(cur.pos) >= 4 {
            let global_mask_len = u64::from(cur.read_u32()?);
            if cur.pos.checked_add(global_mask_len)? <= section_end {
                cur.skip(global_mask_len)?;
                for _ in 0..256 {
                    if section_end.saturating_sub(cur.pos) < 12 {
                        break;
                    }
                    let sig = cur.read_arr::<4>()?;
                    if !matches!(&sig, b"8BIM" | b"8B64") {
                        break;
                    }
                    let key = cur.read_arr::<4>()?;
                    let is_64 = version == 2
                        && matches!(
                            &key,
                            b"LMsk" | b"Lr16" | b"Lr32" | b"Layr" | b"Mt16" | b"Mt32" | b"Mtrn"
                                | b"Alph" | b"FMsk" | b"lnk2" | b"FEid" | b"FXid" | b"PxSD"
                        );
                    let blk_len = if is_64 {
                        if section_end.saturating_sub(cur.pos) < 8 {
                            break;
                        }
                        cur.read_u64()?
                    } else {
                        u64::from(cur.read_u32()?)
                    };
                    let blk_end = cur.pos.saturating_add(blk_len);
                    if blk_end > section_end {
                        break;
                    }
                    if matches!(&key, b"Lr16" | b"Lr32") && blk_len >= 2 {
                        layer_count = Some(cur.read_i16()?);
                        break;
                    }
                    // Tagged blocks are padded to 4-byte boundaries in PSD/PSB.
                    let padded = blk_len.next_multiple_of(4).min(section_end - cur.pos);
                    cur.skip(padded)?;
                }
            }
        }
    }
    cur.advance_to(section_end)?;
    Some(LayerScan { layer_count })
}

/// Decodes the flattened composited image at the end of a Photoshop (`.psd` / `.psb`) document,
/// streaming planar channels directly into an RGBA buffer fitted within `max_side`.
#[expect(
    clippy::too_many_lines,
    reason = "self-contained streaming PSD/PSB decoder for all color modes and compressions"
)]
pub fn psd_composite_preview<R: BufRead + Seek>(
    r: &mut R,
    max_side: u32,
) -> Option<PsdComposite> {
    let mut cur = ForwardCursor::new(r)?;
    let header = cur.read_arr::<26>()?;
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

    if doc_width == 0 || doc_height == 0 || doc_width > MAX_PSD_DIM || doc_height > MAX_PSD_DIM {
        return None;
    }

    let color_channels = match (color_mode, depth) {
        (0, 1) | (1 | 8, 8 | 16 | 32) | (2, 8) => 1usize,
        (3 | 9, 8 | 16 | 32) => 3usize,
        (4, 8 | 16) => 4usize,
        _ => return None,
    };
    if channels < color_channels {
        return None;
    }

    // Color Mode Data (768-byte planar palette for Indexed mode).
    let color_mode_len = u64::from(cur.read_u32()?);
    let palette = if color_mode == 2 && color_mode_len >= 768 {
        let mut pal = vec![0u8; 768];
        cur.read_exact(&mut pal)?;
        cur.skip(color_mode_len - 768)?;
        Some(pal)
    } else {
        cur.skip(color_mode_len)?;
        None
    };
    if color_mode == 2 && palette.is_none() {
        return None;
    }

    // Image Resources: check ID 1057 (hasRealMergedData) and ID 1047 (transparent index).
    let resources_len = u64::from(cur.read_u32()?);
    let meta = parse_resources(&mut cur, resources_len)?;
    if !meta.has_real_merged_data {
        return None;
    }

    // Layer & Mask Information: detect negative layer_count for true merged transparency.
    let layer_mask_len = if version == 2 {
        cur.read_u64()?
    } else {
        u64::from(cur.read_u32()?)
    };
    let layer_scan = read_layer_count_and_skip(&mut cur, version, layer_mask_len)?;
    let has_transparency = layer_scan.layer_count.is_some_and(|c| c < 0)
        && channels > color_channels
        && matches!(color_mode, 1 | 3 | 4 | 8 | 9);
    let needed_channels = color_channels + usize::from(has_transparency);

    let compression = cur.read_u16()?;
    if !matches!(compression, 0..=3) {
        return None;
    }

    let max_side = max_side.max(1);
    let (out_w, out_h) = fit_dimensions(doc_width, doc_height, max_side);
    let dst_w = out_w as usize;
    let dst_h = out_h as usize;
    let src_w = doc_width as usize;
    let src_h = doc_height as usize;

    let row_bytes = match depth {
        1 => src_w.div_ceil(8),
        8 => src_w,
        16 => src_w.checked_mul(2)?,
        32 => src_w.checked_mul(4)?,
        _ => return None,
    };

    // We store decoded channels in planar f32 or u8 output grids of size dst_w * dst_h.
    // For 32-bit float HDR we keep f32 per output pixel so ACES tone mapping operates on linear values.
    let pixel_count = dst_w.checked_mul(dst_h)?;
    let mut out_u8 = if depth == 32 {
        Vec::new()
    } else {
        vec![255u8; pixel_count.checked_mul(needed_channels)?]
    };
    let mut out_f32 = if depth == 32 {
        vec![0.0f32; pixel_count.checked_mul(needed_channels)?]
    } else {
        Vec::new()
    };

    let sample_only = u64::from(doc_width) * u64::from(doc_height) > PSD_SAMPLE_THRESHOLD
        || doc_height >= out_h.saturating_mul(4);

    match compression {
        0 => {
            let data_start = cur.pos;
            let channel_bytes = (row_bytes as u64).checked_mul(u64::from(doc_height))?;
            let mut row_buf = vec![0u8; row_bytes];
            let mut acc_u = vec![0u64; dst_w];
            let mut acc_f = vec![0.0f64; dst_w];
            for ch in 0..needed_channels {
                let ch_offset = data_start.checked_add(channel_bytes.checked_mul(ch as u64)?)?;
                if sample_only {
                    for oy in 0..dst_h {
                        let (y0, y1) = row_span(oy, dst_h, src_h);
                        let samples = sample_rows(y0, y1);
                        acc_u.fill(0);
                        acc_f.fill(0.0);
                        for &sy in &samples {
                            let row_off = ch_offset.checked_add((sy as u64).checked_mul(row_bytes as u64)?)?;
                            cur.advance_to(row_off)?;
                            cur.read_exact(&mut row_buf)?;
                            accumulate_scanline(&row_buf, src_w, depth, dst_w, &mut acc_u, &mut acc_f);
                        }
                        store_band(
                            &acc_u,
                            &acc_f,
                            samples.len() as u64,
                            src_w,
                            dst_w,
                            oy,
                            ch,
                            needed_channels,
                            depth,
                            &mut out_u8,
                            &mut out_f32,
                        );
                    }
                } else {
                    cur.advance_to(ch_offset)?;
                    for oy in 0..dst_h {
                        let (y0, y1) = row_span(oy, dst_h, src_h);
                        acc_u.fill(0);
                        acc_f.fill(0.0);
                        for _ in y0..y1 {
                            cur.read_exact(&mut row_buf)?;
                            accumulate_scanline(&row_buf, src_w, depth, dst_w, &mut acc_u, &mut acc_f);
                        }
                        store_band(
                            &acc_u,
                            &acc_f,
                            (y1 - y0) as u64,
                            src_w,
                            dst_w,
                            oy,
                            ch,
                            needed_channels,
                            depth,
                            &mut out_u8,
                            &mut out_f32,
                        );
                    }
                }
            }
        }
        1 => {
            let total_rows = channels.checked_mul(src_h)?;
            let needed_rows = needed_channels.checked_mul(src_h)?;
            if needed_rows > MAX_PSD_RLE_ROWS {
                return None;
            }
            let count_size: u64 = if version == 2 { 4 } else { 2 };
            let mut counts = Vec::with_capacity(needed_rows);
            for _ in 0..needed_rows {
                let c = if version == 2 {
                    cur.read_u32()? as usize
                } else {
                    usize::from(cur.read_u16()?)
                };
                if c > row_bytes.saturating_mul(2).saturating_add(64) {
                    return None;
                }
                counts.push(c);
            }
            let skipped_counts = (total_rows - needed_rows) as u64;
            cur.skip(skipped_counts.checked_mul(count_size)?)?;

            let payload_start = cur.pos;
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
            let mut acc_u = vec![0u64; dst_w];
            let mut acc_f = vec![0.0f64; dst_w];
            for ch in 0..needed_channels {
                let base_idx = ch * src_h;
                if sample_only {
                    for oy in 0..dst_h {
                        let (y0, y1) = row_span(oy, dst_h, src_h);
                        let samples = sample_rows(y0, y1);
                        acc_u.fill(0);
                        acc_f.fill(0.0);
                        for &sy in &samples {
                            let idx = base_idx + sy;
                            let c = counts[idx];
                            cur.advance_to(row_offsets[idx])?;
                            comp_buf.resize(c, 0);
                            cur.read_exact(&mut comp_buf)?;
                            decode_packbits(&comp_buf, &mut row_buf)?;
                            accumulate_scanline(&row_buf, src_w, depth, dst_w, &mut acc_u, &mut acc_f);
                        }
                        store_band(
                            &acc_u,
                            &acc_f,
                            samples.len() as u64,
                            src_w,
                            dst_w,
                            oy,
                            ch,
                            needed_channels,
                            depth,
                            &mut out_u8,
                            &mut out_f32,
                        );
                    }
                } else {
                    for oy in 0..dst_h {
                        let (y0, y1) = row_span(oy, dst_h, src_h);
                        acc_u.fill(0);
                        acc_f.fill(0.0);
                        for y in y0..y1 {
                            let c = counts[base_idx + y];
                            comp_buf.resize(c, 0);
                            cur.read_exact(&mut comp_buf)?;
                            decode_packbits(&comp_buf, &mut row_buf)?;
                            accumulate_scanline(&row_buf, src_w, depth, dst_w, &mut acc_u, &mut acc_f);
                        }
                        store_band(
                            &acc_u,
                            &acc_f,
                            (y1 - y0) as u64,
                            src_w,
                            dst_w,
                            oy,
                            ch,
                            needed_channels,
                            depth,
                            &mut out_u8,
                            &mut out_f32,
                        );
                    }
                }
            }
        }
        2 | 3 => {
            let total_needed_bytes = (row_bytes as u64)
                .checked_mul(u64::from(doc_height))?
                .checked_mul(needed_channels as u64)?;
            if total_needed_bytes > MAX_ZIP_DECOMPRESSED {
                return None;
            }
            let predicted = compression == 3;
            let mut zdec = ZlibDecoder::new(cur.inner);
            let mut raw_row = vec![0u8; row_bytes];
            let mut decoded_row = vec![0u8; row_bytes];
            let mut acc_u = vec![0u64; dst_w];
            let mut acc_f = vec![0.0f64; dst_w];
            for ch in 0..needed_channels {
                for oy in 0..dst_h {
                    let (y0, y1) = row_span(oy, dst_h, src_h);
                    acc_u.fill(0);
                    acc_f.fill(0.0);
                    for _ in y0..y1 {
                        zdec.read_exact(&mut raw_row).ok()?;
                        let row_slice = if predicted {
                            unpredict_row(&mut raw_row, &mut decoded_row, src_w, depth);
                            &decoded_row
                        } else {
                            &raw_row
                        };
                        accumulate_scanline(row_slice, src_w, depth, dst_w, &mut acc_u, &mut acc_f);
                    }
                    store_band(
                        &acc_u,
                        &acc_f,
                        (y1 - y0) as u64,
                        src_w,
                        dst_w,
                        oy,
                        ch,
                        needed_channels,
                        depth,
                        &mut out_u8,
                        &mut out_f32,
                    );
                }
            }
        }
        _ => return None,
    }

    // Assemble final straight-alpha RGBA8 buffer according to color mode, depth, and transparency.
    let mut rgba = vec![255u8; pixel_count.checked_mul(4)?];
    if depth == 32 {
        for i in 0..pixel_count {
            let base = i * needed_channels;
            let dst = i * 4;
            let a_f = if has_transparency {
                out_f32[base + color_channels].clamp(0.0, 1.0)
            } else {
                1.0
            };
            let alpha = if has_transparency {
                (a_f * 255.0 + 0.5) as u8
            } else {
                255
            };
            // Photoshop composites 32-bit merged data over white (1.0) in linear float space;
            // undo white matte linearly BEFORE nonlinear ACES Filmic + sRGB tone mapping.
            let unpremul = |c: f32| -> f32 {
                if !has_transparency {
                    c
                } else if a_f <= 1e-5 {
                    0.0
                } else {
                    ((c - (1.0 - a_f)) / a_f).max(0.0)
                }
            };
            let [r, g, b] = match color_mode {
                1 | 8 => {
                    let v = tone_map_channel(unpremul(out_f32[base]));
                    [v, v, v]
                }
                3 => hdr_rgb_to_srgb8(
                    unpremul(out_f32[base]),
                    unpremul(out_f32[base + 1]),
                    unpremul(out_f32[base + 2]),
                ),
                9 => {
                    let l = (out_f32[base] * 100.0).clamp(0.0, 100.0);
                    let a = out_f32[base + 1];
                    let bv = out_f32[base + 2];
                    let rgb = lab_to_srgb(l, a, bv);
                    if has_transparency {
                        unpremultiply_white(rgb, alpha)
                    } else {
                        rgb
                    }
                }
                _ => return None,
            };
            rgba[dst] = r;
            rgba[dst + 1] = g;
            rgba[dst + 2] = b;
            rgba[dst + 3] = alpha;
        }
    } else {
        for i in 0..pixel_count {
            let base = i * needed_channels;
            let dst = i * 4;
            let mut alpha = if has_transparency {
                out_u8[base + color_channels]
            } else {
                255
            };
            let [r, g, b] = match color_mode {
                // Bitmap (0 = white, 1 = black in Photoshop 1-bit bitmap -> inverted during accumulate)
                0 | 1 | 8 => {
                    let v = out_u8[base];
                    [v, v, v]
                }
                2 => {
                    let pal = palette.as_ref()?;
                    let idx = out_u8[base];
                    if meta.transparent_index == Some(idx) {
                        alpha = 0;
                        [0, 0, 0]
                    } else {
                        let k = usize::from(idx);
                        [pal[k], pal[256 + k], pal[512 + k]]
                    }
                }
                3 => [out_u8[base], out_u8[base + 1], out_u8[base + 2]],
                4 => {
                    // Photoshop CMYK channels are inverted (0 = full ink, 255 = no ink).
                    let (c, m, y, k) = (
                        u16::from(out_u8[base]),
                        u16::from(out_u8[base + 1]),
                        u16::from(out_u8[base + 2]),
                        u16::from(out_u8[base + 3]),
                    );
                    [
                        ((c * k) / 255) as u8,
                        ((m * k) / 255) as u8,
                        ((y * k) / 255) as u8,
                    ]
                }
                9 => {
                    let l = f32::from(out_u8[base]) * (100.0 / 255.0);
                    let a = f32::from(out_u8[base + 1]) - 128.0;
                    let bv = f32::from(out_u8[base + 2]) - 128.0;
                    lab_to_srgb(l, a, bv)
                }
                _ => return None,
            };
            let [r, g, b] = if has_transparency {
                unpremultiply_white([r, g, b], alpha)
            } else {
                [r, g, b]
            };
            rgba[dst] = r;
            rgba[dst + 1] = g;
            rgba[dst + 2] = b;
            rgba[dst + 3] = alpha;
        }
    }

    Some(PsdComposite {
        width: out_w,
        height: out_h,
        doc_width,
        doc_height,
        rgba,
    })
}

/// Removes Photoshop's white-matte premultiplication from a composited pixel:
/// `C_stored = C * A + 1 * (1 - A)  =>  C = (C_stored - (1 - A)) / A`.
fn unpremultiply_white(rgb: [u8; 3], alpha: u8) -> [u8; 3] {
    if alpha == 0 {
        return [0, 0, 0];
    }
    if alpha == 255 {
        return rgb;
    }
    let a = i32::from(alpha);
    let inv_a = 255 - a;
    rgb.map(|c| {
        let num = (i32::from(c) - inv_a).max(0) * 255 + a / 2;
        (num / a).clamp(0, 255) as u8
    })
}

/// Converts CIE Lab (D50/D65 approximation for preview) to sRGB8.
fn lab_to_srgb(l: f32, a: f32, b: f32) -> [u8; 3] {
    let fy = (l + 16.0) / 116.0;
    let fx = a / 500.0 + fy;
    let fz = fy - b / 200.0;
    let inv_f = |t: f32| {
        if t > 0.206_896_55 {
            t * t * t
        } else {
            (t - 16.0 / 116.0) / 7.787_037
        }
    };
    let x = inv_f(fx) * 0.950_47;
    let y = inv_f(fy);
    let z = inv_f(fz) * 1.088_83;
    let lin = [
        3.240_454_2 * x - 1.537_138_5 * y - 0.498_531_4 * z,
        -0.969_266 * x + 1.876_010_8 * y + 0.041_556 * z,
        0.055_643_4 * x - 0.204_025_9 * y + 1.057_225_2 * z,
    ];
    lin.map(|c| {
        let c = c.clamp(0.0, 1.0);
        let s = if c <= 0.003_130_8 {
            c * 12.92
        } else {
            1.055 * c.powf(1.0 / 2.4) - 0.055
        };
        (s * 255.0 + 0.5).clamp(0.0, 255.0) as u8
    })
}

/// Reverses PSD ZIP-with-prediction (compression = 3) for one scanline without heap allocation.
fn unpredict_row(src: &mut [u8], dst: &mut [u8], src_w: usize, depth: u16) {
    match depth {
        8 => {
            let mut acc = 0u8;
            for (d, &s) in dst.iter_mut().zip(src.iter()) {
                acc = acc.wrapping_add(s);
                *d = acc;
            }
        }
        16 => {
            let mut acc = 0u16;
            for x in 0..src_w {
                let off = x * 2;
                let delta = u16::from_be_bytes([src[off], src[off + 1]]);
                acc = acc.wrapping_add(delta);
                let bytes = acc.to_be_bytes();
                dst[off] = bytes[0];
                dst[off + 1] = bytes[1];
            }
        }
        32 => {
            // TIFF Predictor 3: horizontal byte delta across entire scanline in-place on `src`,
            // then de-interleave 4 byte planes `[b0..][b1..][b2..][b3..]` into big-endian f32.
            let mut acc = 0u8;
            for byte in src.iter_mut() {
                acc = acc.wrapping_add(*byte);
                *byte = acc;
            }
            for x in 0..src_w {
                let off = x * 4;
                dst[off] = src[x];
                dst[off + 1] = src[src_w + x];
                dst[off + 2] = src[src_w * 2 + x];
                dst[off + 3] = src[src_w * 3 + x];
            }
        }
        _ => dst.copy_from_slice(src),
    }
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

fn row_span(oy: usize, dst_h: usize, src_h: usize) -> (usize, usize) {
    let y0 = oy * src_h / dst_h;
    let y1 = ((oy + 1) * src_h / dst_h).max(y0 + 1).min(src_h);
    (y0, y1)
}

/// Picks up to 2 representative source rows within `[y0, y1)` for fast anti-aliased sampling.
fn sample_rows(y0: usize, y1: usize) -> Vec<usize> {
    let span = y1.saturating_sub(y0);
    if span <= 2 {
        (y0..y1).collect()
    } else {
        vec![y0 + span / 3, y0 + (span * 2) / 3]
    }
}

fn accumulate_scanline(
    row: &[u8],
    src_w: usize,
    depth: u16,
    dst_w: usize,
    acc_u: &mut [u64],
    acc_f: &mut [f64],
) {
    match depth {
        1 => {
            for (ox, slot) in acc_u.iter_mut().enumerate() {
                let x0 = ox * src_w / dst_w;
                let x1 = ((ox + 1) * src_w / dst_w).max(x0 + 1).min(src_w);
                let mut sum = 0u64;
                for x in x0..x1 {
                    let bit = (row[x / 8] >> (7 - (x % 8))) & 1;
                    // PSD Bitmap: 0 = white, 1 = black
                    sum += if bit == 0 { 255 } else { 0 };
                }
                *slot += sum;
            }
        }
        8 => {
            for (ox, slot) in acc_u.iter_mut().enumerate() {
                let x0 = ox * src_w / dst_w;
                let x1 = ((ox + 1) * src_w / dst_w).max(x0 + 1).min(src_w);
                let mut sum = 0u64;
                for &v in &row[x0..x1] {
                    sum += u64::from(v);
                }
                *slot += sum;
            }
        }
        16 => {
            for (ox, slot) in acc_u.iter_mut().enumerate() {
                let x0 = ox * src_w / dst_w;
                let x1 = ((ox + 1) * src_w / dst_w).max(x0 + 1).min(src_w);
                let mut sum = 0u64;
                for x in x0..x1 {
                    let off = x * 2;
                    let v16 = u64::from(u16::from_be_bytes([row[off], row[off + 1]]));
                    sum += (v16 * 255 + 32_768) / 65_535;
                }
                *slot += sum;
            }
        }
        32 => {
            for (ox, slot) in acc_f.iter_mut().enumerate() {
                let x0 = ox * src_w / dst_w;
                let x1 = ((ox + 1) * src_w / dst_w).max(x0 + 1).min(src_w);
                let mut sum = 0.0f64;
                for x in x0..x1 {
                    let off = x * 4;
                    let v = f32::from_be_bytes([row[off], row[off + 1], row[off + 2], row[off + 3]]);
                    if v.is_finite() {
                        sum += f64::from(v);
                    }
                }
                *slot += sum;
            }
        }
        _ => {}
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal helper writing one planar band into u8 or f32 output"
)]
fn store_band(
    acc_u: &[u64],
    acc_f: &[f64],
    rows_in_band: u64,
    src_w: usize,
    dst_w: usize,
    oy: usize,
    ch: usize,
    needed_channels: usize,
    depth: u16,
    out_u8: &mut [u8],
    out_f32: &mut [f32],
) {
    let row_base = oy * dst_w * needed_channels + ch;
    if depth == 32 {
        for (ox, &sum) in acc_f.iter().enumerate() {
            let x0 = ox * src_w / dst_w;
            let x1 = ((ox + 1) * src_w / dst_w).max(x0 + 1).min(src_w);
            let denom = (rows_in_band * ((x1 - x0) as u64)) as f64;
            out_f32[row_base + ox * needed_channels] = (sum / denom) as f32;
        }
    } else {
        for (ox, &sum) in acc_u.iter().enumerate() {
            let x0 = ox * src_w / dst_w;
            let x1 = ((ox + 1) * src_w / dst_w).max(x0 + 1).min(src_w);
            let denom = rows_in_band * ((x1 - x0) as u64);
            out_u8[row_base + ox * needed_channels] = ((sum + denom / 2) / denom).min(255) as u8;
        }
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

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::Compression;
    use flate2::write::ZlibEncoder;
    use std::io::{BufReader, Cursor, Write as _};

    fn resource_block(id: u16, data: &[u8]) -> Vec<u8> {
        let mut out = b"8BIM".to_vec();
        out.extend_from_slice(&id.to_be_bytes());
        out.extend_from_slice(&[0, 0]);
        out.extend_from_slice(&u32::try_from(data.len()).unwrap().to_be_bytes());
        out.extend_from_slice(data);
        if data.len() % 2 == 1 {
            out.push(0);
        }
        out
    }

    fn build_psd(
        w: u32,
        h: u32,
        channels: u16,
        depth: u16,
        mode: u16,
        color_data: &[u8],
        resources: &[u8],
        layer_count: Option<i16>,
        comp: u16,
        payload: &[u8],
    ) -> Vec<u8> {
        let mut out = b"8BPS".to_vec();
        out.extend_from_slice(&1u16.to_be_bytes());
        out.extend_from_slice(&[0; 6]);
        out.extend_from_slice(&channels.to_be_bytes());
        out.extend_from_slice(&h.to_be_bytes());
        out.extend_from_slice(&w.to_be_bytes());
        out.extend_from_slice(&depth.to_be_bytes());
        out.extend_from_slice(&mode.to_be_bytes());
        out.extend_from_slice(&u32::try_from(color_data.len()).unwrap().to_be_bytes());
        out.extend_from_slice(color_data);
        out.extend_from_slice(&u32::try_from(resources.len()).unwrap().to_be_bytes());
        out.extend_from_slice(resources);
        if let Some(lc) = layer_count {
            let mut lm = Vec::new();
            lm.extend_from_slice(&2u32.to_be_bytes()); // layer_info_len = 2
            lm.extend_from_slice(&lc.to_be_bytes());
            out.extend_from_slice(&u32::try_from(lm.len()).unwrap().to_be_bytes());
            out.extend_from_slice(&lm);
        } else {
            out.extend_from_slice(&0u32.to_be_bytes());
        }
        out.extend_from_slice(&comp.to_be_bytes());
        out.extend_from_slice(payload);
        out
    }

    #[test]
    fn rejects_psd_without_real_merged_data_resource_1057() {
        let res = resource_block(RES_VERSION_INFO, &[0, 0, 0, 1, 0]);
        let psd = build_psd(1, 1, 3, 8, 3, &[], &res, None, 0, &[255, 255, 255]);
        let mut reader = BufReader::new(Cursor::new(psd));
        assert!(psd_composite_preview(&mut reader, 1600).is_none());
    }

    #[test]
    fn unpremultiplies_white_matte_only_when_layer_count_negative() {
        // Pure red (255, 0, 0) at 50% alpha (128) composited over white = (255, 127, 127), A=128.
        let payload = [255u8, 127, 127, 128];
        let transparent = build_psd(1, 1, 4, 8, 3, &[], &[], Some(-2), 0, &payload);
        let mut r1 = BufReader::new(Cursor::new(transparent));
        let img1 = psd_composite_preview(&mut r1, 1600).unwrap();
        assert_eq!(img1.rgba[3], 128);
        assert_eq!(img1.rgba[0], 255);
        assert!(img1.rgba[1] <= 2 && img1.rgba[2] <= 2);

        // Positive layer_count: ch4 is an extra spot/alpha channel, NOT transparency!
        let opaque = build_psd(1, 1, 4, 8, 3, &[], &[], Some(2), 0, &[200, 100, 50, 0]);
        let mut r2 = BufReader::new(Cursor::new(opaque));
        let img2 = psd_composite_preview(&mut r2, 1600).unwrap();
        assert_eq!(img2.rgba, vec![200, 100, 50, 255]);
    }

    #[test]
    fn decodes_16bit_raw_and_32bit_zip_predicted_and_indexed_psd() {
        // 16-bit raw RGB
        let mut p16 = Vec::new();
        for ch in [[65535u16, 0], [0, 65535], [0, 0]] {
            for v in ch {
                p16.extend_from_slice(&v.to_be_bytes());
            }
        }
        let psd16 = build_psd(2, 1, 3, 16, 3, &[], &[], None, 0, &p16);
        let mut r16 = BufReader::new(Cursor::new(&psd16));
        assert_eq!(psd_dimensions(&mut Cursor::new(&psd16)), Some((2, 1)));
        let img16 = psd_composite_preview(&mut r16, 1600).unwrap();
        assert_eq!(img16.rgba, vec![255, 0, 0, 255, 0, 255, 0, 255]);

        // 32-bit float ZIP (comp = 2) grayscale 1x1 linear 1.0 -> tone-mapped bright gray/white
        let mut enc = ZlibEncoder::new(Vec::new(), Compression::fast());
        enc.write_all(&1.0f32.to_be_bytes()).unwrap();
        let z32 = enc.finish().unwrap();
        let psd32 = build_psd(1, 1, 1, 32, 1, &[], &[], None, 2, &z32);
        let mut r32 = BufReader::new(Cursor::new(psd32));
        let img32 = psd_composite_preview(&mut r32, 1600).unwrap();
        assert!(img32.rgba[0] > 180 && img32.rgba[3] == 255);

        // Indexed mode with transparent index = 1
        let mut pal = vec![0u8; 768];
        pal[0] = 40;
        pal[256] = 120;
        pal[512] = 200;
        let res = resource_block(RES_TRANSPARENCY_INDEX, &1u16.to_be_bytes());
        let psdi = build_psd(2, 1, 1, 8, 2, &pal, &res, None, 0, &[0, 1]);
        let mut ri = BufReader::new(Cursor::new(psdi));
        let imgi = psd_composite_preview(&mut ri, 1600).unwrap();
        assert_eq!(imgi.rgba, vec![40, 120, 200, 255, 0, 0, 0, 0]);
    }

    #[test]
    fn unpremultiplies_32bit_hdr_transparent_shadow_in_linear_space() {
        // Two 32-bit RGBA pixels over white matte (layer_count = -1), ZIP+Predictor (comp = 3):
        // px0: pure black shadow (0,0,0) at A=0.5 -> stored linear (0.5, 0.5, 0.5, 0.5)
        // px1: HDR red glow (4.0,0,0) at A=0.5 -> stored linear (2.5, 0.5, 0.5, 0.5)
        let planes: [[f32; 2]; 4] = [[0.5, 2.5], [0.5, 0.5], [0.5, 0.5], [0.5, 0.5]];
        let mut raw_pred = Vec::new();
        for ch in planes {
            let b0 = ch[0].to_be_bytes();
            let b1 = ch[1].to_be_bytes();
            let interleaved = [b0[0], b1[0], b0[1], b1[1], b0[2], b1[2], b0[3], b1[3]];
            let mut prev = 0u8;
            for b in interleaved {
                raw_pred.push(b.wrapping_sub(prev));
                prev = b;
            }
        }
        let mut enc = ZlibEncoder::new(Vec::new(), Compression::fast());
        enc.write_all(&raw_pred).unwrap();
        let zdata = enc.finish().unwrap();

        let psd = build_psd(2, 1, 4, 32, 3, &[], &[], Some(-1), 3, &zdata);
        let mut r = BufReader::new(Cursor::new(psd));
        let img = psd_composite_preview(&mut r, 1600).unwrap();
        // px0 must stay true black [0, 0, 0, 128], never washed-out light gray [157, 157, 157, 128].
        assert_eq!(&img.rgba[0..4], &[0, 0, 0, 128]);
        // px1 must stay pure saturated HDR red with zero green/blue white-matte halo.
        assert!(img.rgba[4] >= 220, "bright red: {}", img.rgba[4]);
        assert_eq!(img.rgba[5], 0);
        assert_eq!(img.rgba[6], 0);
        assert_eq!(img.rgba[7], 128);
    }
}
