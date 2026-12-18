//! The pictures design files carry of themselves, for thumbnails (#365). Nothing is rendered: a
//! file without a picture of its own has none, and gets its usual icon.
//!
//! - Photoshop (PSD, and PSB for large documents): the JPEG thumbnail in image resource 1036, or
//!   1033 in files from Photoshop 4 (red and blue swapped). Full flattened composite decoding lives
//!   in [`crate::psd`].
//! - Illustrator (AI): the JPEG thumbnail in the file's XMP metadata (`xmpGImg:image`, base64),
//!   which Illustrator writes near the start of the file.
//! - Cinema 4D (C4D): the viewport preview JPEG (or custom PNG) embedded near the scene header,
//!   parsed with a full JPEG marker / PNG chunk state machine so EXIF thumbnails never truncate it.
//!
//! Every length read from the file is checked against what is left and against a cap before
//! anything is allocated, so a damaged or hostile file can't make these read far or panic.

use std::io::{Read, Seek, SeekFrom};

pub use crate::psd::{PsdComposite, psd_composite_preview, psd_dimensions};

/// Largest image resource section read through ([`psd_thumbnail`]). Photoshop's is tens of
/// kilobytes to a few megabytes (ICC profiles, XMP, paths); past this it isn't one.
pub const MAX_RESOURCES: u64 = 64 * 1024 * 1024;
/// Largest thumbnail resource or embedded preview image read.
const MAX_THUMBNAIL: u32 = 8 * 1024 * 1024;
/// Largest base64 thumbnail taken from XMP. Illustrator's is at most 256 px.
const MAX_XMP_THUMBNAIL: usize = 8 * 1024 * 1024;
/// Most image resources walked before giving up (a real file has a few dozen).
const MAX_RESOURCE_COUNT: usize = 4096;
/// Initial scan window for fallback Cinema 4D preview search.
const MAX_C4D_SCAN: usize = 512 * 1024;
/// PNG file header signature.
const PNG_SIG: &[u8; 8] = b"\x89PNG\r\n\x1a\n";

/// Image resource id of Photoshop's thumbnail (Photoshop 5 and later).
const THUMBNAIL: u16 = 1036;
/// Image resource id of Photoshop 4's thumbnail: the same, but in BGR order.
const THUMBNAIL_PS4: u16 = 1033;
/// A thumbnail resource's header: format, width, height, row bytes, total size, compressed size,
/// bits per pixel, planes.
const THUMBNAIL_HEADER: usize = 28;
/// The thumbnail resource's format for JPEG data (`kJpegRGB`); the other, raw RGB, isn't used.
const JPEG_RGB: u32 = 1;

/// A picture embedded in a design file (JPEG, or PNG for custom Cinema 4D previews).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Embedded {
    /// Encoded image bytes (JPEG, or PNG for custom previews; decoded by magic sniffing).
    pub jpeg: Vec<u8>,
    /// Red and blue are swapped (Photoshop 4's thumbnail resource).
    pub bgr: bool,
}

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

/// The preview JPEG or PNG a Cinema 4D project (`.c4d`) carries near its header; `None` when the
/// file is not a Cinema 4D scene or contains no complete embedded preview image.
pub fn c4d_thumbnail(r: &mut (impl Read + Seek)) -> Option<Embedded> {
    let head = read_array::<45>(r)?;
    // Modern Cinema 4D files (`QC4DC4D6`, `PC4DC4D6`, etc.) store the preview image byte length as
    // a big-endian u32 at bytes 41..45, immediately followed by the image bytes at offset 45.
    if &head[1..4] == b"C4D" && &head[4..8] == b"C4D6" {
        let len = u32::from_be_bytes([head[41], head[42], head[43], head[44]]);
        if (16..=MAX_THUMBNAIL).contains(&len)
            && let Some(buf) = read_vec(r, len as usize)
            && is_verified_embedded_image(&buf)
        {
            return Some(Embedded {
                jpeg: buf,
                bgr: false,
            });
        }
    }

    // Fallback for older Cinema 4D revisions (`FORM..MC4D` etc.) or shifted preview chunks: verify
    // a `C4D` signature in the first 16 bytes, then extract a complete JPEG or PNG using a proper
    // marker/chunk walker (never naive `find(FF D9)`).
    find(&head[..16], b"C4D")?;
    r.seek(SeekFrom::Start(0)).ok()?;
    let mut scan = Vec::new();
    r.take(MAX_C4D_SCAN as u64).read_to_end(&mut scan).ok()?;

    let jpeg_at = find(&scan, &[0xFF, 0xD8, 0xFF]);
    let png_at = find(&scan, PNG_SIG);
    let (start, is_png) = match (jpeg_at, png_at) {
        (Some(j), Some(p)) => {
            if p < j {
                (p, true)
            } else {
                (j, false)
            }
        }
        (Some(j), None) => (j, false),
        (None, Some(p)) => (p, true),
        (None, None) => return None,
    };

    // If a preceding big-endian length prefix exists, accept it ONLY when the extracted buffer is
    // a complete, structurally verified JPEG or PNG.
    if start >= 4 {
        let len = u32::from_be_bytes([
            scan[start - 4],
            scan[start - 3],
            scan[start - 2],
            scan[start - 1],
        ]);
        if (16..=MAX_THUMBNAIL).contains(&len) {
            if let Some(end) = start.checked_add(len as usize)
                && let Some(slice) = scan.get(start..end)
                && is_verified_embedded_image(slice)
            {
                return Some(Embedded {
                    jpeg: slice.to_vec(),
                    bgr: false,
                });
            }
            if start.saturating_add(len as usize) > scan.len() {
                r.seek(SeekFrom::Start(start as u64)).ok()?;
                if let Some(buf) = read_vec(r, len as usize)
                    && is_verified_embedded_image(&buf)
                {
                    return Some(Embedded {
                        jpeg: buf,
                        bgr: false,
                    });
                }
            }
        }
    }

    let parsed_len = if is_png {
        png_len_from_slice(scan.get(start..)?)
    } else {
        jpeg_len_from_slice(scan.get(start..)?)
    };
    if let Some(len) = parsed_len
        && let Some(slice) = scan.get(start..start + len)
    {
        return Some(Embedded {
            jpeg: slice.to_vec(),
            bgr: false,
        });
    }

    // Image spans past MAX_C4D_SCAN: read up to MAX_THUMBNAIL from `start` and walk again.
    r.seek(SeekFrom::Start(start as u64)).ok()?;
    let mut full = Vec::new();
    r.take(u64::from(MAX_THUMBNAIL)).read_to_end(&mut full).ok()?;
    let len = if is_png {
        png_len_from_slice(&full)?
    } else {
        jpeg_len_from_slice(&full)?
    };
    Some(Embedded {
        jpeg: full.get(..len)?.to_vec(),
        bgr: false,
    })
}

fn is_verified_embedded_image(bytes: &[u8]) -> bool {
    jpeg_len_from_slice(bytes).is_some_and(|n| n == bytes.len())
        || png_len_from_slice(bytes).is_some_and(|n| n == bytes.len())
}

/// Walks JPEG markers from SOI (`FF D8`) to the true outer EOI (`FF D9`), skipping length-prefixed
/// segments (including `APP1` EXIF thumbnails that contain their own inner `FF D9`) and entropy
/// byte-stuffing (`FF 00`) / restart markers (`FF D0..D7`).
fn jpeg_len_from_slice(bytes: &[u8]) -> Option<usize> {
    if bytes.len() < 4 || bytes[0] != 0xFF || bytes[1] != 0xD8 {
        return None;
    }
    let mut i = 2usize;
    let mut segments = 0usize;
    while i + 2 <= bytes.len() && segments < 4096 {
        segments += 1;
        while i + 1 < bytes.len() && bytes[i] == 0xFF && bytes[i + 1] == 0xFF {
            i += 1;
        }
        if bytes.get(i).copied() != Some(0xFF) {
            return None;
        }
        let marker = *bytes.get(i + 1)?;
        i += 2;
        match marker {
            0xD9 => return Some(i),
            0xD8 | 0x01 | 0xD0..=0xD7 => continue,
            _ => {}
        }
        let seg_len = usize::from(u16::from_be_bytes([*bytes.get(i)?, *bytes.get(i + 1)?]));
        if seg_len < 2 {
            return None;
        }
        i = i.checked_add(seg_len)?;
        if i > bytes.len() {
            return None;
        }
        if marker == 0xDA {
            // Entropy-coded scan data: advance until a non-stuffed, non-restart marker.
            while i + 1 < bytes.len() {
                if bytes[i] != 0xFF {
                    i += 1;
                    continue;
                }
                while i + 1 < bytes.len() && bytes[i + 1] == 0xFF {
                    i += 1;
                }
                let next = *bytes.get(i + 1)?;
                if next == 0x00 || (0xD0..=0xD7).contains(&next) {
                    i += 2;
                    continue;
                }
                break;
            }
        }
    }
    None
}

/// Walks PNG chunks from signature through `IEND` + 4-byte CRC.
fn png_len_from_slice(bytes: &[u8]) -> Option<usize> {
    if !bytes.starts_with(PNG_SIG) {
        return None;
    }
    let mut i = 8usize;
    let mut chunks = 0usize;
    while bytes.len().saturating_sub(i) >= 12 && chunks < 4096 {
        chunks += 1;
        let len = u32::from_be_bytes([bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]]) as usize;
        let ctype = bytes.get(i + 4..i + 8)?;
        let next = i.checked_add(12)?.checked_add(len)?;
        if next > bytes.len() {
            return None;
        }
        i = next;
        if ctype == b"IEND" {
            return Some(i);
        }
    }
    None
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
    const JPEG: &[u8] = &[0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x05, 1, 2, 3, 0xFF, 0xD9];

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
                bgr: false,
            })
        );
    }

    #[test]
    fn psb_and_photoshop_4_thumbnails_are_read() {
        let psb = psd(2, &[], &[resource(THUMBNAIL, b"", &thumbnail_resource(JPEG))]);
        assert_eq!(read(&psb).map(|e| (e.jpeg, e.bgr)), Some((JPEG.to_vec(), false)));

        let old = psd(1, &[], &[resource(THUMBNAIL_PS4, b"", &thumbnail_resource(JPEG))]);
        assert_eq!(read(&old).map(|e| (e.jpeg, e.bgr)), Some((JPEG.to_vec(), true)));
    }

    fn b64(bytes: &[u8]) -> String {
        const TABLE: &[u8; 64] =
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::new();
        for chunk in bytes.chunks(3) {
            let b0 = u32::from(chunk[0]);
            let b1 = u32::from(*chunk.get(1).unwrap_or(&0));
            let b2 = u32::from(*chunk.get(2).unwrap_or(&0));
            let n = (b0 << 16) | (b1 << 8) | b2;
            out.push(TABLE[((n >> 18) & 63) as usize] as char);
            out.push(TABLE[((n >> 12) & 63) as usize] as char);
            out.push(if chunk.len() > 1 {
                TABLE[((n >> 6) & 63) as usize] as char
            } else {
                '='
            });
            out.push(if chunk.len() > 2 {
                TABLE[(n & 63) as usize] as char
            } else {
                '='
            });
        }
        out
    }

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
    fn c4d_extracts_pc4d_qc4d_exif_jpeg_and_custom_png() {
        // JPEG containing an APP1 EXIF segment with an embedded inner FF D9 before the real SOS/EOI.
        let mut exif_jpeg = vec![0xFF, 0xD8];
        // APP1 segment: length = 2 + 8 = 10, body contains inner FF D8 ... FF D9!
        exif_jpeg.extend_from_slice(&[0xFF, 0xE1, 0x00, 0x0A, 0xFF, 0xD8, 0x11, 0x22, 0xFF, 0xD9, 0x00, 0x00]);
        // SOS segment (len=4, 2 payload bytes) + entropy data containing FF 00 + real EOI
        exif_jpeg.extend_from_slice(&[0xFF, 0xDA, 0x00, 0x04, 0x01, 0x02, 0xAA, 0xFF, 0x00, 0xBB, 0xFF, 0xD9]);

        // 1. PC4DC4D6 fast path
        let mut bytes = vec![0u8; 45];
        bytes[..8].copy_from_slice(b"PC4DC4D6");
        bytes[41..45].copy_from_slice(&u32::try_from(exif_jpeg.len()).unwrap().to_be_bytes());
        bytes.extend_from_slice(&exif_jpeg);
        bytes.extend_from_slice(&[0xAB; 32]);
        assert_eq!(
            c4d_thumbnail(&mut Cursor::new(&bytes)).unwrap().jpeg,
            exif_jpeg
        );

        // 2. Fallback scan with bogus 4-byte prefix + EXIF FF D9 trap
        let mut old = b"FORM\x00\x00\x01\x00MC4Dxxxx".to_vec();
        old.extend_from_slice(&[0x00, 0x00, 0x00, 0x12]); // bogus length 18 (< exif_jpeg.len())
        old.extend_from_slice(&exif_jpeg);
        old.extend_from_slice(&[0xCC; 32]);
        assert_eq!(
            c4d_thumbnail(&mut Cursor::new(&old)).unwrap().jpeg,
            exif_jpeg
        );

        // 3. Custom PNG preview inside C4D
        let mut png = PNG_SIG.to_vec();
        png.extend_from_slice(&[0, 0, 0, 0]);
        png.extend_from_slice(b"IEND");
        png.extend_from_slice(&[0xAE, 0x42, 0x60, 0x82]);
        let mut c4d_png = vec![0u8; 45];
        c4d_png[..8].copy_from_slice(b"QC4DC4D6");
        c4d_png[41..45].copy_from_slice(&u32::try_from(png.len()).unwrap().to_be_bytes());
        c4d_png.extend_from_slice(&png);
        assert_eq!(
            c4d_thumbnail(&mut Cursor::new(&c4d_png)).unwrap().jpeg,
            png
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
}
