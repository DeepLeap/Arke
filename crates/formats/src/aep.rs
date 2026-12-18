//! Adobe After Effects project (`.aep` / `.aet`) structure reader.
//!
//! Standard `.aep` files do not embed a rendered preview image; instead they store an IFF
//! (`RIFX`/`Egg!`) tree of folders, compositions (name, dimensions, frame rate, layer count) and
//! footage references (`Als2`/`alas`). Parsing those chunks lets the preview pane show what is
//! inside an After Effects project and locate local referenced media without launching AE.

use std::collections::HashSet;

/// Largest `.aep` / `.aet` file parsed for preview. Most real projects are a few hundred KB to a
/// few dozen MB.
pub const MAX_AEP_BYTES: u64 = 64 * 1024 * 1024;
/// Maximum folder nesting depth walked inside an IFF tree.
const MAX_DEPTH: usize = 16;
/// Maximum items collected from one project.
const MAX_ITEMS: usize = 2048;
/// Maximum unique footage paths kept for display and reference lookup.
const MAX_FOOTAGE_PATHS: usize = 128;

/// One composition inside an After Effects project.
#[derive(Clone, Debug, PartialEq)]
pub struct AepComp {
    /// Composition name (`Utf8` chunk).
    pub name: String,
    /// Frame width in pixels (`cdta` offset 140), 0 if unavailable.
    pub width: u16,
    /// Frame height in pixels (`cdta` offset 142), 0 if unavailable.
    pub height: u16,
    /// Frame rate in frames per second (`cdta` offset 156 + fractional 158), 0 if unavailable.
    pub fps: f32,
    /// Number of `LIST/Layr` layers in the composition.
    pub layers: usize,
}

/// Summary extracted from an After Effects binary project file.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AepSummary {
    /// OCIO color management config name, if present in the project header.
    pub ocio_config: Option<String>,
    /// Compositions found in the project.
    pub comps: Vec<AepComp>,
    /// Unique external footage paths referenced by `Als2`/`alas` records.
    pub footage_paths: Vec<String>,
    /// Number of footage items counted in the project tree.
    pub footage_count: usize,
    /// Number of folder items counted in the project tree.
    pub folder_count: usize,
}

/// Parses an After Effects binary project (`RIFX ... Egg!`) from `bytes`. Returns `None` if the
/// buffer is not an AE binary project.
pub fn parse_aep(bytes: &[u8]) -> Option<AepSummary> {
    if bytes.len() < 12 || &bytes[..4] != b"RIFX" || &bytes[8..12] != b"Egg!" {
        return None;
    }
    let mut state = WalkState::default();
    walk_top(bytes, 12, bytes.len(), &mut state);
    Some(state.summary)
}

#[derive(Default)]
struct WalkState {
    summary: AepSummary,
    seen_paths: HashSet<String>,
    items_visited: usize,
}

fn read_be_u16(bytes: &[u8], off: usize) -> Option<u16> {
    let slice = bytes.get(off..off + 2)?;
    Some(u16::from_be_bytes([slice[0], slice[1]]))
}

fn read_be_u32(bytes: &[u8], off: usize) -> Option<u32> {
    let slice = bytes.get(off..off + 4)?;
    Some(u32::from_be_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn walk_top(bytes: &[u8], start: usize, end: usize, state: &mut WalkState) {
    let mut pos = start;
    while pos + 8 <= end {
        let Some(tag) = bytes.get(pos..pos + 4) else {
            break;
        };
        let Some(sz) = read_be_u32(bytes, pos + 4) else {
            break;
        };
        let sz = sz as usize;
        let body_start = pos + 8;
        let body_end = body_start.saturating_add(sz).min(end);
        if tag == b"Utf8" && state.summary.ocio_config.is_none() {
            if let Ok(text) = std::str::from_utf8(&bytes[body_start..body_end])
                && let Some(ocio) = extract_json_string(text, "ocioConfigurationFile")
                && !ocio.is_empty()
            {
                state.summary.ocio_config = Some(ocio);
            }
        } else if tag == b"LIST"
            && let Some(sub) = bytes.get(body_start..body_start + 4)
            && sub == b"Fold"
        {
            walk_folder(bytes, body_start + 4, body_end, 0, state);
        }
        let step = 8usize.saturating_add(sz).saturating_add(sz & 1);
        if step == 0 {
            break;
        }
        pos = pos.saturating_add(step);
    }
}

fn walk_folder(bytes: &[u8], start: usize, end: usize, depth: usize, state: &mut WalkState) {
    if depth >= MAX_DEPTH || state.items_visited >= MAX_ITEMS {
        return;
    }
    let mut pos = start;
    while pos + 8 <= end && state.items_visited < MAX_ITEMS {
        let Some(tag) = bytes.get(pos..pos + 4) else {
            break;
        };
        let Some(sz) = read_be_u32(bytes, pos + 4) else {
            break;
        };
        let sz = sz as usize;
        let body_start = pos + 8;
        let body_end = body_start.saturating_add(sz).min(end);
        if tag == b"LIST"
            && let Some(sub) = bytes.get(body_start..body_start + 4)
        {
            if sub == b"Item" {
                state.items_visited += 1;
                parse_item(bytes, body_start + 4, body_end, depth, state);
            } else if matches!(sub, b"Fold" | b"Sfdr") {
                walk_folder(bytes, body_start + 4, body_end, depth + 1, state);
            }
        }
        let step = 8usize.saturating_add(sz).saturating_add(sz & 1);
        if step == 0 {
            break;
        }
        pos = pos.saturating_add(step);
    }
}

fn parse_item(bytes: &[u8], start: usize, end: usize, depth: usize, state: &mut WalkState) {
    let mut pos = start;
    let mut item_type: Option<u16> = None;
    let mut name = String::new();
    let mut cdta: Option<&[u8]> = None;
    let mut layers = 0usize;
    let mut subfolders: Vec<(usize, usize)> = Vec::new();
    let mut footage_found: Vec<String> = Vec::new();

    while pos + 8 <= end {
        let Some(tag) = bytes.get(pos..pos + 4) else {
            break;
        };
        let Some(sz) = read_be_u32(bytes, pos + 4) else {
            break;
        };
        let sz = sz as usize;
        let body_start = pos + 8;
        let body_end = body_start.saturating_add(sz).min(end);
        match tag {
            b"idta" if item_type.is_none() => {
                item_type = read_be_u16(bytes, body_start);
            }
            b"Utf8" if name.is_empty() => {
                let raw = String::from_utf8_lossy(&bytes[body_start..body_end]);
                raw.trim_matches('\0').trim().clone_into(&mut name);
            }
            b"cdta" if cdta.is_none() => {
                cdta = Some(&bytes[body_start..body_end]);
            }
            b"LIST" => {
                if let Some(sub) = bytes.get(body_start..body_start + 4) {
                    if sub == b"Sfdr" {
                        subfolders.push((body_start + 4, body_end));
                    } else if sub == b"Layr" {
                        layers += 1;
                    } else if sub == b"Pin " {
                        collect_pin_paths(bytes, body_start + 4, body_end, &mut footage_found);
                    }
                }
            }
            _ => {}
        }
        let step = 8usize.saturating_add(sz).saturating_add(sz & 1);
        if step == 0 {
            break;
        }
        pos = pos.saturating_add(step);
    }

    match item_type {
        // Folder item
        Some(1) => state.summary.folder_count += 1,
        // Composition item
        Some(4) => {
            let (width, height, fps) = cdta.map_or((0, 0, 0.0), parse_cdta);
            state.summary.comps.push(AepComp {
                name: if name.is_empty() {
                    "未命名合成".to_owned()
                } else {
                    name
                },
                width,
                height,
                fps,
                layers,
            });
        }
        // Footage item
        Some(7) => {
            state.summary.footage_count += 1;
            for path in footage_found {
                if state.summary.footage_paths.len() < MAX_FOOTAGE_PATHS
                    && state.seen_paths.insert(path.clone())
                {
                    state.summary.footage_paths.push(path);
                }
            }
        }
        _ => {}
    }

    for (sf_start, sf_end) in subfolders {
        walk_folder(bytes, sf_start, sf_end, depth + 1, state);
    }
}

fn parse_cdta(cdta: &[u8]) -> (u16, u16, f32) {
    let width = read_be_u16(cdta, 140).unwrap_or(0);
    let height = read_be_u16(cdta, 142).unwrap_or(0);
    let fps_int = read_be_u16(cdta, 156).unwrap_or(0);
    let fps_frac = read_be_u16(cdta, 158).unwrap_or(0);
    let fps = f32::from(fps_int) + f32::from(fps_frac) / 65536.0;
    (width, height, fps)
}

fn collect_pin_paths(bytes: &[u8], start: usize, end: usize, out: &mut Vec<String>) {
    let mut pos = start;
    while pos + 8 <= end {
        let Some(tag) = bytes.get(pos..pos + 4) else {
            break;
        };
        let Some(sz) = read_be_u32(bytes, pos + 4) else {
            break;
        };
        let sz = sz as usize;
        let body_start = pos + 8;
        let body_end = body_start.saturating_add(sz).min(end);
        if tag == b"LIST"
            && let Some(sub) = bytes.get(body_start..body_start + 4)
            && sub == b"Als2"
        {
            collect_alas(bytes, body_start + 4, body_end, out);
        }
        let step = 8usize.saturating_add(sz).saturating_add(sz & 1);
        if step == 0 {
            break;
        }
        pos = pos.saturating_add(step);
    }
}

fn collect_alas(bytes: &[u8], start: usize, end: usize, out: &mut Vec<String>) {
    let mut pos = start;
    while pos + 8 <= end {
        let Some(tag) = bytes.get(pos..pos + 4) else {
            break;
        };
        let Some(sz) = read_be_u32(bytes, pos + 4) else {
            break;
        };
        let sz = sz as usize;
        let body_start = pos + 8;
        let body_end = body_start.saturating_add(sz).min(end);
        if tag == b"alas" {
            let text = String::from_utf8_lossy(&bytes[body_start..body_end]);
            if let Some(path) = extract_json_string(&text, "fullpath")
                && !path.is_empty()
            {
                out.push(path);
            }
        }
        let step = 8usize.saturating_add(sz).saturating_add(sz & 1);
        if step == 0 {
            break;
        }
        pos = pos.saturating_add(step);
    }
}

/// Extracts a JSON string value for `"key"` from a flat JSON object (`alas` or header `Utf8`),
/// unescaping standard JSON escape sequences (`\"`, `\\`, `\/`, `\uXXXX`).
fn extract_json_string(json: &str, key: &str) -> Option<String> {
    let needle = format!("\"{key}\"");
    let after_key = json.get(json.find(&needle)? + needle.len()..)?;
    let after_colon = after_key.trim_start().strip_prefix(':')?.trim_start();
    let rest = after_colon.strip_prefix('"')?;
    let mut out = String::new();
    let mut chars = rest.chars();
    while let Some(c) = chars.next() {
        match c {
            '"' => return Some(out),
            '\\' => match chars.next()? {
                '"' => out.push('"'),
                '\\' => out.push('\\'),
                '/' => out.push('/'),
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                'u' => {
                    let mut hex = String::with_capacity(4);
                    for _ in 0..4 {
                        hex.push(chars.next()?);
                    }
                    let code = u32::from_str_radix(&hex, 16).ok()?;
                    if let Some(ch) = char::from_u32(code) {
                        out.push(ch);
                    }
                }
                other => out.push(other),
            },
            other => out.push(other),
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chunk(tag: &[u8; 4], body: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(8 + body.len() + 1);
        out.extend_from_slice(tag);
        out.extend_from_slice(&u32::try_from(body.len()).unwrap().to_be_bytes());
        out.extend_from_slice(body);
        if body.len() % 2 == 1 {
            out.push(0);
        }
        out
    }

    fn list(sub: &[u8; 4], children: &[Vec<u8>]) -> Vec<u8> {
        let mut body = sub.to_vec();
        for c in children {
            body.extend_from_slice(c);
        }
        chunk(b"LIST", &body)
    }

    #[test]
    fn parses_comp_and_footage_from_rifx_aep() {
        let mut cdta = vec![0u8; 204];
        cdta[140..142].copy_from_slice(&1920u16.to_be_bytes());
        cdta[142..144].copy_from_slice(&1080u16.to_be_bytes());
        cdta[156..158].copy_from_slice(&25u16.to_be_bytes());

        let comp = list(
            b"Item",
            &[
                chunk(b"idta", &4u16.to_be_bytes()),
                chunk(b"Utf8", "主合成".as_bytes()),
                chunk(b"cdta", &cdta),
                list(b"Layr", &[]),
                list(b"Layr", &[]),
            ],
        );
        let footage = list(
            b"Item",
            &[
                chunk(b"idta", &7u16.to_be_bytes()),
                chunk(b"Utf8", b""),
                list(
                    b"Pin ",
                    &[list(
                        b"Als2",
                        &[chunk(b"alas", br#"{"fullpath":"D:\\Work\\shot01.png"}"#)],
                    )],
                ),
            ],
        );
        let fold = list(b"Fold", &[comp, footage]);
        let mut aep = b"RIFX".to_vec();
        let body = [
            b"Egg!".to_vec(),
            chunk(b"Utf8", br#"{"ocioConfigurationFile":"ACES 1.2"}"#),
            fold,
        ]
        .concat();
        aep.extend_from_slice(&u32::try_from(body.len()).unwrap().to_be_bytes());
        aep.extend_from_slice(&body);

        let parsed = parse_aep(&aep).unwrap();
        assert_eq!(parsed.ocio_config.as_deref(), Some("ACES 1.2"));
        assert_eq!(parsed.comps.len(), 1);
        assert_eq!(parsed.comps[0].name, "主合成");
        assert_eq!(parsed.comps[0].width, 1920);
        assert_eq!(parsed.comps[0].height, 1080);
        assert!((parsed.comps[0].fps - 25.0).abs() < 0.01);
        assert_eq!(parsed.comps[0].layers, 2);
        assert_eq!(parsed.footage_count, 1);
        assert_eq!(parsed.footage_paths, vec![r"D:\Work\shot01.png"]);
    }

    #[test]
    fn non_aep_returns_none() {
        assert!(parse_aep(b"not an aep file").is_none());
    }
}
