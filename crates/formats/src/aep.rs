//! Adobe After Effects project (`.aep` / `.aet` / `.aepx`) structure reader.
//!
//! Standard `.aep` / `.aepx` files do not embed a rendered preview image; instead they store a
//! tree of folders, compositions (name, dimensions, frame rate, layer count) and footage
//! references (`Als2`/`alas`). Parsing those chunks lets the preview pane show what is inside an
//! After Effects project and locate local referenced media without launching AE.

use std::collections::HashSet;

use quick_xml::Reader as XmlReader;
use quick_xml::events::Event as XmlEvent;
use serde::Deserialize;

/// Largest `.aep` / `.aet` / `.aepx` file parsed for preview.
pub const MAX_AEP_BYTES: u64 = 64 * 1024 * 1024;
/// Maximum folder nesting depth walked inside a project tree.
const MAX_DEPTH: usize = 16;
/// Maximum items collected from one project.
const MAX_ITEMS: usize = 2048;
/// Maximum unique footage references kept for display and relative relocation.
const MAX_FOOTAGE_PATHS: usize = 128;

/// One composition inside an After Effects project.
#[derive(Clone, Debug, PartialEq)]
pub struct AepComp {
    /// Composition name (`Utf8` or `LIST/tdsn -> Utf8` chunk); empty when unnamed in the file.
    pub name: String,
    /// Frame width in pixels (`cdta` offset 140), 0 if unavailable or out of sanity range.
    pub width: u16,
    /// Frame height in pixels (`cdta` offset 142), 0 if unavailable or out of sanity range.
    pub height: u16,
    /// Frame rate in frames per second (`cdta` offset 156 + fractional 158), 0 if unavailable.
    pub fps: f32,
    /// Number of `LIST/Layr` layers in the composition.
    pub layers: usize,
}

/// External footage path and relative relocation metadata from an AE `alas` JSON record.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AepFootageRef {
    /// Original absolute path saved by After Effects.
    pub fullpath: String,
    /// Whether the footage reference points to an image sequence directory.
    pub target_is_folder: bool,
    /// Number of parent directories to ascend from the `.aep` file to reach the shared ancestor.
    pub ascendcount_base: u32,
    /// Number of parent directories from the target to the shared ancestor.
    pub ascendcount_target: u32,
}

/// Summary extracted from an After Effects binary (`.aep`/`.aet`) or XML (`.aepx`) project file.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AepSummary {
    /// After Effects version decoded from `head` (e.g. `"24.5"`), when available.
    pub ae_version: Option<String>,
    /// OCIO color management config name, if present in the project header.
    pub ocio_config: Option<String>,
    /// Compositions found in the project.
    pub comps: Vec<AepComp>,
    /// Unique external footage references extracted from `Als2`/`alas` records.
    pub footage_refs: Vec<AepFootageRef>,
    /// Number of footage items counted in the project tree.
    pub footage_count: usize,
    /// Number of folder items counted in the project tree.
    pub folder_count: usize,
}

#[derive(Deserialize)]
struct AlasJson {
    #[serde(default)]
    fullpath: String,
    #[serde(default)]
    target_is_folder: bool,
    #[serde(default)]
    ascendcount_base: u32,
    #[serde(default)]
    ascendcount_target: u32,
}

#[derive(Deserialize)]
struct OcioHeaderJson {
    #[serde(default, rename = "ocioConfigurationFile")]
    ocio_configuration_file: String,
}

/// Parses either a binary After Effects project (`.aep`/`.aet`, `RIFX ... Egg!`) or an XML
/// project (`.aepx`). Returns `None` if `bytes` is neither.
pub fn parse_project(bytes: &[u8]) -> Option<AepSummary> {
    if bytes.len() >= 12 && &bytes[..4] == b"RIFX" && &bytes[8..12] == b"Egg!" {
        return parse_aep(bytes);
    }
    parse_aepx(bytes)
}

/// Parses an After Effects binary project (`RIFX ... Egg!`) from `bytes`.
pub fn parse_aep(bytes: &[u8]) -> Option<AepSummary> {
    if bytes.len() < 12 || &bytes[..4] != b"RIFX" || &bytes[8..12] != b"Egg!" {
        return None;
    }
    let mut state = WalkState::default();
    walk_top(bytes, 12, bytes.len(), &mut state);
    Some(state.summary)
}

#[derive(Default)]
struct XmlItem {
    item_type: Option<u16>,
    name: String,
    cdta: Option<Vec<u8>>,
    layers: usize,
    footage: Vec<AepFootageRef>,
}

/// Parses an After Effects XML project (`.aepx`, `<AfterEffectsProject>`).
#[expect(
    clippy::too_many_lines,
    reason = "single-pass XML state machine mapping aepx tags into AepSummary"
)]
pub fn parse_aepx(bytes: &[u8]) -> Option<AepSummary> {
    let text = std::str::from_utf8(bytes).ok()?;
    let head_end = text.floor_char_boundary(text.len().min(512));
    if !text[..head_end].contains("AfterEffectsProject") {
        return None;
    }
    let mut reader = XmlReader::from_str(text);
    reader.config_mut().trim_text(true);
    let mut state = WalkState::default();

    let mut items: Vec<XmlItem> = Vec::new();
    let mut in_text_tag: Option<&'static str> = None;
    let mut in_tdsn = false;
    let mut ignored_item_depth = 0usize;
    let mut layr_depth = 0usize;

    loop {
        match reader.read_event() {
            Ok(XmlEvent::Start(e)) => {
                let tag = e.name();
                let local = tag.as_ref();
                if ignored_item_depth > 0 {
                    if local == "Item" {
                        ignored_item_depth += 1;
                    }
                    continue;
                }
                if layr_depth > 0 {
                    if local == "Layr" {
                        layr_depth += 1;
                    }
                    continue;
                }
                if local == "Item" {
                    if state.items_visited < MAX_ITEMS {
                        state.items_visited += 1;
                        items.push(XmlItem::default());
                    } else {
                        ignored_item_depth = 1;
                    }
                } else if local == "tdsn" {
                    in_tdsn = true;
                } else if local == "Layr" {
                    if let Some(cur) = items.last_mut() {
                        cur.layers += 1;
                    }
                    layr_depth = 1;
                } else if local == "Utf8" || local == "string" {
                    in_text_tag = Some("utf8");
                } else if local == "alas" {
                    in_text_tag = Some("alas");
                } else if local == "head" {
                    if let Some(bdata) = xml_bdata_attr(&e)
                        && state.summary.ae_version.is_none()
                    {
                        state.summary.ae_version = parse_head_version(&bdata);
                    }
                } else if local == "idta" {
                    if let Some(cur) = items.last_mut()
                        && cur.item_type.is_none()
                        && let Some(bdata) = xml_bdata_attr(&e)
                    {
                        cur.item_type = read_be_u16(&bdata, 0);
                    }
                } else if local == "cdta"
                    && let Some(cur) = items.last_mut()
                    && cur.cdta.is_none()
                    && let Some(bdata) = xml_bdata_attr(&e)
                {
                    cur.cdta = Some(bdata);
                }
            }
            Ok(XmlEvent::Empty(e)) => {
                if ignored_item_depth > 0 || layr_depth > 0 {
                    continue;
                }
                let tag = e.name();
                let local = tag.as_ref();
                if local == "head" {
                    if let Some(bdata) = xml_bdata_attr(&e)
                        && state.summary.ae_version.is_none()
                    {
                        state.summary.ae_version = parse_head_version(&bdata);
                    }
                } else if local == "idta" {
                    if let Some(cur) = items.last_mut()
                        && cur.item_type.is_none()
                        && let Some(bdata) = xml_bdata_attr(&e)
                    {
                        cur.item_type = read_be_u16(&bdata, 0);
                    }
                } else if local == "cdta" {
                    if let Some(cur) = items.last_mut()
                        && cur.cdta.is_none()
                        && let Some(bdata) = xml_bdata_attr(&e)
                    {
                        cur.cdta = Some(bdata);
                    }
                } else if local == "Layr"
                    && let Some(cur) = items.last_mut()
                {
                    cur.layers += 1;
                }
            }
            Ok(XmlEvent::Text(t)) => {
                if ignored_item_depth > 0 || layr_depth > 0 {
                    continue;
                }
                if let Some(kind) = in_text_tag {
                    let content = t.xml10_content();
                    let trimmed = content.trim_matches('\0').trim();
                    match kind {
                        "utf8" => {
                            if let Some(cur) = items.last_mut() {
                                if cur.name.is_empty()
                                    && !trimmed.is_empty()
                                    && (in_tdsn || cur.cdta.is_none())
                                {
                                    trimmed.clone_into(&mut cur.name);
                                }
                            } else if state.summary.ocio_config.is_none()
                                && let Some(ocio) = parse_ocio_json(trimmed)
                            {
                                state.summary.ocio_config = Some(ocio);
                            }
                        }
                        "alas" => {
                            if let Some(cur) = items.last_mut()
                                && let Some(fref) = parse_alas_json(trimmed)
                            {
                                cur.footage.push(fref);
                            }
                        }
                        _ => {}
                    }
                }
            }
            Ok(XmlEvent::End(e)) => {
                let tag = e.name();
                let local = tag.as_ref();
                if ignored_item_depth > 0 {
                    if local == "Item" {
                        ignored_item_depth -= 1;
                    }
                    continue;
                }
                if layr_depth > 0 {
                    if local == "Layr" {
                        layr_depth -= 1;
                    }
                    continue;
                }
                if local == "Utf8" || local == "string" || local == "alas" {
                    in_text_tag = None;
                } else if local == "tdsn" {
                    in_tdsn = false;
                } else if local == "Item"
                    && let Some(done) = items.pop()
                {
                    record_item(
                        done.item_type,
                        done.name,
                        done.cdta.as_deref(),
                        done.layers,
                        done.footage,
                        &mut state,
                    );
                }
            }
            Ok(XmlEvent::Eof) => break,
            Err(_) => return None,
            _ => {}
        }
    }
    Some(state.summary)
}

fn xml_bdata_attr(e: &quick_xml::events::BytesStart<'_>) -> Option<Vec<u8>> {
    for attr in e.attributes().flatten() {
        if attr.key.as_ref() == "bdata" {
            return decode_hex(&attr.value);
        }
    }
    None
}

fn decode_hex(text: &str) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(text.len() / 2);
    let mut hi: Option<u8> = None;
    for b in text.bytes() {
        if b.is_ascii_whitespace() {
            continue;
        }
        let nibble = match b {
            b'0'..=b'9' => b - b'0',
            b'a'..=b'f' => b - b'a' + 10,
            b'A'..=b'F' => b - b'A' + 10,
            _ => return None,
        };
        if let Some(h) = hi.take() {
            out.push((h << 4) | nibble);
        } else {
            hi = Some(nibble);
        }
    }
    hi.is_none().then_some(out)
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

/// Decodes After Effects' bit-packed version word from bytes `4..8` of the `head` chunk.
fn parse_head_version(head: &[u8]) -> Option<String> {
    let w = read_be_u32(head, 4)?;
    let major = (((w >> 24) & 3) << 3) | ((w >> 19) & 7);
    let minor = (w >> 15) & 0xF;
    let bugfix = (w >> 11) & 0xF;
    if !(1..=99).contains(&major) {
        return None;
    }
    if bugfix > 0 {
        Some(format!("{major}.{minor}.{bugfix}"))
    } else {
        Some(format!("{major}.{minor}"))
    }
}

fn parse_ocio_json(text: &str) -> Option<String> {
    let trimmed = text.trim_matches('\0').trim();
    if !trimmed.starts_with('{') {
        return None;
    }
    let parsed: OcioHeaderJson = serde_json::from_str(trimmed).ok()?;
    (!parsed.ocio_configuration_file.is_empty()).then_some(parsed.ocio_configuration_file)
}

fn parse_alas_json(text: &str) -> Option<AepFootageRef> {
    let trimmed = text.trim_matches('\0').trim();
    if !trimmed.starts_with('{') {
        return None;
    }
    let parsed: AlasJson = serde_json::from_str(trimmed).ok()?;
    if parsed.fullpath.is_empty() {
        return None;
    }
    Some(AepFootageRef {
        fullpath: parsed.fullpath,
        target_is_folder: parsed.target_is_folder,
        ascendcount_base: parsed.ascendcount_base,
        ascendcount_target: parsed.ascendcount_target,
    })
}

fn next_chunk(pos: usize, sz: usize) -> Option<usize> {
    let aligned = sz.checked_add(sz & 1)?;
    pos.checked_add(8)?.checked_add(aligned)
}

fn walk_top(bytes: &[u8], start: usize, end: usize, state: &mut WalkState) {
    let mut pos = start;
    while end.saturating_sub(pos) >= 8 {
        let Some(tag) = bytes.get(pos..pos + 4) else {
            break;
        };
        let Some(sz) = read_be_u32(bytes, pos + 4) else {
            break;
        };
        let sz = sz as usize;
        let body_start = pos + 8;
        let body_end = body_start.saturating_add(sz).min(end);
        if tag == b"head" && state.summary.ae_version.is_none() {
            state.summary.ae_version = parse_head_version(&bytes[body_start..body_end]);
        } else if tag == b"Utf8" && state.summary.ocio_config.is_none() {
            if let Ok(text) = std::str::from_utf8(&bytes[body_start..body_end])
                && let Some(ocio) = parse_ocio_json(text)
            {
                state.summary.ocio_config = Some(ocio);
            }
        } else if tag == b"LIST"
            && let Some(sub) = bytes.get(body_start..body_start + 4)
            && sub == b"Fold"
        {
            walk_folder(bytes, body_start + 4, body_end, 0, state);
        }
        let Some(next) = next_chunk(pos, sz) else {
            break;
        };
        pos = next;
    }
}

fn walk_folder(bytes: &[u8], start: usize, end: usize, depth: usize, state: &mut WalkState) {
    if depth >= MAX_DEPTH || state.items_visited >= MAX_ITEMS {
        return;
    }
    let mut pos = start;
    while end.saturating_sub(pos) >= 8 && state.items_visited < MAX_ITEMS {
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
        let Some(next) = next_chunk(pos, sz) else {
            break;
        };
        pos = next;
    }
}

fn parse_item(bytes: &[u8], start: usize, end: usize, depth: usize, state: &mut WalkState) {
    let mut pos = start;
    let mut item_type: Option<u16> = None;
    let mut name = String::new();
    let mut cdta: Option<&[u8]> = None;
    let mut layers = 0usize;
    let mut subfolders: Vec<(usize, usize)> = Vec::new();
    let mut footage_found: Vec<AepFootageRef> = Vec::new();

    while end.saturating_sub(pos) >= 8 {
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
                    } else if sub == b"tdsn" && name.is_empty() {
                        if let Some(tdsn_name) = read_tdsn_name(bytes, body_start + 4, body_end) {
                            name = tdsn_name;
                        }
                    } else if sub == b"Pin " {
                        collect_pin_paths(bytes, body_start + 4, body_end, &mut footage_found);
                    }
                }
            }
            _ => {}
        }
        let Some(next) = next_chunk(pos, sz) else {
            break;
        };
        pos = next;
    }

    record_item(item_type, name, cdta, layers, footage_found, state);

    for (sf_start, sf_end) in subfolders {
        walk_folder(bytes, sf_start, sf_end, depth + 1, state);
    }
}

fn read_tdsn_name(bytes: &[u8], start: usize, end: usize) -> Option<String> {
    let mut pos = start;
    while end.saturating_sub(pos) >= 8 {
        let tag = bytes.get(pos..pos + 4)?;
        let sz = read_be_u32(bytes, pos + 4)? as usize;
        let body_start = pos + 8;
        let body_end = body_start.saturating_add(sz).min(end);
        if tag == b"Utf8" {
            let raw = String::from_utf8_lossy(&bytes[body_start..body_end]);
            let trimmed = raw.trim_matches('\0').trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_owned());
            }
        }
        pos = next_chunk(pos, sz)?;
    }
    None
}

fn record_item(
    item_type: Option<u16>,
    name: String,
    cdta: Option<&[u8]>,
    layers: usize,
    footage_found: Vec<AepFootageRef>,
    state: &mut WalkState,
) {
    match item_type {
        // Folder item
        Some(1) => state.summary.folder_count += 1,
        // Composition item
        Some(4) => {
            let (width, height, fps) = cdta.map_or((0, 0, 0.0), parse_cdta);
            state.summary.comps.push(AepComp {
                name,
                width,
                height,
                fps,
                layers,
            });
        }
        // Footage item
        Some(7) => {
            state.summary.footage_count += 1;
            for fref in footage_found {
                if state.summary.footage_refs.len() < MAX_FOOTAGE_PATHS
                    && state.seen_paths.insert(fref.fullpath.clone())
                {
                    state.summary.footage_refs.push(fref);
                }
            }
        }
        _ => {}
    }
}

fn parse_cdta(cdta: &[u8]) -> (u16, u16, f32) {
    let raw_w = read_be_u16(cdta, 140).unwrap_or(0);
    let raw_h = read_be_u16(cdta, 142).unwrap_or(0);
    let (width, height) = if (1..=30_000).contains(&raw_w) && (1..=30_000).contains(&raw_h) {
        (raw_w, raw_h)
    } else {
        (0, 0)
    };
    let fps_int = read_be_u16(cdta, 156).unwrap_or(0);
    let fps_frac = read_be_u16(cdta, 158).unwrap_or(0);
    let raw_fps = f32::from(fps_int) + f32::from(fps_frac) / 65536.0;
    let fps = if (0.1..=1000.0).contains(&raw_fps) {
        raw_fps
    } else {
        0.0
    };
    (width, height, fps)
}

fn collect_pin_paths(bytes: &[u8], start: usize, end: usize, out: &mut Vec<AepFootageRef>) {
    let mut pos = start;
    while end.saturating_sub(pos) >= 8 {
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
        let Some(next) = next_chunk(pos, sz) else {
            break;
        };
        pos = next;
    }
}

fn collect_alas(bytes: &[u8], start: usize, end: usize, out: &mut Vec<AepFootageRef>) {
    let mut pos = start;
    while end.saturating_sub(pos) >= 8 {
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
            if let Some(fref) = parse_alas_json(&text) {
                out.push(fref);
            }
        }
        let Some(next) = next_chunk(pos, sz) else {
            break;
        };
        pos = next;
    }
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
    fn parses_comp_tdsn_version_and_surrogate_footage_from_rifx_aep() {
        let mut head = vec![0u8; 20];
        // major=24 (0b11_000 -> high2=3, low3=0), minor=5, bugfix=1
        let ver_word: u32 = (3 << 24) | (5 << 15) | (1 << 11);
        head[4..8].copy_from_slice(&ver_word.to_be_bytes());

        let mut cdta = vec![0u8; 204];
        cdta[140..142].copy_from_slice(&1920u16.to_be_bytes());
        cdta[142..144].copy_from_slice(&1080u16.to_be_bytes());
        cdta[156..158].copy_from_slice(&25u16.to_be_bytes());

        let comp = list(
            b"Item",
            &[
                chunk(b"idta", &4u16.to_be_bytes()),
                list(b"tdsn", &[chunk(b"Utf8", "MainComp".as_bytes())]),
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
                        &[chunk(
                            b"alas",
                            br#"{"fullpath":"D:\\Work\\\uD83D\uDE80\\shot01.png","target_is_folder":false,"ascendcount_base":2,"ascendcount_target":1}"#,
                        )],
                    )],
                ),
            ],
        );
        let fold = list(b"Fold", &[comp, footage]);
        let mut aep = b"RIFX".to_vec();
        let body = [
            b"Egg!".to_vec(),
            chunk(b"head", &head),
            chunk(b"Utf8", br#"{"ocioConfigurationFile":"ACES 1.2"}"#),
            fold,
        ]
        .concat();
        aep.extend_from_slice(&u32::try_from(body.len()).unwrap().to_be_bytes());
        aep.extend_from_slice(&body);

        let parsed = parse_project(&aep).unwrap();
        assert_eq!(parsed.ae_version.as_deref(), Some("24.5.1"));
        assert_eq!(parsed.ocio_config.as_deref(), Some("ACES 1.2"));
        assert_eq!(parsed.comps.len(), 1);
        assert_eq!(parsed.comps[0].name, "MainComp");
        assert_eq!(parsed.comps[0].width, 1920);
        assert_eq!(parsed.comps[0].height, 1080);
        assert!((parsed.comps[0].fps - 25.0).abs() < 0.01);
        assert_eq!(parsed.comps[0].layers, 2);
        assert_eq!(parsed.footage_count, 1);
        assert_eq!(parsed.footage_refs[0].fullpath, "D:\\Work\\\u{1F680}\\shot01.png");
        assert_eq!(parsed.footage_refs[0].ascendcount_base, 2);
    }

    #[test]
    fn parses_aepx_xml_project() {
        let mut cdta = vec![0u8; 204];
        cdta[140..142].copy_from_slice(&3840u16.to_be_bytes());
        cdta[142..144].copy_from_slice(&2160u16.to_be_bytes());
        cdta[156..158].copy_from_slice(&30u16.to_be_bytes());
        let cdta_hex: String = cdta.iter().map(|b| format!("{b:02x}")).collect();
        let xml = format!(
            r#"<?xml version="1.0" encoding="UTF-8"?>
<AfterEffectsProject>
  <Fold>
    <Item>
      <idta bdata="0004"/>
      <string>Shot4K</string>
      <cdta bdata="{cdta_hex}"/>
      <Layr/>
    </Item>
    <Item>
      <idta bdata="0007"/>
      <alas>{{"fullpath":"D:\\Render\\frame_0001.png","target_is_folder":false}}</alas>
    </Item>
  </Fold>
</AfterEffectsProject>"#
        );
        let parsed = parse_project(xml.as_bytes()).unwrap();
        assert_eq!(parsed.comps.len(), 1);
        assert_eq!(parsed.comps[0].name, "Shot4K");
        assert_eq!((parsed.comps[0].width, parsed.comps[0].height), (3840, 2160));
        assert_eq!(parsed.comps[0].layers, 1);
        assert_eq!(parsed.footage_refs[0].fullpath, r"D:\Render\frame_0001.png");
    }

    #[test]
    fn malformed_huge_chunk_size_does_not_overflow_or_hang() {
        let mut bad = b"RIFX\x00\x00\x00\x10Egg!".to_vec();
        bad.extend_from_slice(b"LIST\xFF\xFF\xFF\xFFFold");
        assert!(parse_aep(&bad).is_some());
        assert!(parse_project(b"not an aep file").is_none());
    }

    #[test]
    fn aepx_ignores_layer_tdsn_names_and_overflow_items() {
        use std::fmt::Write as _;
        let mut xml = String::from(
            r#"<?xml version="1.0" encoding="UTF-8"?><AfterEffectsProject><Fold>
            <Item><idta bdata="0004"/><Layr><tdsn><Utf8>ShouldNotBeCompName</Utf8></tdsn></Layr></Item>
            <Item><idta bdata="0001"/><Fold>"#,
        );
        for _ in 0..(MAX_ITEMS + 5) {
            let _ = write!(xml, r#"<Item><idta bdata="0007"/></Item>"#);
        }
        xml.push_str(r"</Fold></Item></Fold></AfterEffectsProject>");
        let parsed = parse_project(xml.as_bytes()).unwrap();
        assert_eq!(parsed.comps.len(), 1);
        assert_eq!(parsed.comps[0].name, "");
        assert_eq!(parsed.comps[0].layers, 1);
        // Outer folder item must still close properly without being popped early by ignored children.
        assert_eq!(parsed.folder_count, 1);
        assert_eq!(parsed.footage_count, MAX_ITEMS - 2);
    }
}
