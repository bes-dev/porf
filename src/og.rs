//! Pure-Rust 1200x630 PNG OpenGraph social card generator (zero extra dependencies).
//!
//! Renders crisp editorial broadsheet social preview cards (`og:image` / `twitter:image`)
//! with ASCII + Cyrillic bitmap typography, geometric accent motif, and RFC 1951
//! fixed-Huffman zlib compression (~15–35 KB per card).

use crate::digest;

const W: usize = 1200;
const H: usize = 630;

struct Canvas {
    px: Vec<u8>,
}

impl Canvas {
    fn new(bg: [u8; 3]) -> Self {
        let mut px = vec![0u8; W * H * 3];
        for chunk in px.as_chunks_mut::<3>().0 {
            *chunk = bg;
        }
        Self { px }
    }

    #[inline]
    fn set(&mut self, x: i32, y: i32, c: [u8; 3]) {
        if x < 0 || y < 0 || x as usize >= W || y as usize >= H {
            return;
        }
        let i = (y as usize * W + x as usize) * 3;
        self.px[i] = c[0];
        self.px[i + 1] = c[1];
        self.px[i + 2] = c[2];
    }

    fn rect(&mut self, x: i32, y: i32, w: i32, h: i32, c: [u8; 3]) {
        let x0 = x.max(0) as usize;
        let y0 = y.max(0) as usize;
        let x1 = (x + w).min(W as i32).max(0) as usize;
        let y1 = (y + h).min(H as i32).max(0) as usize;
        for row in y0..y1 {
            let base = row * W * 3;
            for col in x0..x1 {
                let i = base + col * 3;
                self.px[i] = c[0];
                self.px[i + 1] = c[1];
                self.px[i + 2] = c[2];
            }
        }
    }

    fn circle(&mut self, cx: i32, cy: i32, r: i32, c: [u8; 3]) {
        let r2 = (r as i64) * (r as i64);
        for dy in -r..=r {
            let y = cy + dy;
            if y < 0 || y as usize >= H {
                continue;
            }
            let dx_max = ((r2 - (dy as i64) * (dy as i64)) as f64).sqrt() as i32;
            let x0 = (cx - dx_max).max(0) as usize;
            let x1 = (cx + dx_max + 1).min(W as i32).max(0) as usize;
            let base = y as usize * W * 3;
            for x in x0..x1 {
                let i = base + x * 3;
                self.px[i] = c[0];
                self.px[i + 1] = c[1];
                self.px[i + 2] = c[2];
            }
        }
    }

    fn draw_char(&mut self, ch: char, x: i32, y: i32, scale: i32, c: [u8; 3]) {
        let rows = glyph(ch);
        for (ry, &bits) in rows.iter().enumerate() {
            for rx in 0..5 {
                if (bits >> (4 - rx)) & 1 == 1 {
                    self.rect(x + rx * scale, y + ry as i32 * scale, scale, scale, c);
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_text_wrapped(
        &mut self,
        text: &str,
        x: i32,
        mut y: i32,
        max_w: i32,
        scale: i32,
        max_lines: usize,
        c: [u8; 3],
    ) -> i32 {
        let adv = 6 * scale;
        let line_h = 9 * scale;
        let max_chars = ((max_w / adv).max(8)) as usize;
        let mut lines: Vec<String> = Vec::new();
        let mut cur = String::new();
        for word in text.split_whitespace() {
            let wlen = word.chars().count();
            let clen = cur.chars().count();
            if clen == 0 {
                cur.push_str(word);
            } else if clen + 1 + wlen <= max_chars {
                cur.push(' ');
                cur.push_str(word);
            } else {
                lines.push(std::mem::take(&mut cur));
                cur.push_str(word);
                if lines.len() >= max_lines {
                    break;
                }
            }
        }
        if !cur.is_empty() && lines.len() < max_lines {
            lines.push(cur);
        }
        if lines.len() == max_lines
            && let Some(last) = lines.last_mut()
            && last.chars().count() > max_chars
        {
            *last = format!(
                "{}...",
                last.chars()
                    .take(max_chars.saturating_sub(3))
                    .collect::<String>()
            );
        }
        for line in lines {
            let mut cx = x;
            for ch in line.chars() {
                self.draw_char(ch, cx, y, scale, c);
                cx += adv;
            }
            y += line_h;
        }
        y
    }
}

/// Compact 5x7 bitmap glyphs for uppercase/lowercase Latin, Cyrillic, digits, and editorial punctuation.
fn glyph(ch: char) -> [u8; 7] {
    let up = match ch {
        'a'..='z' => ch.to_ascii_uppercase(),
        'а'..='я' => char::from_u32(ch as u32 - 32).unwrap_or(ch),
        'ё' => 'Ё',
        other => other,
    };
    match up {
        'A' | 'А' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' | 'В' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' | 'С' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C],
        'E' | 'Е' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'Ё' => [0x0A, 0x1F, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        'H' | 'Н' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'J' => [0x07, 0x02, 0x02, 0x02, 0x12, 0x12, 0x0C],
        'K' | 'К' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'M' | 'М' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        'O' | 'О' | '0' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' | 'Р' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' | 'Т' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x0A, 0x0A, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11],
        'X' | 'Х' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
        'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
        // Cyrillic-specific letters
        'Б' => [0x1F, 0x10, 0x10, 0x1E, 0x11, 0x11, 0x1E],
        'Г' => [0x1F, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10],
        'Д' => [0x06, 0x0A, 0x0A, 0x0A, 0x0A, 0x1F, 0x11],
        'Ж' => [0x15, 0x15, 0x0E, 0x04, 0x0E, 0x15, 0x15],
        'З' => [0x0E, 0x11, 0x01, 0x06, 0x01, 0x11, 0x0E],
        'И' => [0x11, 0x11, 0x13, 0x15, 0x19, 0x11, 0x11],
        'Й' => [0x0A, 0x11, 0x13, 0x15, 0x19, 0x11, 0x11],
        'Л' => [0x07, 0x09, 0x09, 0x09, 0x09, 0x09, 0x11],
        'П' => [0x1F, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11],
        'У' => [0x11, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        'Ф' => [0x04, 0x0E, 0x15, 0x15, 0x15, 0x0E, 0x04],
        'Ц' => [0x12, 0x12, 0x12, 0x12, 0x12, 0x1F, 0x01],
        'Ч' => [0x11, 0x11, 0x11, 0x0F, 0x01, 0x01, 0x01],
        'Ш' => [0x15, 0x15, 0x15, 0x15, 0x15, 0x15, 0x1F],
        'Щ' => [0x15, 0x15, 0x15, 0x15, 0x15, 0x1F, 0x01],
        'Ъ' => [0x18, 0x08, 0x08, 0x0E, 0x09, 0x09, 0x0E],
        'Ы' => [0x11, 0x11, 0x11, 0x1D, 0x15, 0x15, 0x1D],
        'Ь' => [0x10, 0x10, 0x10, 0x1E, 0x11, 0x11, 0x1E],
        'Э' => [0x0E, 0x11, 0x01, 0x07, 0x01, 0x11, 0x0E],
        'Ю' => [0x16, 0x19, 0x19, 0x1D, 0x19, 0x19, 0x16],
        'Я' => [0x0F, 0x11, 0x11, 0x0F, 0x05, 0x09, 0x11],
        // Digits
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1F],
        '3' => [0x1E, 0x01, 0x01, 0x0E, 0x01, 0x01, 0x1E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        // Punctuation
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C],
        ',' => [0x00, 0x00, 0x00, 0x00, 0x04, 0x04, 0x08],
        ':' => [0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x0C, 0x00],
        ';' => [0x00, 0x04, 0x04, 0x00, 0x04, 0x04, 0x08],
        '!' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04],
        '?' => [0x0E, 0x11, 0x01, 0x06, 0x04, 0x00, 0x04],
        '-' | '—' | '–' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        '/' => [0x01, 0x02, 0x02, 0x04, 0x08, 0x08, 0x10],
        '·' => [0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00],
        '(' => [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02],
        ')' => [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08],
        '«' => [0x00, 0x05, 0x0A, 0x14, 0x0A, 0x05, 0x00],
        '»' => [0x00, 0x14, 0x0A, 0x05, 0x0A, 0x14, 0x00],
        '"' | '“' | '”' => [0x0A, 0x0A, 0x0A, 0x00, 0x00, 0x00, 0x00],
        '\'' | '’' => [0x04, 0x04, 0x08, 0x00, 0x00, 0x00, 0x00],
        '№' | '#' => [0x0A, 0x1F, 0x0A, 0x0A, 0x1F, 0x0A, 0x00],
        '%' => [0x19, 0x19, 0x02, 0x04, 0x08, 0x13, 0x13],
        '+' => [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00],
        '&' => [0x0C, 0x12, 0x14, 0x08, 0x15, 0x12, 0x0D],
        '$' => [0x04, 0x0F, 0x14, 0x0E, 0x05, 0x1E, 0x04],
        '€' => [0x06, 0x09, 0x1E, 0x08, 0x1E, 0x09, 0x06],
        '₽' => [0x1E, 0x11, 0x1E, 0x10, 0x1C, 0x10, 0x10],
        _ => [0x00; 7],
    }
}

/// Renders a 1200x630 PNG social card with editorial broadsheet styling.
pub fn render_card_png(
    brand: &str,
    kicker: &str,
    title: &str,
    subtitle: &str,
    seed_key: &str,
) -> Vec<u8> {
    let seed = usize::from_str_radix(&digest(seed_key)[..4], 16).unwrap_or(0);
    let bg = [0xFB, 0xFA, 0xF7]; // #fbfaf7 ivory broadsheet
    let ink = [0x14, 0x14, 0x18]; // #141418
    let muted = [0x68, 0x67, 0x75]; // #686775
    let line = [0xE3, 0xE0, 0xD6]; // #e3e0d6
    let palettes = [
        ([0x4C, 0x2F, 0xC9], [0xA7, 0x9A, 0xFF], [0xFF, 0x62, 0x39]),
        ([0x15, 0x73, 0x47], [0x78, 0xD4, 0xCE], [0xE8, 0xFC, 0x9B]),
        ([0x8C, 0x3D, 0x19], [0xFF, 0xA3, 0x6A], [0xFF, 0xE3, 0x91]),
        ([0x57, 0x16, 0x37], [0xFF, 0xC4, 0xD8], [0xFF, 0x57, 0x36]),
    ];
    let (accent, art_bg, sun) = palettes[seed % palettes.len()];

    let mut c = Canvas::new(bg);
    // Top editorial double rule
    c.rect(0, 0, W as i32, 14, ink);
    c.rect(0, 14, W as i32, 5, accent);

    // Right geometric editorial panel (x = 840..1200)
    c.rect(860, 19, 340, H as i32 - 19, art_bg);
    c.circle(1030 + (seed % 45) as i32 - 22, 220, 105, sun);
    for i in 0..22 {
        let y = 310 + i * 14;
        for x in 860..1200 {
            let phase = ((x - 860) as f64 / 340.0) * std::f64::consts::PI * 2.0 + i as f64 * 0.22;
            let wy = y + (phase.sin() * 22.0) as i32;
            c.set(x, wy, ink);
            c.set(x, wy + 1, ink);
        }
    }

    // Left editorial typography column (x = 68..810)
    c.rect(68, 64, 8, 42, accent);
    c.draw_text_wrapped(brand, 92, 68, 420, 5, 1, ink);
    c.rect(68, 126, 740, 2, line);

    if !kicker.trim().is_empty() {
        c.draw_text_wrapped(kicker, 68, 152, 740, 3, 1, accent);
    }

    let after_title = c.draw_text_wrapped(title, 68, 206, 745, 5, 4, ink);
    if !subtitle.trim().is_empty() && after_title < 495 {
        c.draw_text_wrapped(subtitle, 68, after_title + 22, 740, 3, 3, muted);
    }

    // Bottom rule + colophon (dynamic publication tagline)
    c.rect(68, 558, 740, 2, line);
    let tagline = crate::profile::get().tagline.join(" ");
    let colophon = if tagline.trim().is_empty() {
        brand.to_owned()
    } else {
        format!("{brand} · {tagline}")
    };
    c.draw_text_wrapped(&colophon, 68, 578, 740, 2, 1, muted);

    encode_png_rgb(W as u32, H as u32, &c.px)
}

fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= u32::from(b);
        for _ in 0..8 {
            if crc & 1 != 0 {
                crc = (crc >> 1) ^ 0xEDB8_8320;
            } else {
                crc >>= 1;
            }
        }
    }
    !crc
}

fn adler32(data: &[u8]) -> u32 {
    const MOD: u32 = 65521;
    let mut a = 1u32;
    let mut b = 0u32;
    for &x in data {
        a = (a + u32::from(x)) % MOD;
        b = (b + a) % MOD;
    }
    (b << 16) | a
}

struct BitWriter {
    buf: Vec<u8>,
    cur: u32,
    nbits: u8,
}

impl BitWriter {
    fn new() -> Self {
        Self {
            buf: Vec::with_capacity(32_768),
            cur: 0,
            nbits: 0,
        }
    }
    #[inline]
    fn put_lsb(&mut self, val: u32, n: u8) {
        self.cur |= val << self.nbits;
        self.nbits += n;
        while self.nbits >= 8 {
            self.buf.push((self.cur & 0xFF) as u8);
            self.cur >>= 8;
            self.nbits -= 8;
        }
    }
    #[inline]
    fn put_msb(&mut self, val: u32, n: u8) {
        let mut rev = 0u32;
        for i in 0..n {
            rev = (rev << 1) | ((val >> i) & 1);
        }
        self.put_lsb(rev, n);
    }
    #[inline]
    fn put_lit(&mut self, sym: u16) {
        match sym {
            0..=143 => self.put_msb(u32::from(sym) + 0x30, 8),
            144..=255 => self.put_msb(u32::from(sym) - 144 + 0x190, 9),
            256..=279 => self.put_msb(u32::from(sym) - 256, 7),
            280..=287 => self.put_msb(u32::from(sym) - 280 + 0xC0, 8),
            _ => {}
        }
    }
    fn finish(mut self) -> Vec<u8> {
        if self.nbits > 0 {
            self.buf.push((self.cur & 0xFF) as u8);
        }
        self.buf
    }
}

/// Minimal RFC 1951 fixed-Huffman zlib compressor optimized for horizontal pixel runs
/// (compresses editorial cards ~50x with zero external dependencies).
fn zlib_compress(raw: &[u8]) -> Vec<u8> {
    const LEN_BASE: [usize; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
        131, 163, 195, 227, 258,
    ];
    const LEN_EXTRA: [u8; 29] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ];

    let mut bw = BitWriter::new();
    // Zlib header: CMF=0x78 (deflate, 32K window), FLG=0x01 (check bits)
    bw.buf.push(0x78);
    bw.buf.push(0x01);
    // Final block (BFINAL=1), Fixed Huffman (BTYPE=01)
    bw.put_lsb(1, 1);
    bw.put_lsb(1, 2);

    let mut i = 0usize;
    let n = raw.len();
    while i < n {
        // Check distance-1 run (e.g. PNG Sub-filtered 0x00 spans) or distance-3 RGB pixel run.
        let mut best_len = 0usize;
        let mut best_dist_code = 0u32;
        if i >= 1 {
            let mut l = 0usize;
            while l < 258 && i + l < n && raw[i + l] == raw[i + l - 1] {
                l += 1;
            }
            if l >= 3 {
                best_len = l;
                best_dist_code = 0; // dist = 1
            }
        }
        if best_len < 12 && i >= 3 {
            let mut l = 0usize;
            while l < 258 && i + l < n && raw[i + l] == raw[i + l - 3] {
                l += 1;
            }
            if l > best_len && l >= 3 {
                best_len = l;
                best_dist_code = 2; // dist = 3
            }
        }
        if best_len >= 3 {
            let mut code_idx = 28usize;
            for k in 0..28 {
                if best_len < LEN_BASE[k + 1] {
                    code_idx = k;
                    break;
                }
            }
            bw.put_lit(257 + code_idx as u16);
            if LEN_EXTRA[code_idx] > 0 {
                bw.put_lsb((best_len - LEN_BASE[code_idx]) as u32, LEN_EXTRA[code_idx]);
            }
            bw.put_msb(best_dist_code, 5);
            i += best_len;
        } else {
            bw.put_lit(u16::from(raw[i]));
            i += 1;
        }
    }
    bw.put_lit(256); // End of block
    let mut out = bw.finish();
    out.extend_from_slice(&adler32(raw).to_be_bytes());
    out
}

fn push_chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    let start = out.len();
    out.extend_from_slice(kind);
    out.extend_from_slice(data);
    let crc = crc32(&out[start..]);
    out.extend_from_slice(&crc.to_be_bytes());
}

fn encode_png_rgb(w: u32, h: u32, rgb: &[u8]) -> Vec<u8> {
    let stride = w as usize * 3;
    let mut filtered = Vec::with_capacity(h as usize * (stride + 1));
    for y in 0..h as usize {
        filtered.push(1); // Filter type 1 (Sub): flat color runs become 0x00!
        let row = &rgb[y * stride..(y + 1) * stride];
        for x in 0..stride {
            let left = if x >= 3 { row[x - 3] } else { 0 };
            filtered.push(row[x].wrapping_sub(left));
        }
    }
    let idat = zlib_compress(&filtered);
    let mut png = Vec::with_capacity(idat.len() + 128);
    png.extend_from_slice(b"\x89PNG\r\n\x1a\n");
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&w.to_be_bytes());
    ihdr.extend_from_slice(&h.to_be_bytes());
    ihdr.push(8); // bit depth
    ihdr.push(2); // color type: RGB
    ihdr.push(0); // compression
    ihdr.push(0); // filter
    ihdr.push(0); // interlace
    push_chunk(&mut png, b"IHDR", &ihdr);
    push_chunk(&mut png, b"IDAT", &idat);
    push_chunk(&mut png, b"IEND", &[]);
    png
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_valid_compact_png_with_cyrillic() {
        let png = render_card_png(
            "PORF",
            "Агенты и харнесс",
            "Как устроены агентные редакционные конвейеры в 2026 году",
            "Разбор первоисточников и архитектуры Dark Factory",
            "test-seed",
        );
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
        assert_eq!(&png[12..16], b"IHDR");
        let w = u32::from_be_bytes(png[16..20].try_into().unwrap());
        let h = u32::from_be_bytes(png[20..24].try_into().unwrap());
        assert_eq!((w, h), (1200, 630));
        // Should compress well under 150 KB (raw 1200x630x3 is ~2.26 MB).
        assert!(
            png.len() < 150_000,
            "PNG unexpectedly large: {} bytes",
            png.len()
        );
    }
}
