use regex::Regex;
use std::sync::OnceLock;
use thiserror::Error;
use unicode_normalization::UnicodeNormalization;

/// All 15 atomic marker tokens (`span_template/sanitize.py::SPECIAL_MARKER_TOKENS`).
pub const SPECIAL_MARKER_TOKENS: &[&str] = &[
    "<|cls|>",
    "<|sep|>",
    "<|eos|>",
    "<|tool|>",
    "<|param|>",
    "<|none|>",
    "<|null|>",
    "<|unresolved|>",
    "<|bar|>",
    "<|eq|>",
    "<|q|>",
    "<|ctx_meta|>",
    "<|ctx_time|>",
    "<|ctx_enum|>",
    "<|ctx_recent|>",
];

#[derive(Debug, Error)]
#[error("sanitize abstain: {reason}")]
pub struct SanitizeError {
    pub reason: String,
}

impl SanitizeError {
    pub fn new(reason: impl Into<String>) -> Self {
        Self {
            reason: reason.into(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct SanitizeResult {
    pub orig: String,
    pub norm: String,
    /// `norm2orig[char_idx]` -> original Unicode char index in `orig`.
    pub norm2orig: Vec<usize>,
}

/// Fast UTF-8 byte <-> Unicode char index converter for a string.
#[derive(Debug, Clone)]
pub struct CharIndex {
    /// Byte offset of each char index `0..=char_len`.
    pub char_to_byte: Vec<usize>,
    /// Char index for each byte offset `0..=byte_len` (rounded down on interior bytes).
    pub byte_to_char: Vec<usize>,
}

impl CharIndex {
    pub fn new(s: &str) -> Self {
        let mut char_to_byte = Vec::with_capacity(s.chars().count() + 1);
        let mut byte_to_char = vec![0usize; s.len() + 1];
        for (c_idx, (b_idx, ch)) in s.char_indices().enumerate() {
            char_to_byte.push(b_idx);
            let next_b = b_idx + ch.len_utf8();
            for item in &mut byte_to_char[b_idx..next_b] {
                *item = c_idx;
            }
        }
        let total_chars = char_to_byte.len();
        char_to_byte.push(s.len());
        byte_to_char[s.len()] = total_chars;
        Self {
            char_to_byte,
            byte_to_char,
        }
    }

    pub fn char_len(&self) -> usize {
        self.char_to_byte.len().saturating_sub(1)
    }

    pub fn slice_chars<'a>(&self, s: &'a str, cs: usize, ce: usize) -> Option<&'a str> {
        let len = self.char_len();
        if cs > ce || ce > len {
            return None;
        }
        let bs = self.char_to_byte[cs];
        let be = self.char_to_byte[ce];
        s.get(bs..be)
    }

    pub fn byte_span_to_char(&self, bs: usize, be: usize) -> (usize, usize) {
        let cs = self.byte_to_char.get(bs).copied().unwrap_or(self.char_len());
        let ce = self.byte_to_char.get(be).copied().unwrap_or(self.char_len());
        (cs, ce)
    }
}

fn marker_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        let names = "CLS|SEP|EOS|TOOL|PARAM|NONE|NULL|UNRESOLVED|BAR|EQ|Q|CTX_[A-Z]+";
        Regex::new(&format!(r"(?i)(?:<\|({names})\||\[({names})\])")
            .replace(r"\||", r"\|>|"))
            .expect("valid marker regex")
    })
}

fn is_disallowed_control(ch: char) -> bool {
    let code = ch as u32;
    matches!(
        code,
        0x0000..=0x0008
            | 0x000B..=0x000C
            | 0x000E..=0x001F
            | 0x007F..=0x009F
            | 0x200B..=0x200F
            | 0x202A..=0x202E
            | 0x2060
            | 0xFEFF
    )
}

fn is_ws(ch: char) -> bool {
    matches!(ch, ' ' | '\t' | '\n' | '\r' | '\x0C' | '\x0B')
}

pub fn has_reserved_marker(text: &str) -> bool {
    let nfkc: String = text.nfkc().collect();
    marker_regex().is_match(&nfkc)
}

pub fn check_recent_value(value: &str) -> Option<&'static str> {
    if has_reserved_marker(value) {
        Some("marker_injection")
    } else {
        None
    }
}

/// P0/P1 utterance sanitization mirroring `span_template/sanitize.py::sanitize_utterance`.
pub fn sanitize_utterance(text: &str) -> Result<SanitizeResult, SanitizeError> {
    if has_reserved_marker(text) {
        return Err(SanitizeError::new("marker_injection"));
    }

    let cleaned: Vec<char> = text
        .chars()
        .map(|ch| if is_disallowed_control(ch) { ' ' } else { ch })
        .collect();

    let n = cleaned.len();
    let mut out = String::with_capacity(text.len());
    let mut mapping: Vec<usize> = Vec::with_capacity(n);
    let mut i = 0usize;
    while i < n {
        if is_ws(cleaned[i]) {
            let mut j = i;
            while j < n && is_ws(cleaned[j]) {
                j += 1;
            }
            if i == 0 || j == n {
                i = j;
                continue;
            }
            out.push(' ');
            mapping.push(i);
            i = j;
        } else {
            out.push(cleaned[i]);
            mapping.push(i);
            i += 1;
        }
    }

    if out.trim().is_empty() {
        return Err(SanitizeError::new("empty"));
    }

    Ok(SanitizeResult {
        orig: text.to_string(),
        norm: out,
        norm2orig: mapping,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sanitize_collapse_and_norm2orig() {
        let r = sanitize_utterance("  Book   Hanoi\tto   Da Nang  ").unwrap();
        assert_eq!(r.norm, "Book Hanoi to Da Nang");
        let chars_orig: Vec<char> = r.orig.chars().collect();
        let chars_norm: Vec<char> = r.norm.chars().collect();
        assert_eq!(chars_orig[r.norm2orig[0]], 'B');
        assert_eq!(chars_orig[r.norm2orig[chars_norm.len() - 1]], 'g');
    }

    #[test]
    fn test_marker_rejection() {
        let err = sanitize_utterance("hello <|sep|> world").unwrap_err();
        assert_eq!(err.reason, "marker_injection");
        let fullwidth = sanitize_utterance("hello ＜｜ｓｅｐ｜＞ world").unwrap_err();
        assert_eq!(fullwidth.reason, "marker_injection");
    }

    #[test]
    fn test_char_index_utf8() {
        let s = "Hà Nội 2026";
        let ci = CharIndex::new(s);
        assert_eq!(ci.slice_chars(s, 0, 6), Some("Hà Nội"));
    }
}
