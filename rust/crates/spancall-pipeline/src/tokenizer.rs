use std::path::Path;
use tokenizers::Tokenizer;

use crate::sanitize::{CharIndex, SanitizeError};
use crate::template::{Entry, SpanTemplateOutput};

pub struct SpanTokenizer {
    inner: Tokenizer,
}

impl SpanTokenizer {
    pub fn from_file(path: impl AsRef<Path>) -> anyhow::Result<Self> {
        let inner = Tokenizer::from_file(path.as_ref())
            .map_err(|e| anyhow::anyhow!("Failed to load tokenizer.json: {e}"))?;
        Ok(Self { inner })
    }

    pub fn encode_raw(&self, text: &str) -> anyhow::Result<Vec<u32>> {
        let enc = self
            .inner
            .encode(text, false)
            .map_err(|e| anyhow::anyhow!("Tokenizer encode failed: {e}"))?;
        Ok(enc.get_ids().to_vec())
    }

    /// Encode with `add_special_tokens=false` and convert UTF-8 byte offsets
    /// from `tokenizers` into Unicode character offsets matching Python's `AutoTokenizer`.
    pub fn encode_with_char_offsets(
        &self,
        text: &str,
        ci: &CharIndex,
    ) -> Result<(Vec<u32>, Vec<(usize, usize)>), SanitizeError> {
        let enc = self
            .inner
            .encode(text, false)
            .map_err(|e| SanitizeError::new(format!("tokenize_error: {e}")))?;
        let ids = enc.get_ids().to_vec();
        let byte_offsets = enc.get_offsets();
        let mut char_offsets = Vec::with_capacity(byte_offsets.len());
        for &(bs, be) in byte_offsets {
            char_offsets.push(ci.byte_span_to_char(bs, be));
        }
        Ok((ids, char_offsets))
    }

    /// Ports `span_template/template.py::tokenize_legend`.
    ///
    /// Alignment is located with binary search over the (sorted) token offsets
    /// rather than a linear scan per entry, which is what made this
    /// `O(entries × tokens)` on long legends.
    pub fn tokenize_legend<'a>(
        &self,
        output: &'a SpanTemplateOutput,
        max_len: Option<usize>,
    ) -> Result<(Vec<u32>, Vec<Option<&'a Entry>>, Vec<(usize, usize)>), SanitizeError> {
        let (ids, offsets) = self.encode_with_char_offsets(&output.text, &output.char_index)?;
        let per_token =
            align_legend_offsets(&output.text, &output.char_index, &output.entries, &offsets)?;

        if let Some(cap) = max_len {
            if ids.len() > cap {
                return Err(SanitizeError::new(format!(
                    "overflow: {} tokens > L_max={}",
                    ids.len(),
                    cap
                )));
            }
        }

        Ok((ids, per_token, offsets))
    }

    /// Tokenize v4.1 prefix and suffix independently so `prefix_ids` are 100% invariant
    /// across suffix changes and directly reusable with `PrefixKvPool`.
    pub fn tokenize_prefix_causal<'a>(
        &self,
        out: &'a crate::template::PrefixCausalTemplateOutput,
        max_len: Option<usize>,
    ) -> Result<
        (
            Vec<u32>,
            Vec<u32>,
            Vec<u32>,
            Vec<Option<&'a Entry>>,
            Vec<(usize, usize)>,
        ),
        SanitizeError,
    > {
        let p_ci = CharIndex::new(&out.prefix_text);
        let s_ci = CharIndex::new(&out.suffix_text);
        let (p_ids, p_off) = self.encode_with_char_offsets(&out.prefix_text, &p_ci)?;
        let (s_ids, s_off) = self.encode_with_char_offsets(&out.suffix_text, &s_ci)?;

        let mut ids = Vec::with_capacity(p_ids.len() + s_ids.len());
        ids.extend_from_slice(&p_ids);
        ids.extend_from_slice(&s_ids);

        if let Some(cap) = max_len {
            if ids.len() > cap {
                return Err(SanitizeError::new(format!(
                    "overflow: {} tokens > L_max={}",
                    ids.len(),
                    cap
                )));
            }
        }

        let mut offsets = Vec::with_capacity(p_off.len() + s_off.len());
        offsets.extend_from_slice(&p_off);
        for (cs, ce) in s_off {
            offsets.push((cs + out.prefix_char_end, ce + out.prefix_char_end));
        }
        let per_token = align_legend_offsets(
            &out.full.text,
            &out.full.char_index,
            &out.full.entries,
            &offsets,
        )?;
        Ok((p_ids, s_ids, ids, per_token, offsets))
    }
}

/// Aligns parsed legend `entries` onto non-empty token `offsets` via binary search.
///
/// Preserves original token indices even if the tokenizer emits zero-length
/// `(0, 0)` tokens.
pub fn align_legend_offsets<'a>(
    text: &str,
    char_index: &CharIndex,
    entries: &'a [Entry],
    offsets: &[(usize, usize)],
) -> Result<Vec<Option<&'a Entry>>, SanitizeError> {
    let mut per_token: Vec<Option<&'a Entry>> = vec![None; offsets.len()];
    let usable: Vec<(usize, usize, usize)> = offsets
        .iter()
        .enumerate()
        .filter_map(|(i, &(cs, ce))| (ce > cs).then_some((i, cs, ce)))
        .collect();

    for e in entries {
        if e.char_end <= e.char_start {
            continue;
        }
        // Candidate start token: last usable token with `cs <= char_start`.
        let start_idx = usable.partition_point(|&(_, cs, _)| cs <= e.char_start);
        let start_tok = start_idx.checked_sub(1).and_then(|i| {
            let (orig_i, cs, ce) = usable[i];
            if e.char_start < ce
                && (cs == e.char_start
                    || char_index
                        .slice_chars(text, cs, e.char_start)
                        .map(|s| s.chars().all(|c| matches!(c, ' ' | '\t' | '\r' | '\n' | '"' | '=')))
                        .unwrap_or(false))
            {
                Some(orig_i)
            } else {
                None
            }
        });

        // Candidate end token: last usable token with `cs < char_end`.
        let end_idx = usable.partition_point(|&(_, cs, _)| cs < e.char_end);
        let end_tok = end_idx.checked_sub(1).and_then(|i| {
            let (orig_i, _cs, ce) = usable[i];
            if e.char_end <= ce
                && (ce == e.char_end
                    || char_index
                        .slice_chars(text, e.char_end, ce)
                        .map(|s| s.chars().all(|c| matches!(c, ' ' | '\t' | '\r' | '\n' | '"')))
                        .unwrap_or(false))
            {
                Some(orig_i)
            } else {
                None
            }
        });
        let st = start_tok.ok_or_else(|| {
            SanitizeError::new(format!(
                "bad_boundary: entry {}@{}:{} straddles a token",
                e.kind, e.char_start, e.char_end
            ))
        })?;
        let _et = end_tok.ok_or_else(|| {
            SanitizeError::new(format!(
                "bad_boundary: entry {}@{}:{} straddles a token",
                e.kind, e.char_start, e.char_end
            ))
        })?;
        if per_token[st].is_none() || offsets[st].0 == e.char_start {
            per_token[st] = Some(e);
        }
    }

    Ok(per_token)
}
