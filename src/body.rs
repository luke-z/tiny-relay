//! Ultra-fast request `model` extraction and zero-copy rewriting for JSON and
//! multipart requests, plus zero-copy-fast-path line-by-line SSE/JSON response
//! model rewriting.

use std::{
    convert::Infallible,
    ops::Range,
    pin::Pin,
    sync::OnceLock,
    task::{Context, Poll},
};

use bytes::Bytes;
use http_body::{Body, Frame, SizeHint};
use memchr::{memchr2, memmem, memrchr};

pub struct ModelField {
    pub name: String,
    pub span: Range<usize>,
    pub json: bool,
}

/// Zero-copy outbound request body: forwards untouched bytes directly, or
/// splices a replaced model name in 3 zero-copy frames without copying huge
/// multimodal payloads.
pub enum RelayBody {
    Empty,
    Full(Option<Bytes>),
    Splice {
        parts: [Option<Bytes>; 3],
        idx: usize,
        remaining: u64,
    },
}

impl RelayBody {
    #[inline]
    pub fn empty() -> Self {
        Self::Empty
    }

    #[inline]
    pub fn full(bytes: Bytes) -> Self {
        if bytes.is_empty() {
            Self::Empty
        } else {
            Self::Full(Some(bytes))
        }
    }

    #[inline]
    pub fn splice(body: &Bytes, span: Range<usize>, replacement: Bytes) -> Self {
        let prefix = body.slice(..span.start);
        let suffix = body.slice(span.end..);
        let remaining = (prefix.len() + replacement.len() + suffix.len()) as u64;
        Self::Splice {
            parts: [
                (!prefix.is_empty()).then_some(prefix),
                (!replacement.is_empty()).then_some(replacement),
                (!suffix.is_empty()).then_some(suffix),
            ],
            idx: 0,
            remaining,
        }
    }

    #[inline]
    pub fn content_length(&self) -> u64 {
        match self {
            Self::Empty => 0,
            Self::Full(Some(b)) => b.len() as u64,
            Self::Full(None) => 0,
            Self::Splice { remaining, .. } => *remaining,
        }
    }
}

impl Body for RelayBody {
    type Data = Bytes;
    type Error = Infallible;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        _cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        match &mut *self {
            Self::Empty => Poll::Ready(None),
            Self::Full(opt) => Poll::Ready(opt.take().map(|b| Ok(Frame::data(b)))),
            Self::Splice {
                parts,
                idx,
                remaining,
            } => {
                while *idx < 3 {
                    let cur = *idx;
                    *idx += 1;
                    if let Some(chunk) = parts[cur].take() {
                        *remaining = remaining.saturating_sub(chunk.len() as u64);
                        return Poll::Ready(Some(Ok(Frame::data(chunk))));
                    }
                }
                Poll::Ready(None)
            }
        }
    }

    fn is_end_stream(&self) -> bool {
        self.content_length() == 0
    }

    fn size_hint(&self) -> SizeHint {
        SizeHint::with_exact(self.content_length())
    }
}

/// Reads the top-level `model` from a JSON object or multipart form body.
pub fn find_model(content_type: Option<&str>, body: &[u8]) -> Option<ModelField> {
    if body.is_empty() {
        return None;
    }
    match content_type.and_then(multipart_boundary) {
        Some(boundary) => multipart_model(body, boundary),
        None => json_model(body),
    }
}

#[inline]
fn skip_ws(body: &[u8], mut i: usize) -> usize {
    while i < body.len() && body[i].is_ascii_whitespace() {
        i += 1;
    }
    i
}

/// Scans a JSON string starting at the opening `"` using SIMD `memchr2`.
/// Returns `(index_after_closing_quote, had_backslash_escape)`.
#[inline]
fn scan_json_string(body: &[u8], start: usize) -> Option<(usize, bool)> {
    let mut pos = start + 1;
    let mut escaped = false;
    while pos < body.len() {
        let rel = memchr2(b'"', b'\\', &body[pos..])?;
        pos += rel;
        if body[pos] == b'"' {
            return Some((pos + 1, escaped));
        }
        escaped = true;
        pos += 2;
    }
    None
}

/// Skips any single JSON value non-recursively without allocating.
fn skip_json_value(body: &[u8], start: usize) -> Option<usize> {
    match *body.get(start)? {
        b'"' => scan_json_string(body, start).map(|(end, _)| end),
        b'{' | b'[' => {
            let mut depth = 1usize;
            let mut pos = start + 1;
            while pos < body.len() {
                match body[pos] {
                    b'"' => {
                        let (end, _) = scan_json_string(body, pos)?;
                        pos = end;
                    }
                    b'{' | b'[' => {
                        depth += 1;
                        pos += 1;
                    }
                    b'}' | b']' => {
                        depth -= 1;
                        pos += 1;
                        if depth == 0 {
                            return Some(pos);
                        }
                    }
                    _ => pos += 1,
                }
            }
            None
        }
        _ => {
            let mut pos = start;
            while pos < body.len()
                && !matches!(
                    body[pos],
                    b',' | b'}' | b']' | b' ' | b'\t' | b'\r' | b'\n'
                )
            {
                pos += 1;
            }
            (pos > start).then_some(pos)
        }
    }
}

/// Fast top-level JSON `"model"` extractor.
/// Stops immediately once `"model"` is found at object depth 1, never parsing
/// or validating huge `messages` / base64 image payloads.
pub fn json_model(body: &[u8]) -> Option<ModelField> {
    let mut i = skip_ws(body, 0);
    if body.get(i) != Some(&b'{') {
        return None;
    }
    i = skip_ws(body, i + 1);
    if body.get(i) == Some(&b'}') {
        return None;
    }
    loop {
        if body.get(i) != Some(&b'"') {
            return None;
        }
        let key_start = i;
        let (key_end, key_escaped) = scan_json_string(body, i)?;
        let is_model = if !key_escaped {
            &body[key_start + 1..key_end - 1] == b"model"
        } else {
            serde_json::from_slice::<String>(&body[key_start..key_end])
                .ok()
                .is_some_and(|k| k == "model")
        };

        i = skip_ws(body, key_end);
        if body.get(i) != Some(&b':') {
            return None;
        }
        i = skip_ws(body, i + 1);

        if is_model {
            if body.get(i) != Some(&b'"') {
                return None;
            }
            let val_start = i;
            let (val_end, val_escaped) = scan_json_string(body, i)?;
            let name = if !val_escaped {
                std::str::from_utf8(&body[val_start + 1..val_end - 1])
                    .ok()?
                    .to_string()
            } else {
                serde_json::from_slice::<String>(&body[val_start..val_end]).ok()?
            };
            return Some(ModelField {
                name,
                span: val_start..val_end,
                json: true,
            });
        }

        i = skip_json_value(body, i)?;
        i = skip_ws(body, i);
        match body.get(i) {
            Some(&b',') => i = skip_ws(body, i + 1),
            Some(&b'}') => return None,
            _ => return None,
        }
    }
}

fn multipart_boundary(content_type: &str) -> Option<&str> {
    let (mime, params) = content_type.split_once(';')?;
    if !mime.trim().eq_ignore_ascii_case("multipart/form-data") {
        return None;
    }
    params.split(';').find_map(|param| {
        let (key, value) = param.split_once('=')?;
        key.trim()
            .eq_ignore_ascii_case("boundary")
            .then(|| value.trim().trim_matches('"'))
            .filter(|boundary| !boundary.is_empty())
    })
}

fn multipart_model(body: &[u8], boundary: &str) -> Option<ModelField> {
    let delimiter = format!("\r\n--{boundary}");
    let delimiter = delimiter.as_bytes();
    let finder = memmem::Finder::new(delimiter);
    let mut pos = if body.starts_with(&delimiter[2..]) {
        delimiter.len() - 2
    } else {
        finder.find(body)? + delimiter.len()
    };
    loop {
        let rest = &body[pos..];
        if rest.starts_with(b"--") {
            return None;
        }
        let headers_start = pos + memmem::find(rest, b"\r\n")? + 2;
        let (headers, data_start) = if body[headers_start..].starts_with(b"\r\n") {
            (&body[headers_start..headers_start], headers_start + 2)
        } else {
            let end = headers_start + memmem::find(&body[headers_start..], b"\r\n\r\n")?;
            (&body[headers_start..end], end + 4)
        };
        let data_end = data_start + finder.find(&body[data_start..])?;
        if field_name(headers) == Some("model") {
            let name = std::str::from_utf8(&body[data_start..data_end]).ok()?;
            return Some(ModelField {
                name: name.to_string(),
                span: data_start..data_end,
                json: false,
            });
        }
        pos = data_end + delimiter.len();
    }
}

fn field_name(headers: &[u8]) -> Option<&str> {
    let headers = std::str::from_utf8(headers).ok()?;
    headers.split("\r\n").find_map(|line| {
        let (key, value) = line.split_once(':')?;
        if !key.trim().eq_ignore_ascii_case("content-disposition") {
            return None;
        }
        value.split(';').skip(1).find_map(|param| {
            let (key, value) = param.split_once('=')?;
            key.trim()
                .eq_ignore_ascii_case("name")
                .then(|| value.trim().trim_matches('"'))
        })
    })
}

/// A body line longer than this is rewritten and sent without waiting for `\n`.
const MAX_PENDING: usize = 8 * 1024 * 1024;

fn model_key_finder() -> &'static memmem::Finder<'static> {
    static FINDER: OnceLock<memmem::Finder<'static>> = OnceLock::new();
    FINDER.get_or_init(|| memmem::Finder::new(b"\"model\""))
}

/// Replaces `"model": "<upstream>"` with `"<alias>"` wherever it appears as a
/// JSON object key in a JSON response or SSE event stream.
/// Operates line-by-line with a zero-copy fast path when a chunk needs no edit.
pub struct ModelRewriter {
    from: Bytes,
    to: Bytes,
    pending: Vec<u8>,
    last: u8,
}

impl ModelRewriter {
    #[inline]
    pub fn new(from_json: Bytes, to_json: Bytes) -> Self {
        Self {
            from: from_json,
            to: to_json,
            pending: Vec::new(),
            last: b'\n',
        }
    }

    pub fn push(&mut self, chunk: Bytes) -> Option<Bytes> {
        let cut = match memrchr(b'\n', &chunk) {
            Some(index) => index + 1,
            None if self.pending.len() + chunk.len() > MAX_PENDING => chunk.len(),
            None => {
                self.pending.extend_from_slice(&chunk);
                return None;
            }
        };
        if self.pending.is_empty() {
            let ready = if cut == chunk.len() {
                chunk
            } else {
                self.pending.extend_from_slice(&chunk[cut..]);
                chunk.slice(..cut)
            };
            return Some(self.rewrite(ready));
        }
        let mut ready = std::mem::take(&mut self.pending);
        ready.extend_from_slice(&chunk[..cut]);
        self.pending.extend_from_slice(&chunk[cut..]);
        Some(self.rewrite(Bytes::from(ready)))
    }

    pub fn finish(&mut self) -> Option<Bytes> {
        let rest = std::mem::take(&mut self.pending);
        (!rest.is_empty()).then(|| self.rewrite(Bytes::from(rest)))
    }

    fn rewrite(&mut self, text: Bytes) -> Bytes {
        let finder = model_key_finder();
        let bytes = text.as_ref();
        let mut out: Option<Vec<u8>> = None;
        let mut copied = 0;

        for pos in finder.find_iter(bytes) {
            if pos < copied {
                continue;
            }
            let before = bytes[..pos]
                .iter()
                .rev()
                .find(|b| !b.is_ascii_whitespace())
                .copied()
                .unwrap_or(self.last);
            if !matches!(before, b'{' | b',') {
                continue;
            }
            let colon = skip_ws(bytes, pos + 7);
            if bytes.get(colon) != Some(&b':') {
                continue;
            }
            let value = skip_ws(bytes, colon + 1);
            if !bytes[value..].starts_with(&self.from) {
                continue;
            }
            let buffer = out.get_or_insert_with(|| Vec::with_capacity(bytes.len() + 32));
            buffer.extend_from_slice(&bytes[copied..value]);
            buffer.extend_from_slice(&self.to);
            copied = value + self.from.len();
        }

        if let Some(&byte) = bytes.iter().rev().find(|b| !b.is_ascii_whitespace()) {
            self.last = byte;
        }

        match out {
            None => text, // Zero-copy!
            Some(mut buffer) => {
                buffer.extend_from_slice(&bytes[copied..]);
                Bytes::from(buffer)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use http_body_util::BodyExt;

    #[test]
    fn json_model_first_and_last_and_ignores_nested() {
        let a = br#"{"model":"qwen4","messages":[{"role":"user","content":"hi"}]}"#;
        let fa = find_model(Some("application/json"), a).unwrap();
        assert_eq!(fa.name, "qwen4");
        assert_eq!(&a[fa.span], br#""qwen4""#);

        let b = br#"{"messages":[{"role":"user","content":"\"model\":\"evil\""},{"model":"nested"}],"temperature":0.7,"model":"real/model-1.5"}"#;
        let fb = find_model(Some("application/json"), b).unwrap();
        assert_eq!(fb.name, "real/model-1.5");
        assert_eq!(&b[fb.span], br#""real/model-1.5""#);

        let c = br#"[{"model":"in-array"}]"#;
        assert!(find_model(Some("application/json"), c).is_none());

        let d = br#"{"model":"escaped\/name\"ok"}"#;
        let fd = find_model(Some("application/json"), d).unwrap();
        assert_eq!(fd.name, "escaped/name\"ok");
    }

    #[test]
    fn json_model_handles_large_base64_payload_fast() {
        let mut buf = Vec::with_capacity(5 * 1024 * 1024);
        buf.extend_from_slice(br#"{"messages":[{"role":"user","content":"data:image/png;base64,"#);
        buf.resize(buf.len() + 4 * 1024 * 1024, b'A');
        buf.extend_from_slice(br#""}],"model":"primitive-ai/Qwen4-35B-A3B-NVFP4"}"#);
        let field = find_model(Some("application/json"), &buf).unwrap();
        assert_eq!(field.name, "primitive-ai/Qwen4-35B-A3B-NVFP4");
    }

    #[tokio::test]
    async fn splice_body_replaces_model_zero_copy() {
        let raw = Bytes::from_static(br#"{"model":"qwen4","stream":true}"#);
        let field = find_model(Some("application/json"), &raw).unwrap();
        let body = RelayBody::splice(
            &raw,
            field.span,
            Bytes::from_static(br#""primitive-ai/Qwen4-35B-A3B-NVFP4""#),
        );
        let expected_len = body.content_length();
        let collected = body.collect().await.unwrap().to_bytes();
        assert_eq!(collected.len() as u64, expected_len);
        assert_eq!(
            collected.as_ref(),
            br#"{"model":"primitive-ai/Qwen4-35B-A3B-NVFP4","stream":true}"#
        );
    }

    #[test]
    fn multipart_model_extraction() {
        let payload = concat!(
            "--bound\r\n",
            "Content-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n",
            "Content-Type: audio/wav\r\n\r\n",
            "RIFFDATA\r\n",
            "--bound\r\n",
            "Content-Disposition: form-data; name=\"model\"\r\n\r\n",
            "whisper-alias\r\n",
            "--bound--\r\n"
        );
        let field = find_model(
            Some("multipart/form-data; boundary=bound"),
            payload.as_bytes(),
        )
        .unwrap();
        assert_eq!(field.name, "whisper-alias");
        assert!(!field.json);
    }

    #[test]
    fn rewriter_handles_sse_and_chunk_splits() {
        let mut rw = ModelRewriter::new(
            Bytes::from_static(br#""upstream/model""#),
            Bytes::from_static(br#""qwen4""#),
        );
        let c1 = rw.push(Bytes::from_static(b"data: {\"id\":\"1\",\"model\":"));
        assert!(c1.is_none());
        let c2 = rw
            .push(Bytes::from_static(b"\"upstream/model\",\"text\":\"model: \\\"upstream/model\\\"\"}\n\n"))
            .unwrap();
        assert_eq!(
            c2.as_ref(),
            b"data: {\"id\":\"1\",\"model\":\"qwen4\",\"text\":\"model: \\\"upstream/model\\\"\"}\n\n"
        );
        // Zero-copy passthrough chunk when no match:
        let orig = Bytes::from_static(b"data: [DONE]\n\n");
        let ptr = orig.as_ptr();
        let out = rw.push(orig).unwrap();
        assert_eq!(out.as_ptr(), ptr);
    }
}
