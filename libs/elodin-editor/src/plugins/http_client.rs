//! HTTP helpers: blocking reqwest on native, `fetch` on wasm.

pub async fn get_text(url: &str) -> Result<String, String> {
    let bytes = get_bytes(url).await?;
    String::from_utf8(bytes).map_err(|err| format!("{url}: {err}"))
}

pub async fn get_bytes(url: &str) -> Result<Vec<u8>, String> {
    let (status, body) = request("GET", url, None).await?;
    if !(200..300).contains(&status) {
        return Err(format!("{url}: HTTP {status}"));
    }
    Ok(body)
}

/// Bytes from one `Range` request.
///
/// `partial` is false when the server ignored the range and returned the whole
/// body. `total` is the file length from `Content-Range`, or the body length
/// of a full response.
pub struct RangedBytes {
    pub bytes: Vec<u8>,
    pub total: u64,
    pub partial: bool,
}

/// `Range: bytes=start-end`, end inclusive.
pub async fn get_range(url: &str, start: u64, end_inclusive: u64) -> Result<RangedBytes, String> {
    let header = format!("bytes={start}-{end_inclusive}");
    let (status, content_range, body) = request_range(url, &header).await?;
    if status == 200 {
        return Ok(RangedBytes {
            total: body.len() as u64,
            bytes: body,
            partial: false,
        });
    }
    if status != 206 {
        return Err(format!("{url}: HTTP {status}"));
    }
    let (_, _, total) = content_range
        .as_deref()
        .and_then(parse_content_range)
        .ok_or_else(|| format!("{url}: ranged response has no Content-Range"))?;
    let total = total.ok_or_else(|| format!("{url}: Content-Range has no length"))?;
    Ok(RangedBytes {
        bytes: body,
        total,
        partial: true,
    })
}

/// `bytes START-END/TOTAL` or `bytes START-END/*`.
pub fn parse_content_range(value: &str) -> Option<(u64, u64, Option<u64>)> {
    let rest = value.trim().strip_prefix("bytes ")?;
    let (span, total) = rest.split_once('/')?;
    let (start, end) = span.split_once('-')?;
    let total = if total == "*" {
        None
    } else {
        Some(total.parse().ok()?)
    };
    Some((start.parse().ok()?, end.parse().ok()?, total))
}

pub async fn put_bytes(url: &str, bytes: Vec<u8>) -> Result<(), String> {
    let (status, _) = request("PUT", url, Some(bytes)).await?;
    if !(200..300).contains(&status) {
        return Err(format!("{url}: HTTP {status}"));
    }
    Ok(())
}

#[cfg(not(target_family = "wasm"))]
async fn request(method: &str, url: &str, body: Option<Vec<u8>>) -> Result<(u16, Vec<u8>), String> {
    let timeout = if method == "PUT" {
        std::time::Duration::from_secs(30)
    } else {
        std::time::Duration::from_secs(5)
    };
    let client = reqwest::blocking::Client::builder()
        .timeout(timeout)
        .build()
        .map_err(|err| format!("{url}: {err}"))?;
    let mut builder = match method {
        "PUT" => client.put(url),
        _ => client.get(url),
    };
    if let Some(body) = body {
        builder = builder.body(body);
    }
    let response = builder.send().map_err(|err| format!("{url}: {err}"))?;
    let status = response.status().as_u16();
    let bytes = response.bytes().map_err(|err| format!("{url}: {err}"))?;
    Ok((status, bytes.to_vec()))
}

#[cfg(not(target_family = "wasm"))]
async fn request_range(url: &str, range: &str) -> Result<(u16, Option<String>, Vec<u8>), String> {
    let client = reqwest::blocking::Client::builder()
        .timeout(std::time::Duration::from_secs(30))
        .build()
        .map_err(|err| format!("{url}: {err}"))?;
    let response = client
        .get(url)
        .header(reqwest::header::RANGE, range)
        .send()
        .map_err(|err| format!("{url}: {err}"))?;
    let status = response.status().as_u16();
    let content_range = response
        .headers()
        .get(reqwest::header::CONTENT_RANGE)
        .and_then(|value| value.to_str().ok())
        .map(str::to_owned);
    let bytes = response.bytes().map_err(|err| format!("{url}: {err}"))?;
    Ok((status, content_range, bytes.to_vec()))
}

#[cfg(target_family = "wasm")]
async fn request(method: &str, url: &str, body: Option<Vec<u8>>) -> Result<(u16, Vec<u8>), String> {
    use wasm_bindgen::JsCast;
    use wasm_bindgen_futures::JsFuture;
    use web_sys::{Request, RequestInit, RequestMode, Response};

    let window = web_sys::window().ok_or_else(|| format!("{url}: no window"))?;
    let opts = RequestInit::new();
    opts.set_method(method);
    opts.set_mode(RequestMode::Cors);
    if let Some(bytes) = body {
        let array = js_sys::Uint8Array::from(bytes.as_slice());
        opts.set_body(&array);
    }
    let request =
        Request::new_with_str_and_init(url, &opts).map_err(|err| format!("{url}: {err:?}"))?;
    let resp_value = JsFuture::from(window.fetch_with_request(&request))
        .await
        .map_err(|err| format!("{url}: {err:?}"))?;
    let response: Response = resp_value
        .dyn_into()
        .map_err(|err| format!("{url}: {err:?}"))?;
    let status = response.status();
    let buf = JsFuture::from(
        response
            .array_buffer()
            .map_err(|err| format!("{url}: {err:?}"))?,
    )
    .await
    .map_err(|err| format!("{url}: {err:?}"))?;
    let array = js_sys::Uint8Array::new(&buf);
    let mut bytes = vec![0u8; array.length() as usize];
    array.copy_to(&mut bytes);
    Ok((status, bytes))
}

#[cfg(target_family = "wasm")]
async fn request_range(url: &str, range: &str) -> Result<(u16, Option<String>, Vec<u8>), String> {
    use wasm_bindgen::JsCast;
    use wasm_bindgen_futures::JsFuture;
    use web_sys::{Request, RequestInit, RequestMode, Response};

    let window = web_sys::window().ok_or_else(|| format!("{url}: no window"))?;
    let opts = RequestInit::new();
    opts.set_method("GET");
    opts.set_mode(RequestMode::Cors);
    let request =
        Request::new_with_str_and_init(url, &opts).map_err(|err| format!("{url}: {err:?}"))?;
    request
        .headers()
        .set("range", range)
        .map_err(|err| format!("{url}: {err:?}"))?;
    let resp_value = JsFuture::from(window.fetch_with_request(&request))
        .await
        .map_err(|err| format!("{url}: {err:?}"))?;
    let response: Response = resp_value
        .dyn_into()
        .map_err(|err| format!("{url}: {err:?}"))?;
    let status = response.status();
    let content_range = response.headers().get("content-range").ok().flatten();
    let buf = JsFuture::from(
        response
            .array_buffer()
            .map_err(|err| format!("{url}: {err:?}"))?,
    )
    .await
    .map_err(|err| format!("{url}: {err:?}"))?;
    let array = js_sys::Uint8Array::new(&buf);
    let mut bytes = vec![0u8; array.length() as usize];
    array.copy_to(&mut bytes);
    Ok((status, content_range, bytes))
}

#[cfg(test)]
mod tests {
    use super::parse_content_range;

    #[test]
    fn content_range_reads_bounds_and_total() {
        assert_eq!(
            parse_content_range("bytes 10-19/100"),
            Some((10, 19, Some(100)))
        );
        assert_eq!(parse_content_range("bytes 0-3/*"), Some((0, 3, None)));
        assert_eq!(parse_content_range("bytes=10-19/100"), None);
    }
}
