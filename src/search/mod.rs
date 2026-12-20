//! Opt-in local web search module (zero external crates).
//! Normal SREE inference remains 100% offline; network requests occur ONLY
//! when the user explicitly runs `/search <query>` or `sree --search "query"`.

use std::process::Command;

#[derive(Debug, Clone)]
pub struct SearchResult {
    pub title: String,
    pub url: String,
    pub snippet: String,
}

/// Percent-encode a query string for URL parameters.
pub fn url_encode(input: &str) -> String {
    let mut out = String::with_capacity(input.len() * 2);
    for b in input.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(b as char);
            }
            b' ' => out.push('+'),
            _ => out.push_str(&format!("%{:02X}", b)),
        }
    }
    out
}

fn percent_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let (Ok(h1), Ok(h2)) = (
                std::str::from_utf8(&bytes[i + 1..i + 3])
                    .map(|s| u8::from_str_radix(s, 16)),
                Ok::<(), ()>(()),
            ) {
                if let Ok(val) = h1 {
                    let _ = h2;
                    out.push(val);
                    i += 3;
                    continue;
                }
            }
        }
        if bytes[i] == b'+' {
            out.push(b' ');
        } else {
            out.push(bytes[i]);
        }
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Strip HTML tags and decode common HTML entities.
pub fn clean_html(s: &str) -> String {
    let mut stripped = String::with_capacity(s.len());
    let mut in_tag = false;
    for ch in s.chars() {
        match ch {
            '<' => in_tag = true,
            '>' => in_tag = false,
            _ if !in_tag => stripped.push(ch),
            _ => {}
        }
    }

    let decoded = stripped
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&#x27;", "'")
        .replace("&apos;", "'")
        .replace("&nbsp;", " ")
        .replace("&ndash;", "-")
        .replace("&mdash;", "-");

    decoded.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn extract_ddg_url(raw_href: &str) -> String {
    let unesc = raw_href.replace("&amp;", "&");
    if let Some(idx) = unesc.find("uddg=") {
        let rest = &unesc[idx + 5..];
        let encoded = rest.split('&').next().unwrap_or(rest);
        return percent_decode(encoded);
    }
    if unesc.starts_with("//") {
        return format!("https:{}", unesc);
    }
    unesc
}

/// Parse DuckDuckGo HTML search results page.
pub fn parse_ddg_html(html: &str, max_results: usize) -> Vec<SearchResult> {
    let mut results = Vec::new();
    let mut pos = 0usize;

    while results.len() < max_results {
        let Some(anchor_rel) = html[pos..].find("class=\"result__a\"") else {
            break;
        };
        let anchor_pos = pos + anchor_rel;

        // Extract href backwards from class="result__a" inside the same <a> tag
        let tag_start = html[..anchor_pos].rfind("<a ").unwrap_or(anchor_pos);
        let tag_end = html[anchor_pos..]
            .find('>')
            .map(|rel| anchor_pos + rel)
            .unwrap_or(html.len());
        let open_tag = &html[tag_start..tag_end];

        let url = if let Some(h_idx) = open_tag.find("href=\"") {
            let val = &open_tag[h_idx + 6..];
            let end = val.find('"').unwrap_or(val.len());
            extract_ddg_url(&val[..end])
        } else {
            String::new()
        };

        let title_end = html[tag_end..]
            .find("</a>")
            .map(|rel| tag_end + rel)
            .unwrap_or(html.len());
        let title = if tag_end + 1 <= title_end {
            clean_html(&html[tag_end + 1..title_end])
        } else {
            String::new()
        };

        // Find the snippet within the next ~2000 chars before the next result anchor
        let search_start = title_end;
        let next_anchor = html[search_start..]
            .find("class=\"result__a\"")
            .map(|r| search_start + r)
            .unwrap_or(html.len());
        let block = &html[search_start..next_anchor];

        let snippet = if let Some(sn_idx) = block.find("class=\"result__snippet\"") {
            let sn_open_end = block[sn_idx..]
                .find('>')
                .map(|r| sn_idx + r + 1)
                .unwrap_or(block.len());
            let sn_close = block[sn_open_end..]
                .find("</a>")
                .or_else(|| block[sn_open_end..].find("</span>"))
                .or_else(|| block[sn_open_end..].find("</div>"))
                .map(|r| sn_open_end + r)
                .unwrap_or(block.len());
            clean_html(&block[sn_open_end..sn_close])
        } else {
            String::new()
        };

        if !title.is_empty() && !url.is_empty() {
            results.push(SearchResult {
                title,
                url,
                snippet,
            });
        }

        pos = next_anchor;
    }

    results
}

/// Fetch live web search results from DuckDuckGo HTML using Windows built-in `curl.exe`.
pub fn web_search(query: &str, max_results: usize) -> Result<Vec<SearchResult>, String> {
    let trimmed = query.trim();
    if trimmed.is_empty() {
        return Err("Search query cannot be empty.".to_string());
    }

    let url = format!("https://html.duckduckgo.com/html/?q={}", url_encode(trimmed));
    let output = Command::new("curl.exe")
        .args([
            "-sL",
            "--max-time",
            "12",
            "-A",
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            &url,
        ])
        .output()
        .map_err(|e| format!("Failed to invoke curl.exe for web search: {}", e))?;

    if !output.status.success() {
        return Err("Web search request failed (check your internet connection).".to_string());
    }

    let html = String::from_utf8_lossy(&output.stdout);
    let results = parse_ddg_html(&html, max_results);
    if results.is_empty() {
        return Err("No web search results returned.".to_string());
    }
    Ok(results)
}

/// Decide whether a user prompt likely needs live web search (who/when/what-current/news/etc.).
/// Avoids unnecessary network calls for greetings, coding, math, or conceptual explanations.
pub fn should_auto_search(input: &str) -> bool {
    let q = input.trim().to_lowercase();
    if q.len() < 8 || q.starts_with('/') {
        return false;
    }

    // Clearly local/offline tasks: skip search
    let local_prefixes = [
        "write ", "code ", "debug ", "fix ", "refactor ", "implement ",
        "explain ", "teach ", "hello", "hi ", "hey", "thanks", "thank you",
        "good morning", "good evening", "who are you", "what are you",
        "translate ", "summarize ", "rewrite ", "calculate ", "solve ",
    ];
    if local_prefixes.iter().any(|p| q.starts_with(p)) {
        return false;
    }

    // Real-time / temporal / factual lookup triggers
    let time_keywords = [
        "today", "yesterday", "tomorrow", "right now", "latest", "current ",
        "recent ", "news", "weather", "forecast", "temperature in",
        "price of", "stock price", "score ", "match result", "election",
        "breaking", "live ", "update on", "release date", "who won",
        "who is the current", "who is the president", "who is the pm",
        "who is the ceo", "search ", "look up ", "google ", "find online",
        "2025", "2026", "2027",
    ];
    if time_keywords.iter().any(|k| q.contains(k)) {
        return true;
    }

    // Concise factual who / when / what questions
    let factual_prefixes = [
        "who is ", "who was ", "who invented ", "who created ", "who founded ",
        "who owns ", "who runs ", "who made ",
        "when is ", "when was ", "when did ", "when will ", "when does ",
        "what happened ", "what is the date", "what time is",
        "what is the capital of ", "what is the population of ",
        "what is today", "where is ",
    ];
    factual_prefixes.iter().any(|p| q.starts_with(p))
}

/// Format search results into compact context for the local SREE model.
pub fn format_results_for_prompt(query: &str, results: &[SearchResult]) -> String {
    let mut prompt = format!(
        "Web search results for \"{}\":\n\n",
        query.trim()
    );
    for (i, r) in results.iter().enumerate() {
        prompt.push_str(&format!("[{}] {}\n", i + 1, r.title));
        if !r.snippet.is_empty() {
            prompt.push_str(&format!("    {}\n", r.snippet));
        }
        prompt.push_str(&format!("    Source: {}\n\n", r.url));
    }
    prompt.push_str("Using only the search results above, answer the user's question clearly and concisely, citing source numbers like [1].");
    prompt
}
