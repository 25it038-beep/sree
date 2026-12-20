//! Opt-in and auto-triggered web lookup module (zero external crates).
//! Uses the official, open Wikipedia MediaWiki Search JSON API (no API key,
//! no HTML scraping, no anti-bot challenges). Normal prompts stay offline unless
//! `/search <query>`, `--search`, or auto-search on factual queries triggers.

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
        .replace("&#039;", "'")
        .replace("&apos;", "'")
        .replace("&nbsp;", " ")
        .replace("&ndash;", "-")
        .replace("&mdash;", "-");

    decoded.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn unescape_json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('"') => out.push('"'),
                Some('\\') => out.push('\\'),
                Some('/') => out.push('/'),
                Some('n') => out.push(' '),
                Some('r') => {}
                Some('t') => out.push(' '),
                Some('u') => {
                    let hex: String = chars.by_ref().take(4).collect();
                    if let Ok(code) = u32::from_str_radix(&hex, 16) {
                        if let Some(ch) = char::from_u32(code) {
                            out.push(ch);
                        }
                    }
                }
                Some(other) => out.push(other),
                None => break,
            }
        } else {
            out.push(c);
        }
    }
    out
}

fn extract_json_string_field(obj: &str, field: &str) -> Option<String> {
    let needle = format!("\"{}\":\"", field);
    let start = obj.find(&needle)? + needle.len();
    let bytes = obj.as_bytes();
    let mut i = start;
    while i < bytes.len() {
        if bytes[i] == b'\\' {
            i += 2;
            continue;
        }
        if bytes[i] == b'"' {
            return Some(unescape_json_str(&obj[start..i]));
        }
        i += 1;
    }
    None
}

fn extract_json_u64_field(obj: &str, field: &str) -> Option<u64> {
    let needle = format!("\"{}\":", field);
    let start = obj.find(&needle)? + needle.len();
    let rest = obj[start..].trim_start();
    let end = rest
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(rest.len());
    rest[..end].parse::<u64>().ok()
}

/// Parse results from Wikipedia's `action=query&list=search&format=json` response.
pub fn parse_wikipedia_json(json: &str, max_results: usize) -> Vec<SearchResult> {
    let Some(search_idx) = json.find("\"search\":[") else {
        return Vec::new();
    };
    let arr = &json[search_idx + "\"search\":[".len()..];
    let mut results = Vec::new();
    let mut i = 0usize;
    let bytes = arr.as_bytes();

    while i < bytes.len() && results.len() < max_results {
        if bytes[i] == b']' {
            break;
        }
        if bytes[i] == b'{' {
            let start = i;
            let mut depth = 0i32;
            let mut in_str = false;
            while i < bytes.len() {
                let b = bytes[i];
                if in_str {
                    if b == b'\\' {
                        i += 2;
                        continue;
                    }
                    if b == b'"' {
                        in_str = false;
                    }
                } else {
                    match b {
                        b'"' => in_str = true,
                        b'{' => depth += 1,
                        b'}' => {
                            depth -= 1;
                            if depth == 0 {
                                i += 1;
                                break;
                            }
                        }
                        _ => {}
                    }
                }
                i += 1;
            }
            let obj = &arr[start..i];
            if let Some(title) = extract_json_string_field(obj, "title") {
                let snippet = extract_json_string_field(obj, "snippet")
                    .map(|s| clean_html(&s))
                    .unwrap_or_default();
                let url = if let Some(pageid) = extract_json_u64_field(obj, "pageid") {
                    format!("https://en.wikipedia.org/?curid={}", pageid)
                } else {
                    format!("https://en.wikipedia.org/wiki/{}", url_encode(&title))
                };
                results.push(SearchResult {
                    title,
                    url,
                    snippet,
                });
            }
        } else {
            i += 1;
        }
    }

    results
}

/// Strip leading question phrasing so Wikipedia search hits the best matching articles.
fn normalize_search_query(query: &str) -> String {
    let q = query.trim().trim_end_matches(|c: char| c == '?' || c == '.' || c == '!');
    let lower = q.to_lowercase();
    for prefix in [
        "who is the ", "who was the ", "who is ", "who was ",
        "what is the ", "what is ", "what was ", "when did ",
        "when is ", "when was ", "where is ", "tell me about ",
        "search for ", "search ", "look up ", "find online ",
    ] {
        if lower.starts_with(prefix) && q.len() > prefix.len() + 2 {
            return q[prefix.len()..].trim().to_string();
        }
    }
    q.to_string()
}

/// Fetch live factual search results from Wikipedia's official JSON API using `curl.exe`.
pub fn web_search(query: &str, max_results: usize) -> Result<Vec<SearchResult>, String> {
    let trimmed = query.trim();
    if trimmed.is_empty() {
        return Err("Search query cannot be empty.".to_string());
    }

    let cleaned_q = normalize_search_query(trimmed);
    let url = format!(
        "https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch={}&format=json&utf8=1&srlimit={}",
        url_encode(&cleaned_q),
        max_results.clamp(1, 8)
    );

    let output = Command::new("curl.exe")
        .args([
            "-sL",
            "--max-time",
            "10",
            "-A",
            "SREE-Local-AI/1.0 (https://github.com/25it038-beep/sree)",
            &url,
        ])
        .output()
        .map_err(|e| format!("Failed to invoke curl.exe for web search: {}", e))?;

    if !output.status.success() {
        return Err("Web search request failed (check your internet connection).".to_string());
    }

    let body = String::from_utf8_lossy(&output.stdout);
    let results = parse_wikipedia_json(&body, max_results);
    if results.is_empty() {
        return Err("No search results found.".to_string());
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

    let local_prefixes = [
        "write ", "code ", "debug ", "fix ", "refactor ", "implement ",
        "explain ", "teach ", "hello", "hi ", "hey", "thanks", "thank you",
        "good morning", "good evening", "who are you", "what are you",
        "translate ", "summarize ", "rewrite ", "calculate ", "solve ",
    ];
    if local_prefixes.iter().any(|p| q.starts_with(p)) {
        return false;
    }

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

/// Format search results into compact grounded context for the local SREE model.
pub fn format_results_for_prompt(query: &str, results: &[SearchResult]) -> String {
    let mut prompt = format!("Search results for \"{}\":\n\n", query.trim());
    for (i, r) in results.iter().enumerate() {
        prompt.push_str(&format!("[{}] {}\n", i + 1, r.title));
        if !r.snippet.is_empty() {
            prompt.push_str(&format!("    {}\n", r.snippet));
        }
        prompt.push_str(&format!("    Source: {}\n\n", r.url));
    }
    prompt.push_str("Answer the user's question concisely using the search results above and cite source numbers like [1].");
    prompt
}
