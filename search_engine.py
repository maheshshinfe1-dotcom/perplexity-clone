import asyncio
import re
import xml.etree.ElementTree as ET
from urllib.parse import quote_plus, urlparse
import httpx
from bs4 import BeautifulSoup
from ddgs import DDGS

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
    )
}

SEARCH_BACKENDS = ["duckduckgo", "bing", "brave", "yahoo", "google"]

FOCUS_QUERY_HINTS = {
    "web": "",
    "academic": "research paper study arxiv",
    "code": "documentation github code example",
    "news": "latest news update",
}

FILLER_PREFIXES = (
    r"^(?:please\s+)?(?:can|could|would)\s+you\s+(?:please\s+)?(?:tell\s+me|explain|give\s+me|show\s+me|find)\s+(?:about\s+|the\s+)?",
    r"^(?:please\s+)?(?:tell\s+me|give\s+me|show\s+me|find\s+me|search\s+for|look\s+up)\s+(?:about\s+|the\s+)?",
    r"^(?:i\s+want\s+to\s+know|i\s+need\s+to\s+know)\s+(?:about\s+|the\s+)?",
)

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "in", "on", "at", "to", "for", "of", "by", "with", "about", "from",
    "as", "into", "or", "and", "but", "if", "so", "than", "that", "this",
    "these", "those", "it", "its", "my", "your", "our", "their", "me",
    "you", "we", "they", "he", "she", "him", "her", "us", "them",
    "what", "which", "who", "whom", "whose", "where", "when", "why", "how",
    "can", "could", "would", "should", "will", "shall", "may", "might",
    "do", "does", "did", "tell", "give", "show", "find", "please",
    "explain", "describe", "know", "want", "need", "latest", "news",
    "recent", "today", "current", "update", "updates", "new", "best", "top",
}

NEWS_INTENT_WORDS = (
    "news", "latest", "today", "breaking", "recent",
    "yesterday", "this week", "current", "update", "2026",
)


def _clean_search_query(query: str) -> str:
    """Strips conversational filler phrases so search engines focus on the actual topic."""
    cleaned = " ".join((query or "").strip().split())
    for pattern in FILLER_PREFIXES:
        updated = re.sub(pattern, "", cleaned, flags=re.IGNORECASE).strip(" ?.,:")
        if len(updated) >= 2:
            cleaned = updated
    return cleaned or query.strip()


def _extract_keywords(query: str) -> set[str]:
    """Extracts core subject keywords used to reject off-topic search results."""
    tokens = re.findall(r"[a-z0-9]+", query.lower())
    keywords = {t for t in tokens if len(t) >= 2 and t not in STOPWORDS}
    if not keywords:
        tiny_stop = {"a", "an", "the", "is", "in", "on", "at", "to", "of", "me", "my", "tell"}
        keywords = {t for t in tokens if len(t) >= 2 and t not in tiny_stop}
    return keywords


def _keyword_score(text: str, keywords: set[str]) -> int:
    """Counts how many subject keywords match a result's title, snippet, or URL."""
    haystack = text.lower()
    score = 0
    for kw in keywords:
        if len(kw) <= 3:
            if re.search(rf"\b{re.escape(kw)}\b", haystack):
                score += 1
        elif kw in haystack:
            score += 1
        elif len(kw) >= 5 and kw.endswith("n") and kw[:-1] in haystack:
            score += 1
    return score


def _filter_relevant_results(results: list[dict], keywords: set[str]) -> list[dict]:
    """Drops results with zero overlap against core query keywords and ranks matches first."""
    if not results or not keywords:
        return results

    scored = []
    for item in results:
        text = f"{item.get('title', '')} {item.get('body', '')} {item.get('href', '')}"
        score = _keyword_score(text, keywords)
        if score > 0:
            scored.append((score, item))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [item for _, item in scored]


def _has_news_intent(query: str, focus: str) -> bool:
    if focus == "news":
        return True
    q_lower = query.lower()
    return any(word in q_lower for word in NEWS_INTENT_WORDS)


def _apply_focus_query(query: str, focus: str) -> str:
    """Cleans conversational phrasing and applies Focus Mode hints."""
    cleaned = _clean_search_query(query)
    hint = FOCUS_QUERY_HINTS.get(focus, "")
    return f"{cleaned} {hint}".strip() if hint else cleaned


def _run_ddgs_with_failover(query: str, max_results: int, keywords: set[str]) -> list[dict]:
    """Tries DDGS backends sequentially and rejects off-topic results before failing over."""
    for backend in SEARCH_BACKENDS:
        try:
            print(f"[SEARCH] DDGS ({backend}): {query[:70]}")
            results = DDGS(timeout=8).text(
                query,
                max_results=max_results + 3,
                backend=backend,
            ) or []
            filtered = _filter_relevant_results(results, keywords)
            if filtered:
                print(f"[SEARCH OK] Got {len(filtered)} relevant results from {backend}")
                return filtered[:max_results]
            if results:
                print(f"[SEARCH WARN] DDGS '{backend}' returned {len(results)} off-topic results. Failing over...")
        except Exception as e:
            print(f"[SEARCH WARN] DDGS '{backend}' failed ({type(e).__name__}). Failing over...")
    return []


async def _staggered_ddgs(
    query: str,
    max_results: int,
    keywords: set[str],
    delay: float = 0.0,
) -> list[dict]:
    """Adds a small stagger before parallel searches to reduce rate-limit spikes."""
    if delay > 0:
        await asyncio.sleep(delay)
    return await asyncio.to_thread(_run_ddgs_with_failover, query, max_results, keywords)


def _run_ddgs_images(query: str, max_results: int, keywords: set[str]) -> list[dict]:
    """Queries DDGS image search using cleaned topic text and drops unrelated results."""
    try:
        raw = DDGS(timeout=8).images(query, max_results=max_results + 4) or []
        images = []
        for item in raw:
            img_url = (item.get("image") or "").strip()
            thumb_url = (item.get("thumbnail") or img_url).strip()
            source_url = (item.get("url") or img_url).strip()
            title = (item.get("title") or "Image").strip()
            if not (img_url.startswith("http://") or img_url.startswith("https://")):
                continue
            if keywords and _keyword_score(f"{title} {source_url}", keywords) == 0:
                continue
            domain = urlparse(source_url).netloc.replace("www.", "") or "web"
            images.append({
                "title": title,
                "image": img_url,
                "thumbnail": thumb_url if thumb_url.startswith("http") else img_url,
                "url": source_url,
                "domain": domain,
            })
            if len(images) >= max_results:
                break
        if images:
            print(f"[IMG OK] DDGS Images returned {len(images)} relevant results")
        return images
    except Exception as e:
        print(f"[IMG WARN] DDGS Images failed ({type(e).__name__}). Using fallback...")
        return []


async def _fallback_wikipedia_images(client: httpx.AsyncClient, query: str, limit: int = 6) -> list[dict]:
    """Fallback image source using Wikipedia's free pageimages API."""
    url = (
        "https://en.wikipedia.org/w/api.php"
        f"?action=query&generator=search&gsrsearch={quote_plus(query)}&gsrlimit={limit + 4}"
        "&prop=pageimages|info&piprop=thumbnail&pithumbsize=640&inprop=url&format=json"
    )
    try:
        resp = await client.get(url, headers=HEADERS, timeout=6.0)
        resp.raise_for_status()
        pages = resp.json().get("query", {}).get("pages", {})
        images = []
        for page in pages.values():
            thumb = (page.get("thumbnail") or {}).get("source", "")
            if not thumb:
                continue
            title = (page.get("title") or "Wikipedia Image").strip()
            page_url = page.get("fullurl") or f"https://en.wikipedia.org/wiki/{quote_plus(title.replace(' ', '_'))}"
            images.append({
                "title": title,
                "image": thumb,
                "thumbnail": thumb,
                "url": page_url,
                "domain": "en.wikipedia.org",
            })
            if len(images) >= limit:
                break
        if images:
            print(f"[IMG OK] Wikipedia Images returned {len(images)} results")
        return images
    except Exception:
        return []


async def search_images(query: str, max_results: int = 8) -> list[dict]:
    """Fetches topic-matched live images with Wikipedia failover."""
    cleaned = _clean_search_query(query)
    keywords = _extract_keywords(cleaned)
    topic_query = " ".join(sorted(keywords)) if keywords else cleaned

    images = await asyncio.to_thread(_run_ddgs_images, topic_query, max_results, keywords)
    if len(images) < 4:
        async with httpx.AsyncClient() as client:
            wiki_imgs = await _fallback_wikipedia_images(client, topic_query, limit=max_results)
            images.extend(wiki_imgs)

    deduped = []
    seen = set()
    for img in images:
        key = img.get("image") or img.get("thumbnail")
        if key and key not in seen:
            seen.add(key)
            deduped.append(img)
            if len(deduped) >= max_results:
                break
    return deduped


async def _fallback_google_news_rss(client: httpx.AsyncClient, query: str, limit: int = 5) -> list[dict]:
    """Queries Google News RSS directly (no API key, rarely rate-limited on cloud IPs)."""
    cleaned = _clean_search_query(query)
    url = f"https://news.google.com/rss/search?q={quote_plus(cleaned)}&hl=en-US&gl=US&ceid=US:en"
    try:
        resp = await client.get(url, headers=HEADERS, timeout=8.0, follow_redirects=True)
        resp.raise_for_status()
        root = ET.fromstring(resp.text)

        items = []
        for item in root.findall(".//item")[:limit]:
            title = (item.findtext("title") or "Untitled").strip()
            link = (item.findtext("link") or "").strip()
            desc_html = item.findtext("description") or ""
            desc_text = " ".join(BeautifulSoup(desc_html, "html.parser").get_text(" ").split())
            source_el = item.find("source")
            pub_date = (item.findtext("pubDate") or "").strip()

            source_url = source_el.attrib.get("url", "") if source_el is not None else ""
            source_name = source_el.text.strip() if (source_el is not None and source_el.text) else ""
            domain = urlparse(source_url).netloc.replace("www.", "") if source_url else "news.google.com"

            snippet = f"{desc_text} ({source_name}, {pub_date})".strip()
            items.append({
                "title": title,
                "href": link,
                "domain": domain,
                "body": snippet or title,
            })
        if items:
            print(f"[SEARCH OK] Google News RSS returned {len(items)} results")
        return items
    except Exception:
        print("[SEARCH WARN] Google News RSS failed")
        return []


async def _fallback_wikipedia(client: httpx.AsyncClient, query: str, limit: int = 3) -> list[dict]:
    """Queries Wikipedia's free public search API."""
    cleaned = _clean_search_query(query)
    url = (
        "https://en.wikipedia.org/w/api.php"
        f"?action=query&list=search&srsearch={quote_plus(cleaned)}&utf8=&format=json&srlimit={limit}"
    )
    try:
        resp = await client.get(url, headers=HEADERS, timeout=8.0)
        resp.raise_for_status()
        data = resp.json()
        items = []
        for hit in data.get("query", {}).get("search", []):
            title = hit.get("title", "Wikipedia")
            snippet = BeautifulSoup(hit.get("snippet", ""), "html.parser").get_text(" ")
            page_url = f"https://en.wikipedia.org/wiki/{quote_plus(title.replace(' ', '_'))}"
            items.append({
                "title": f"{title} - Wikipedia",
                "href": page_url,
                "domain": "en.wikipedia.org",
                "body": " ".join(snippet.split()),
            })
        if items:
            print(f"[SEARCH OK] Wikipedia API returned {len(items)} results")
        return items
    except Exception:
        print("[SEARCH WARN] Wikipedia fallback failed")
        return []


async def fetch_page_text(client: httpx.AsyncClient, url: str, max_chars: int = 2000) -> str:
    """Downloads a single webpage asynchronously and strips HTML noise."""
    if not url or "news.google.com/rss/articles" in url:
        return ""
    try:
        response = await client.get(url, headers=HEADERS, timeout=5.0, follow_redirects=True)
        response.raise_for_status()

        soup = BeautifulSoup(response.text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header", "aside", "noscript"]):
            tag.decompose()

        text = " ".join(soup.get_text(separator=" ").split())
        return text[:max_chars]
    except Exception:
        return ""


async def _scrape_and_format(client: httpx.AsyncClient, raw_results: list[dict]) -> list[dict]:
    """Scrapes all deduplicated URLs concurrently and formats final source objects."""
    if not raw_results:
        return []

    tasks = [fetch_page_text(client, item.get("href", "")) for item in raw_results]
    scraped_pages = await asyncio.gather(*tasks)

    sources = []
    for idx, (item, full_text) in enumerate(zip(raw_results, scraped_pages), start=1):
        url = item.get("href", "")
        domain = item.get("domain") or urlparse(url).netloc.replace("www.", "")
        snippet = item.get("body", "")

        sources.append({
            "id": idx,
            "title": item.get("title", "Untitled Source"),
            "url": url,
            "domain": domain,
            "snippet": snippet,
            "content": full_text if len(full_text) > 150 else snippet,
        })
    return sources


def _dedupe_items(items: list[dict], limit: int) -> list[dict]:
    deduped = []
    seen = set()
    for item in items:
        key = (item.get("href") or item.get("title") or "").strip().lower()
        if key and key not in seen:
            seen.add(key)
            deduped.append(item)
            if len(deduped) >= limit:
                break
    return deduped


async def search_and_scrape(query: str, max_results: int = 5, focus: str = "web") -> list[dict]:
    """Standard single-query live search with query cleanup, relevance filtering, and news failover."""
    cleaned_query = _clean_search_query(query)
    keywords = _extract_keywords(cleaned_query)
    focused_query = _apply_focus_query(cleaned_query, focus)

    async with httpx.AsyncClient() as client:
        if _has_news_intent(cleaned_query, focus):
            ddgs_hits, rss_hits = await asyncio.gather(
                asyncio.to_thread(_run_ddgs_with_failover, focused_query, max_results, keywords),
                _fallback_google_news_rss(client, cleaned_query, limit=max_results),
            )
            raw_results = _dedupe_items(rss_hits + ddgs_hits, max_results)
        else:
            raw_results = await asyncio.to_thread(_run_ddgs_with_failover, focused_query, max_results, keywords)

        if len(raw_results) < 2:
            print("[SEARCH] Activating direct Google News RSS + Wikipedia failover...")
            rss_hits, wiki_hits = await asyncio.gather(
                _fallback_google_news_rss(client, cleaned_query, limit=max_results),
                _fallback_wikipedia(client, cleaned_query, limit=3),
            )
            raw_results = _dedupe_items(raw_results + rss_hits + wiki_hits, max_results)

        return await _scrape_and_format(client, raw_results)


async def multi_search_and_scrape(
    queries: list[str],
    max_total_sources: int = 8,
    focus: str = "web",
) -> list[dict]:
    """Pro Search: executes multiple decomposed queries in parallel, filters off-topic hits, and scrapes."""
    clean_queries = [_clean_search_query(q) for q in queries if q and q.strip()][:3]
    if not clean_queries:
        return []

    per_query = max(3, (max_total_sources // len(clean_queries)) + 1)
    search_tasks = [
        _staggered_ddgs(
            _apply_focus_query(q, focus),
            per_query,
            _extract_keywords(q),
            delay=idx * 0.25,
        )
        for idx, q in enumerate(clean_queries)
    ]
    batches = await asyncio.gather(*search_tasks)

    interleaved: list[dict] = []
    max_len = max((len(b) for b in batches), default=0)
    for slot in range(max_len):
        for batch in batches:
            if slot < len(batch):
                interleaved.append(batch[slot])

    deduped = _dedupe_items(interleaved, max_total_sources)

    async with httpx.AsyncClient() as client:
        if len(deduped) < 3 or _has_news_intent(clean_queries[0], focus):
            rss_hits, wiki_hits = await asyncio.gather(
                _fallback_google_news_rss(client, clean_queries[0], limit=6),
                _fallback_wikipedia(client, clean_queries[0], limit=3),
            )
            deduped = _dedupe_items(deduped + rss_hits + wiki_hits, max_total_sources)

        return await _scrape_and_format(client, deduped)
