"""
Sitemap discovery, infobox parsing, Markdown chunking, and Fandom scraping utilities.

Implements the multi-phase ingestion scraper:
1) Sitemap discovery + filtering (NS_0 only, gzip support, URL-decoded sanitation).
2) Infobox extraction (structured aliases, affiliations, abilities without LLM cost).
3) Content cleaning + HTML-to-Markdown conversion + section-aware token chunking.
4) Retry/backoff HTTP client for resilient wiki crawling.
"""
from __future__ import annotations

import gzip
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional
from urllib.parse import unquote, urlparse
from xml.etree import ElementTree

import requests
from bs4 import BeautifulSoup
from markdownify import markdownify as md

from .models import Universe

logger = logging.getLogger(__name__)

SITEMAP_INDEX_URLS = {
    Universe.one_piece: "https://onepiece.fandom.com/sitemap-newsitemapxml-index.xml",
    Universe.jujutsu_kaisen: "https://jujutsu-kaisen.fandom.com/sitemap-newsitemapxml-index.xml",
    Universe.one_punch_man: "https://onepunchman.fandom.com/sitemap-newsitemapxml-index.xml",
}

_INVALID_PREFIXES = (
    "file:",
    "user:",
    "user_blog:",
    "special:",
    "category:",
    "template:",
    "template_talk:",
    "help:",
    "talk:",
    "blog:",
    "message_wall:",
    "module:",
    "mediawiki:",
    "thread:",
    "board:",
    "forum:",
    "widget:",
)

_INVALID_SUFFIXES = (
    "/gallery",
    "/quotes",
    "/trivia",
    "/references",
    "/image_gallery",
)

_ALIAS_INFOBOX_KEYS = (
    "alias",
    "aliases",
    "epithet",
    "epithets",
    "other names",
    "other_names",
    "nickname",
    "nicknames",
    "titles",
)

_DROP_SELECTORS = [
    "aside",
    "header",
    "footer",
    "nav",
    "script",
    "style",
    "noscript",
    "figure",
    "table",
    "sup",
    ".mw-editsection",
    ".toc",
    ".portable-infobox",
    ".reference",
    ".reflist",
    ".navbox",
    ".metadata",
    ".categorylinks",
    ".comments",
    ".comment",
    ".wikia-ad",
    ".mcf-wrapper",
]

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
_TIKTOKEN_ENCODER: Any = False  # Sentinel: False = not tried yet, None = unavailable


@dataclass
class ScrapedArticle:
    """Structured representation of a scraped wiki article."""

    url: str
    title: str
    markdown: str
    infobox: Dict[str, List[str]] = field(default_factory=dict)
    aliases: List[str] = field(default_factory=list)


@dataclass
class MarkdownChunk:
    """A section-aware chunk of Markdown text sized for LLM extraction."""

    text: str
    section: str
    chunk_index: int
    token_count: int
    article_title: Optional[str] = None


def _get_tiktoken_encoder() -> Any:
    global _TIKTOKEN_ENCODER
    if _TIKTOKEN_ENCODER is False:
        try:
            import tiktoken

            _TIKTOKEN_ENCODER = tiktoken.get_encoding("cl100k_base")
        except Exception as exc:  # pragma: no cover - depends on offline cache
            logger.debug("tiktoken encoding unavailable, using heuristic token count: %s", exc)
            _TIKTOKEN_ENCODER = None
    return _TIKTOKEN_ENCODER


def count_tokens(text: str) -> int:
    """Count tokens using ``tiktoken`` with a fast offline character heuristic fallback."""
    if not text:
        return 0
    enc = _get_tiktoken_encoder()
    if enc is not None:
        try:
            return len(enc.encode(text))
        except Exception:  # pragma: no cover
            pass
    return max(1, len(text) // 4)


def _xml_namespace(root: ElementTree.Element) -> str:
    if root.tag.startswith("{"):
        return root.tag.split("}")[0].strip("{")
    return ""


def _find_all(root: ElementTree.Element, tag: str) -> List[ElementTree.Element]:
    ns = _xml_namespace(root)
    if ns:
        return list(root.findall(f".//{{{ns}}}{tag}"))
    return list(root.findall(f".//{tag}"))


def parse_sitemap_index(xml_text: str) -> List[str]:
    """Return NS_0 sitemap URLs from a sitemap index document."""
    root = ElementTree.fromstring(xml_text)
    locs = [loc.text.strip() for loc in _find_all(root, "loc") if loc.text]
    return [loc for loc in locs if "NS_0" in loc]


def parse_sitemap_urls(xml_text: str) -> List[str]:
    """Return all URLs listed in a sitemap document."""
    root = ElementTree.fromstring(xml_text)
    return [loc.text.strip() for loc in _find_all(root, "loc") if loc.text]


def is_article_url(url: str) -> bool:
    """Return True if the URL looks like a valid main-namespace article page."""
    parsed = urlparse(url)
    if "/wiki/" not in parsed.path:
        return False
    slug = unquote(parsed.path.split("/wiki/")[-1]).strip()
    if not slug:
        return False
    slug_lower = slug.lower()
    if any(slug_lower.startswith(prefix) for prefix in _INVALID_PREFIXES):
        return False
    if any(slug_lower.endswith(suffix) for suffix in _INVALID_SUFFIXES):
        return False
    if parsed.query:
        if re.search(r"(?:^|[&])(action|oldid)=", parsed.query):
            return False
    return True


def filter_article_urls(urls: Iterable[str]) -> List[str]:
    """Filter and deduplicate article URLs."""
    seen = set()
    filtered: List[str] = []
    for url in urls:
        if not is_article_url(url):
            continue
        if url in seen:
            continue
        seen.add(url)
        filtered.append(url)
    return filtered


def _clean_infobox_values(value_el: Any) -> List[str]:
    """Extract clean string values from a Fandom portable-infobox data element."""
    for sup in value_el.select("sup"):
        sup.decompose()
    list_items = value_el.select("li")
    raw_items: List[str] = []
    if list_items:
        for li in list_items:
            raw_items.append(li.get_text(" ", strip=True))
    else:
        for br in value_el.find_all("br"):
            br.replace_with("\n")
        raw_text = value_el.get_text("", strip=False)
        for part in raw_text.splitlines():
            raw_items.append(part.strip())

    cleaned: List[str] = []
    seen: set[str] = set()
    for item in raw_items:
        # Remove bracketed footnote markers and stray semicolons/whitespace.
        val = re.sub(r"\[[^\]]*\]", "", item)
        val = re.sub(r"\s+", " ", val).strip(" ;,")
        if val and val not in seen:
            seen.add(val)
            cleaned.append(val)
    return cleaned


def extract_infobox(html_text: str) -> Dict[str, List[str]]:
    """
    Parse structured key/value data from a Fandom ``aside.portable-infobox``.

    Returns a mapping from lowercased label names (e.g. ``'affiliations'``,
    ``'epithet'``, ``'devil fruit'``) to lists of cleaned string values.
    """
    soup = BeautifulSoup(html_text, "html.parser")
    infobox = soup.select_one("aside.portable-infobox")
    if infobox is None:
        return {}

    data: Dict[str, List[str]] = {}
    title_el = infobox.select_one(".pi-title")
    if title_el is not None:
        title_text = re.sub(r"\s+", " ", title_el.get_text(" ", strip=True))
        if title_text:
            data["title"] = [title_text]

    for row in infobox.select(".pi-data"):
        label_el = row.select_one(".pi-data-label")
        value_el = row.select_one(".pi-data-value")
        if label_el is None or value_el is None:
            continue
        label = re.sub(r"\s+", " ", label_el.get_text(" ", strip=True)).rstrip(":").lower()
        values = _clean_infobox_values(value_el)
        if not label or not values:
            continue
        if label in data:
            existing = data[label]
            for v in values:
                if v not in existing:
                    existing.append(v)
        else:
            data[label] = values
    return data


def _extract_aliases_from_infobox(infobox: Dict[str, List[str]]) -> List[str]:
    aliases: List[str] = []
    seen: set[str] = set()
    for key, values in infobox.items():
        if key in _ALIAS_INFOBOX_KEYS or any(
            token in key for token in ("alias", "epithet", "nickname", "other name")
        ):
            for val in values:
                for piece in re.split(r"[;]", val):
                    cleaned = piece.strip().strip('"\'')
                    if cleaned and cleaned.lower() not in seen:
                        seen.add(cleaned.lower())
                        aliases.append(cleaned)
    return aliases


def _title_from_url(url: str) -> str:
    if not url or "/wiki/" not in url:
        return ""
    slug = unquote(urlparse(url).path.split("/wiki/")[-1])
    return slug.replace("_", " ").strip()


def extract_markdown(html_text: str) -> str:
    """Extract the main article body (stripping wiki chrome/infoboxes) as Markdown."""
    soup = BeautifulSoup(html_text, "html.parser")
    container = soup.select_one("div.mw-parser-output")
    if container is None:
        return ""
    for selector in _DROP_SELECTORS:
        for element in container.select(selector):
            element.decompose()
    markdown = md(str(container), heading_style="ATX")
    return _clean_markdown(markdown)


def extract_article(html_text: str, url: str = "") -> ScrapedArticle:
    """Extract structured title, infobox data, aliases, and Markdown from wiki HTML."""
    infobox = extract_infobox(html_text)
    soup = BeautifulSoup(html_text, "html.parser")

    title = ""
    if infobox.get("title"):
        title = infobox["title"][0]
    if not title:
        h1 = soup.select_one("h1.page-header__title, h1#firstHeading, h1")
        if h1 is not None:
            title = re.sub(r"\s+", " ", h1.get_text(" ", strip=True))
    if not title:
        title = _title_from_url(url)

    aliases = _extract_aliases_from_infobox(infobox)
    markdown = extract_markdown(html_text)
    return ScrapedArticle(
        url=url,
        title=title,
        markdown=markdown,
        infobox=infobox,
        aliases=aliases,
    )


def _clean_markdown(markdown: str) -> str:
    lines = [line.rstrip() for line in markdown.splitlines()]
    cleaned = "\n".join(lines).strip()
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned


def _split_into_sections(markdown: str) -> List[tuple[str, str]]:
    """Split Markdown text into ``(section_title, body_text)`` tuples by ATX headings."""
    sections: List[tuple[str, str]] = []
    current_section = "Overview"
    current_lines: List[str] = []

    for line in markdown.splitlines():
        match = _HEADING_RE.match(line)
        if match:
            body = "\n".join(current_lines).strip()
            if body:
                sections.append((current_section, body))
            current_section = match.group(2).strip()
            current_lines = []
        else:
            current_lines.append(line)

    body = "\n".join(current_lines).strip()
    if body:
        sections.append((current_section, body))
    return sections


def _split_long_paragraph(paragraph: str, max_tokens: int) -> List[str]:
    """Split a paragraph that exceeds *max_tokens* on sentence boundaries."""
    if count_tokens(paragraph) <= max_tokens:
        return [paragraph]
    sentences = re.split(r"(?<=[.!?])\s+", paragraph)
    pieces: List[str] = []
    buf: List[str] = []
    for sent in sentences:
        candidate = " ".join(buf + [sent]).strip()
        if buf and count_tokens(candidate) > max_tokens:
            pieces.append(" ".join(buf).strip())
            buf = [sent]
        else:
            buf.append(sent)
    if buf:
        pieces.append(" ".join(buf).strip())
    return pieces


def _tail_overlap(text: str, overlap_tokens: int) -> str:
    """Return roughly the last *overlap_tokens* worth of words from *text*."""
    if overlap_tokens <= 0 or not text:
        return ""
    words = text.split()
    if not words:
        return ""
    # Approximate ~1.3 tokens/word for overlap selection, bounded by count_tokens.
    target_words = max(1, min(len(words), int(overlap_tokens * 0.8)))
    snippet = " ".join(words[-target_words:])
    while target_words > 1 and count_tokens(snippet) > overlap_tokens:
        target_words = max(1, target_words - max(1, target_words // 4))
        snippet = " ".join(words[-target_words:])
    return snippet


def chunk_markdown(
    markdown: str,
    max_tokens: int = 1200,
    overlap_tokens: int = 150,
    article_title: Optional[str] = None,
) -> List[MarkdownChunk]:
    """
    Split Markdown into section-aware chunks bounded by *max_tokens*.

    Prepends ``[Article: <title> | Section: <section>]`` context headers so
    downstream LLM extraction can resolve pronouns across chunk boundaries.
    """
    cleaned = markdown.strip()
    if not cleaned:
        return []

    sections = _split_into_sections(cleaned)
    chunks: List[MarkdownChunk] = []

    for section_title, body in sections:
        header_parts = []
        if article_title:
            header_parts.append(f"Article: {article_title}")
        if section_title:
            header_parts.append(f"Section: {section_title}")
        header = f"[{' | '.join(header_parts)}]\n" if header_parts else ""
        body_budget = max(50, max_tokens - count_tokens(header))

        paragraphs: List[str] = []
        for raw_para in re.split(r"\n{2,}", body):
            p = raw_para.strip()
            if not p:
                continue
            paragraphs.extend(_split_long_paragraph(p, body_budget))

        current_parts: List[str] = []
        current_text = ""
        for para in paragraphs:
            candidate = f"{current_text}\n\n{para}".strip() if current_text else para
            if current_parts and count_tokens(candidate) > body_budget:
                chunk_text = f"{header}{current_text}".strip()
                chunks.append(
                    MarkdownChunk(
                        text=chunk_text,
                        section=section_title,
                        chunk_index=len(chunks),
                        token_count=count_tokens(chunk_text),
                        article_title=article_title,
                    )
                )
                overlap = _tail_overlap(current_text, min(overlap_tokens, body_budget // 3))
                if overlap:
                    overlap_candidate = f"{overlap}\n\n{para}".strip()
                    if count_tokens(overlap_candidate) <= body_budget:
                        current_parts = [overlap, para]
                        current_text = overlap_candidate
                    else:
                        current_parts = [para]
                        current_text = para
                else:
                    current_parts = [para]
                    current_text = para
            else:
                current_parts.append(para)
                current_text = candidate

        if current_text:
            chunk_text = f"{header}{current_text}".strip()
            chunks.append(
                MarkdownChunk(
                    text=chunk_text,
                    section=section_title,
                    chunk_index=len(chunks),
                    token_count=count_tokens(chunk_text),
                    article_title=article_title,
                )
            )
    return chunks


@dataclass
class FandomSitemapScraper:
    """Scraper that respects sitemap discovery, rate limiting, gzip, and retries."""

    request_delay: float = 2.0
    timeout: int = 30
    user_agent: str = "AnimeloreGraphBot/1.0"
    max_retries: int = 3
    backoff_factor: float = 1.5
    session: requests.Session = field(default_factory=requests.Session)
    _last_request: float = field(default=0.0, init=False)

    def _throttle(self) -> None:
        if self._last_request:
            elapsed = time.monotonic() - self._last_request
            if elapsed < self.request_delay:
                time.sleep(self.request_delay - elapsed)
        self._last_request = time.monotonic()

    def _get_bytes(self, url: str) -> bytes:
        last_exc: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            self._throttle()
            try:
                response = self.session.get(
                    url,
                    headers={"User-Agent": self.user_agent},
                    timeout=self.timeout,
                )
            except requests.RequestException as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    delay = self.backoff_factor * (2**attempt)
                    logger.warning(
                        "Request error for %s (attempt %d/%d): %s; retrying in %.1fs",
                        url,
                        attempt + 1,
                        self.max_retries + 1,
                        exc,
                        delay,
                    )
                    time.sleep(delay)
                    continue
                raise

            if response.status_code in _RETRYABLE_STATUS_CODES and attempt < self.max_retries:
                retry_after = response.headers.get("Retry-After", "")
                if retry_after.isdigit():
                    delay = float(retry_after)
                else:
                    delay = self.backoff_factor * (2**attempt)
                logger.warning(
                    "HTTP %d for %s (attempt %d/%d); retrying in %.1fs",
                    response.status_code,
                    url,
                    attempt + 1,
                    self.max_retries + 1,
                    delay,
                )
                time.sleep(delay)
                continue

            response.raise_for_status()
            return response.content
        if last_exc is not None:
            raise last_exc
        raise requests.RequestException(f"Failed to fetch {url}")

    def _decode_payload(self, url: str, raw: bytes) -> str:
        if url.lower().endswith(".gz") or raw[:2] == b"\x1f\x8b":
            raw = gzip.decompress(raw)
        return raw.decode("utf-8", errors="replace")

    def _get(self, url: str) -> str:
        raw = self._get_bytes(url)
        return self._decode_payload(url, raw)

    def discover_article_urls(self, index_url: str) -> List[str]:
        """Discover and filter article URLs from a sitemap index."""
        index_xml = self._get(index_url)
        sitemap_urls = parse_sitemap_index(index_xml)
        urls: List[str] = []
        for sitemap_url in sitemap_urls:
            try:
                sitemap_xml = self._get(sitemap_url)
            except (requests.RequestException, OSError, ElementTree.ParseError) as exc:
                logger.warning("Failed to fetch/parse sitemap %s: %s", sitemap_url, exc)
                continue
            urls.extend(parse_sitemap_urls(sitemap_xml))
        return filter_article_urls(urls)

    def fetch_article(self, url: str) -> Optional[ScrapedArticle]:
        """Fetch a wiki article and return structured ``ScrapedArticle`` data."""
        try:
            html_text = self._get(url)
        except requests.RequestException as exc:
            logger.warning("Failed to fetch article %s: %s", url, exc)
            return None
        return extract_article(html_text, url=url)

    def fetch_article_markdown(self, url: str) -> str:
        """Fetch a wiki article and return cleaned Markdown."""
        article = self.fetch_article(url)
        return article.markdown if article else ""
