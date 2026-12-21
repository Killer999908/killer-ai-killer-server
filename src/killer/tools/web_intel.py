"""Deep web intelligence tools — clean scraping, YouTube transcripts, RSS, GitHub, ArXiv."""

from __future__ import annotations

import json
import logging
import re
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Optional
from urllib.parse import parse_qs, quote_plus, urljoin, urlparse

import httpx

from killer.core.registry import ToolRegistry
from killer.core.types import ToolResult
from killer.security.ssrf import check_ssrf
from killer.tools._stubs import BaseTool, ToolSpec

logger = logging.getLogger(__name__)

_DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    )
}


def _ok(tool_name: str, data: Any) -> ToolResult:
    content = data if isinstance(data, str) else json.dumps(data, indent=2, default=str)
    return ToolResult(tool_name=tool_name, content=content, success=True)


def _err(tool_name: str, message: str) -> ToolResult:
    return ToolResult(tool_name=tool_name, content=message, success=False)


_REDIRECT_CODES = {301, 302, 303, 307, 308}
_MAX_REDIRECTS = 5


def _fetch_public(
    url: str,
    *,
    headers: Optional[Dict[str, str]] = None,
    timeout: float = 20.0,
) -> httpx.Response:
    """Fetch a public URL and check SSRF safety on every redirect hop."""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError("URL must start with http:// or https://")
    current = url
    with httpx.Client(
        headers=headers or _DEFAULT_HEADERS,
        follow_redirects=False,
        timeout=timeout,
    ) as client:
        for _ in range(_MAX_REDIRECTS + 1):
            blocked = check_ssrf(current)
            if blocked:
                raise ValueError(f"Blocked URL: {blocked}")
            resp = client.get(current)
            if resp.status_code not in _REDIRECT_CODES:
                resp.raise_for_status()
                return resp
            location = resp.headers.get("location", "")
            if not location:
                resp.raise_for_status()
                return resp
            current = urljoin(str(resp.url), location)
    raise ValueError("Too many redirects")


def _extract_youtube_id(url_or_id: str) -> Optional[str]:
    text = url_or_id.strip()
    if re.fullmatch(r"[A-Za-z0-9_-]{11}", text):
        return text
    parsed = urlparse(text)
    host = parsed.netloc.lower()
    if "youtu.be" in host:
        vid = parsed.path.lstrip("/").split("/")[0]
        return vid or None
    if "youtube.com" in host or "youtube-nocookie.com" in host:
        if parsed.path == "/watch":
            return parse_qs(parsed.query).get("v", [None])[0]
        parts = [p for p in parsed.path.split("/") if p]
        if len(parts) >= 2 and parts[0] in ("shorts", "embed", "live", "v"):
            return parts[1]
    return None


@ToolRegistry.register("web_scrape")
class WebScrapeTool(BaseTool):
    """Fetch a web page and extract clean Markdown text, metadata, and links."""

    tool_id = "web_scrape"

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="web_scrape",
            description=(
                "Fetch any web URL and extract clean readable Markdown/text, "
                "page title, and optionally outbound links."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "Target HTTP/HTTPS URL."},
                    "max_chars": {
                        "type": "integer",
                        "description": "Maximum characters of extracted text (default 12000).",
                        "default": 12000,
                    },
                    "include_links": {
                        "type": "boolean",
                        "description": "Include up to 30 extracted page links.",
                        "default": False,
                    },
                },
                "required": ["url"],
            },
            category="web",
        )

    def execute(self, **params: Any) -> ToolResult:
        url = str(params.get("url", "")).strip()
        if not url.startswith(("http://", "https://")):
            return _err("web_scrape", "URL must start with http:// or https://")
        max_chars = max(500, min(int(params.get("max_chars", 12000)), 100000))
        include_links = bool(params.get("include_links", False))

        try:
            resp = _fetch_public(url, timeout=20.0)
            html = resp.text
            final_url = str(resp.url)
        except Exception as exc:
            return _err("web_scrape", f"HTTP fetch failed: {exc}")

        title = ""
        extracted = ""
        try:
            import trafilatura  # type: ignore[import-untyped]

            extracted = (
                trafilatura.extract(
                    html,
                    url=final_url,
                    output_format="markdown",
                    include_links=include_links,
                    include_tables=True,
                )
                or ""
            )
            meta = trafilatura.extract_metadata(html)
            if meta and meta.title:
                title = meta.title
        except Exception:
            extracted = ""

        links: List[Dict[str, str]] = []
        try:
            from bs4 import BeautifulSoup  # type: ignore[import-untyped]

            soup = BeautifulSoup(html, "lxml")
            if not title and soup.title and soup.title.string:
                title = soup.title.string.strip()
            if not extracted:
                import html2text  # type: ignore[import-untyped]

                for tag in soup(["script", "style", "noscript"]):
                    tag.decompose()
                conv = html2text.HTML2Text()
                conv.ignore_links = not include_links
                conv.body_width = 0
                extracted = conv.handle(str(soup)).strip()
            if include_links:
                for a in soup.find_all("a", href=True)[:30]:
                    href = str(a["href"]).strip()
                    label = a.get_text(" ", strip=True)[:80]
                    if href and not href.startswith("#"):
                        links.append({"text": label, "href": href})
        except Exception as exc:
            if not extracted:
                return _err("web_scrape", f"Failed to parse HTML: {exc}")

        payload: Dict[str, Any] = {
            "url": final_url,
            "title": title,
            "content": extracted[:max_chars],
            "truncated": len(extracted) > max_chars,
        }
        if include_links:
            payload["links"] = links
        return _ok("web_scrape", payload)


@ToolRegistry.register("youtube_transcript")
class YouTubeTranscriptTool(BaseTool):
    """Fetch transcript/captions and metadata for a YouTube video."""

    tool_id = "youtube_transcript"

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="youtube_transcript",
            description=(
                "Fetch the transcript (captions) and optional metadata of a YouTube video "
                "from its URL or 11-character video ID."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "video": {
                        "type": "string",
                        "description": "YouTube URL or video ID.",
                    },
                    "languages": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Preferred language codes (default ['en']).",
                    },
                    "max_chars": {
                        "type": "integer",
                        "description": "Maximum transcript characters (default 15000).",
                        "default": 15000,
                    },
                },
                "required": ["video"],
            },
            category="web",
        )

    def execute(self, **params: Any) -> ToolResult:
        video_raw = str(params.get("video", "")).strip()
        vid = _extract_youtube_id(video_raw)
        if not vid:
            return _err("youtube_transcript", f"Could not parse YouTube video ID from: {video_raw}")

        langs = list(params.get("languages") or ["en"])
        max_chars = max(500, min(int(params.get("max_chars", 15000)), 100000))

        try:
            from youtube_transcript_api import YouTubeTranscriptApi  # type: ignore[import-untyped]

            api = YouTubeTranscriptApi()
            fetched = api.fetch(vid, languages=langs)
            lines = [snippet.text for snippet in fetched]
            transcript = " ".join(lines).strip()
            return _ok(
                "youtube_transcript",
                {
                    "video_id": vid,
                    "language": getattr(fetched, "language_code", langs[0]),
                    "transcript": transcript[:max_chars],
                    "truncated": len(transcript) > max_chars,
                },
            )
        except Exception as exc:
            return _err("youtube_transcript", f"Transcript fetch failed for {vid}: {exc}")


@ToolRegistry.register("rss_fetch")
class RssFetchTool(BaseTool):
    """Fetch and parse an RSS or Atom feed."""

    tool_id = "rss_fetch"

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="rss_fetch",
            description="Fetch and parse an RSS/Atom feed URL into structured entries.",
            parameters={
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "RSS/Atom feed URL."},
                    "limit": {
                        "type": "integer",
                        "description": "Max feed entries to return (default 10).",
                        "default": 10,
                    },
                },
                "required": ["url"],
            },
            category="web",
        )

    def execute(self, **params: Any) -> ToolResult:
        url = str(params.get("url", "")).strip()
        limit = max(1, min(int(params.get("limit", 10)), 50))
        try:
            import feedparser  # type: ignore[import-untyped]

            resp = _fetch_public(url, timeout=15.0)
            feed = feedparser.parse(resp.text)
            entries = [
                {
                    "title": e.get("title", ""),
                    "link": e.get("link", ""),
                    "published": e.get("published", e.get("updated", "")),
                    "summary": re.sub(r"<[^>]+>", "", e.get("summary", ""))[:400],
                }
                for e in feed.entries[:limit]
            ]
            return _ok(
                "rss_fetch",
                {
                    "feed_title": feed.feed.get("title", ""),
                    "entries": entries,
                },
            )
        except Exception as exc:
            return _err("rss_fetch", f"Failed to fetch RSS feed: {exc}")


@ToolRegistry.register("github_intel")
class GitHubIntelTool(BaseTool):
    """Query GitHub repositories, issues, releases, or search public repos."""

    tool_id = "github_intel"

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="github_intel",
            description=(
                "Query GitHub REST API: inspect repo metadata, list issues/PRs, "
                "check latest releases, or search repositories."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["repo", "issues", "releases", "search"],
                        "description": "GitHub query type.",
                    },
                    "repo": {
                        "type": "string",
                        "description": "Repository in 'owner/name' format (for repo/issues/releases).",
                    },
                    "query": {
                        "type": "string",
                        "description": "Search query (for 'search' action).",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Max items to return (default 10).",
                        "default": 10,
                    },
                },
                "required": ["action"],
            },
            category="web",
        )

    def execute(self, **params: Any) -> ToolResult:
        action = params.get("action", "repo")
        limit = max(1, min(int(params.get("limit", 10)), 30))
        repo = str(params.get("repo", "")).strip()
        headers = {
            "Accept": "application/vnd.github+json",
            "User-Agent": "killer-ai-assistant",
        }

        try:
            with httpx.Client(headers=headers, timeout=15.0) as client:
                if action == "search":
                    q = str(params.get("query", "")).strip()
                    if not q:
                        return _err("github_intel", "'query' is required for search.")
                    r = client.get(
                        "https://api.github.com/search/repositories",
                        params={"q": q, "per_page": limit, "sort": "stars"},
                    )
                    r.raise_for_status()
                    items = [
                        {
                            "full_name": it["full_name"],
                            "stars": it["stargazers_count"],
                            "language": it.get("language"),
                            "description": it.get("description"),
                            "url": it["html_url"],
                        }
                        for it in r.json().get("items", [])[:limit]
                    ]
                    return _ok("github_intel", {"results": items})

                if not repo or "/" not in repo:
                    return _err("github_intel", "'repo' must be in 'owner/name' format.")

                if action == "repo":
                    r = client.get(f"https://api.github.com/repos/{repo}")
                    r.raise_for_status()
                    d = r.json()
                    return _ok(
                        "github_intel",
                        {
                            "full_name": d["full_name"],
                            "description": d.get("description"),
                            "stars": d["stargazers_count"],
                            "forks": d["forks_count"],
                            "open_issues": d["open_issues_count"],
                            "default_branch": d["default_branch"],
                            "language": d.get("language"),
                            "topics": d.get("topics", []),
                            "url": d["html_url"],
                        },
                    )

                if action == "issues":
                    r = client.get(
                        f"https://api.github.com/repos/{repo}/issues",
                        params={"per_page": limit, "state": "open"},
                    )
                    r.raise_for_status()
                    issues = [
                        {
                            "number": it["number"],
                            "title": it["title"],
                            "is_pr": "pull_request" in it,
                            "user": it["user"]["login"],
                            "url": it["html_url"],
                        }
                        for it in r.json()[:limit]
                    ]
                    return _ok("github_intel", {"issues": issues})

                if action == "releases":
                    r = client.get(
                        f"https://api.github.com/repos/{repo}/releases",
                        params={"per_page": limit},
                    )
                    r.raise_for_status()
                    rels = [
                        {
                            "tag": it["tag_name"],
                            "name": it.get("name"),
                            "published_at": it.get("published_at"),
                            "url": it["html_url"],
                        }
                        for it in r.json()[:limit]
                    ]
                    return _ok("github_intel", {"releases": rels})

            return _err("github_intel", f"Unknown action: {action}")
        except Exception as exc:
            return _err("github_intel", f"GitHub API error: {exc}")


@ToolRegistry.register("arxiv_search")
class ArxivSearchTool(BaseTool):
    """Search ArXiv research papers and return abstracts and PDF links."""

    tool_id = "arxiv_search"

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="arxiv_search",
            description="Search ArXiv for academic papers by topic, title, or author.",
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "ArXiv search query."},
                    "max_results": {
                        "type": "integer",
                        "description": "Maximum papers to return (default 5).",
                        "default": 5,
                    },
                },
                "required": ["query"],
            },
            category="web",
        )

    def execute(self, **params: Any) -> ToolResult:
        query = str(params.get("query", "")).strip()
        if not query:
            return _err("arxiv_search", "'query' must not be empty.")
        max_results = max(1, min(int(params.get("max_results", 5)), 20))
        url = (
            "https://export.arxiv.org/api/query"
            f"?search_query=all:{quote_plus(query)}&start=0&max_results={max_results}"
        )
        try:
            with httpx.Client(headers=_DEFAULT_HEADERS, timeout=15.0) as client:
                resp = client.get(url)
                resp.raise_for_status()
            ns = {"atom": "http://www.w3.org/2005/Atom"}
            root = ET.fromstring(resp.text)
            papers: List[Dict[str, Any]] = []
            for entry in root.findall("atom:entry", ns):
                title = (entry.findtext("atom:title", "", ns) or "").strip()
                summary = (entry.findtext("atom:summary", "", ns) or "").strip()
                published = (entry.findtext("atom:published", "", ns) or "").strip()
                link = (entry.findtext("atom:id", "", ns) or "").strip()
                authors = [
                    (a.findtext("atom:name", "", ns) or "").strip()
                    for a in entry.findall("atom:author", ns)
                ]
                pdf_url = link.replace("/abs/", "/pdf/") if "/abs/" in link else link
                papers.append(
                    {
                        "title": re.sub(r"\s+", " ", title),
                        "authors": authors[:6],
                        "published": published,
                        "url": link,
                        "pdf_url": pdf_url,
                        "summary": re.sub(r"\s+", " ", summary)[:600],
                    }
                )
            return _ok("arxiv_search", {"query": query, "papers": papers})
        except Exception as exc:
            return _err("arxiv_search", f"ArXiv search failed: {exc}")


__all__ = [
    "ArxivSearchTool",
    "GitHubIntelTool",
    "RssFetchTool",
    "WebScrapeTool",
    "YouTubeTranscriptTool",
]
