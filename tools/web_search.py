"""
tools/web_search.py — Web search tool for JARVIS.

Supports multiple search providers through a clean abstraction:
  - DuckDuckGo (free, no API key)
  - Tavily     (API key, better results)
  - SerpAPI    (API key, Google results)

Default: DuckDuckGo — works out of the box.

Requirements:
    pip install duckduckgo-search          # DuckDuckGo
    pip install tavily-python              # Tavily (optional)
    pip install google-search-results      # SerpAPI (optional)
"""

import asyncio
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime

from core.logger import get_logger

logger = get_logger(__name__)

# ──────────────────────────────────────────────
# Result dataclasses
# ──────────────────────────────────────────────

@dataclass
class SearchResult:
    """A single search result."""
    title:   str = ""
    url:     str = ""
    snippet: str = ""

    def to_string(self) -> str:
        return f"• {self.title}\n  {self.url}\n  {self.snippet}"


@dataclass
class SearchResponse:
    """
    Full response from a web search.

    Attributes:
        query:    The search query.
        results:  List of SearchResult objects.
        provider: Name of the search provider used.
        success:  Whether the search succeeded.
        error:    Error message if failed.
    """
    query:    str                  = ""
    results:  list[SearchResult]   = field(default_factory=list)
    provider: str                  = ""
    success:  bool                 = True
    error:    str                  = ""

    def to_string(self) -> str:
        """Format results for LLM injection."""
        if not self.success:
            return f"❌ Web search failed: {self.error}"
        if not self.results:
            return f"No results found for: {self.query!r}"

        lines = [f"🌐 Search results for: {self.query!r} ({self.provider})"]
        for i, r in enumerate(self.results, 1):
            lines.append(f"\n{i}. {r.title}")
            lines.append(f"   {r.url}")
            if r.snippet:
                lines.append(f"   {r.snippet[:200]}")
        return "\n".join(lines)


# ──────────────────────────────────────────────
# Abstract provider
# ──────────────────────────────────────────────

class BaseSearchProvider(ABC):
    """Abstract base for all search providers."""

    @property
    @abstractmethod
    def name(self) -> str: ...

    @abstractmethod
    async def search(self, query: str, max_results: int) -> list[SearchResult]: ...


# ──────────────────────────────────────────────
# DuckDuckGo provider (free, no API key)
# ──────────────────────────────────────────────

class DuckDuckGoProvider(BaseSearchProvider):
    """
    Free web search using DuckDuckGo.
    No API key required.

    Install: pip install duckduckgo-search
    """

    @property
    def name(self) -> str:
        return "DuckDuckGo"

    async def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
        return await asyncio.get_event_loop().run_in_executor(
            None, self._search_sync, query, max_results
        )

    def _search_sync(self, query: str, max_results: int) -> list[SearchResult]:
        try:
            from ddgs import DDGS
        except ImportError:
            raise RuntimeError(
                "ddgs not installed. "
                "Run: pip install ddgs"
            )

        results = []
        with DDGS() as ddgs:
            for r in ddgs.text(query, max_results=max_results):
                results.append(SearchResult(
                    title=r.get("title", ""),
                    url=r.get("href", ""),
                    snippet=r.get("body", ""),
                ))
        return results


# ──────────────────────────────────────────────
# Tavily provider (better results, needs API key)
# ──────────────────────────────────────────────

class TavilyProvider(BaseSearchProvider):
    """
    AI-optimised search using Tavily API.
    Returns clean, LLM-friendly summaries.

    Install: pip install tavily-python
    Set: TAVILY_API_KEY in .env
    """

    def __init__(self, api_key: str) -> None:
        self._api_key = api_key

    @property
    def name(self) -> str:
        return "Tavily"

    async def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
        return await asyncio.get_event_loop().run_in_executor(
            None, self._search_sync, query, max_results
        )

    def _search_sync(self, query: str, max_results: int) -> list[SearchResult]:
        try:
            from tavily import TavilyClient
        except ImportError:
            raise RuntimeError(
                "tavily-python not installed. Run: pip install tavily-python"
            )

        client = TavilyClient(api_key=self._api_key)
        response = client.search(query=query, max_results=max_results)
        results = []
        for r in response.get("results", []):
            results.append(SearchResult(
                title=r.get("title", ""),
                url=r.get("url", ""),
                snippet=r.get("content", ""),
            ))
        return results


# ──────────────────────────────────────────────
# SerpAPI provider (Google results, needs API key)
# ──────────────────────────────────────────────

class SerpAPIProvider(BaseSearchProvider):
    """
    Google search results via SerpAPI.

    Install: pip install google-search-results
    Set: SERPAPI_API_KEY in .env
    """

    def __init__(self, api_key: str) -> None:
        self._api_key = api_key

    @property
    def name(self) -> str:
        return "SerpAPI"

    async def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
        return await asyncio.get_event_loop().run_in_executor(
            None, self._search_sync, query, max_results
        )

    def _search_sync(self, query: str, max_results: int) -> list[SearchResult]:
        try:
            from serpapi import GoogleSearch
        except ImportError:
            raise RuntimeError(
                "google-search-results not installed. "
                "Run: pip install google-search-results"
            )

        search = GoogleSearch({
            "q":       query,
            "num":     max_results,
            "api_key": self._api_key,
        })
        data    = search.get_dict()
        results = []
        for r in data.get("organic_results", [])[:max_results]:
            results.append(SearchResult(
                title=r.get("title", ""),
                url=r.get("link", ""),
                snippet=r.get("snippet", ""),
            ))
        return results


# ──────────────────────────────────────────────
# Web Search — main interface
# ──────────────────────────────────────────────

class WebSearch:
    """
    Web search tool for JARVIS.

    Automatically selects the best available provider:
    1. Tavily (if TAVILY_API_KEY set)
    2. SerpAPI (if SERPAPI_API_KEY set)
    3. DuckDuckGo (always available, no key needed)
    """

    def __init__(self, provider: BaseSearchProvider | None = None) -> None:
        self._provider = provider or self._auto_select_provider()
        logger.info(f"WebSearch ready | provider={self._provider.name}")

    # ──────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────

    async def search(
        self,
        query:       str,
        max_results: int = 5,
    ) -> SearchResponse:
        """
        Search the web for a query.

        Args:
            query:       Search query string.
            max_results: Maximum number of results to return.

        Returns:
            SearchResponse with results list.
        """
        if not query or not query.strip():
            return SearchResponse(
                query=query,
                success=False,
                error="Empty search query.",
            )

        logger.info(f"WebSearch: {query!r} via {self._provider.name}")

        try:
            results = await self._provider.search(query.strip(), max_results)
            logger.info(f"WebSearch: {len(results)} results for {query!r}")
            return SearchResponse(
                query=query,
                results=results,
                provider=self._provider.name,
                success=True,
            )
        except Exception as e:
            logger.error(f"WebSearch error: {e}")

            # Try DuckDuckGo fallback if primary provider failed
            if not isinstance(self._provider, DuckDuckGoProvider):
                logger.info("Falling back to DuckDuckGo...")
                try:
                    fallback = DuckDuckGoProvider()
                    results  = await fallback.search(query, max_results)
                    return SearchResponse(
                        query=query,
                        results=results,
                        provider=f"DuckDuckGo (fallback from {self._provider.name})",
                        success=True,
                    )
                except Exception as e2:
                    logger.error(f"DuckDuckGo fallback also failed: {e2}")

            return SearchResponse(
                query=query,
                provider=self._provider.name,
                success=False,
                error=str(e),
            )

    def set_provider(self, provider: BaseSearchProvider) -> None:
        """Switch to a different search provider at runtime."""
        self._provider = provider
        logger.info(f"WebSearch provider switched to {provider.name}")

    # ──────────────────────────────────────────
    # Provider auto-selection
    # ──────────────────────────────────────────

    def _auto_select_provider(self) -> BaseSearchProvider:
        """
        Select the best available provider based on .env API keys.

        Priority: Tavily > SerpAPI > DuckDuckGo
        """
        from config import settings

        # Check for Tavily
        tavily_key = getattr(settings, "tavily_api_key", "") or ""
        if tavily_key:
            logger.info("WebSearch: using Tavily provider")
            return TavilyProvider(api_key=tavily_key)

        # Check for SerpAPI
        serp_key = getattr(settings, "serpapi_api_key", "") or ""
        if serp_key:
            logger.info("WebSearch: using SerpAPI provider")
            return SerpAPIProvider(api_key=serp_key)

        # Default: DuckDuckGo
        logger.info("WebSearch: using DuckDuckGo (free, no key needed)")
        return DuckDuckGoProvider()
