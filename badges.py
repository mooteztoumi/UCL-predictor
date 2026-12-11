"""Looks up a club crest image via Wikipedia's public MediaWiki API - no key,
no registration, no per-term restriction.

This replaces an earlier TheSportsDB-based implementation. That one was
never actually tested against the live internet (built in a sandbox with no
internet access) and once deployed, every single club came back without a
crest. Checking TheSportsDB's own current docs explained why: their free v1
API key now restricts searchteams.php to the one example team "Arsenal"
only - not a bug in our key or query, a real platform limitation. Wikipedia
has no such restriction and its API has been stable for well over a decade,
so it's a safer bet here, but it still needs a live connection to resolve -
this was again built without internet access, so verify it after deploying.
"""
import requests

API_URL = "https://en.wikipedia.org/w/api.php"
# Wikipedia asks every API client to identify itself with a descriptive
# User-Agent (https://meta.wikimedia.org/wiki/User-Agent_policy) - requests
# without one are sometimes throttled or blocked outright.
HEADERS = {"User-Agent": "ucl-predictor/1.0 (personal portfolio project)"}

# A plain "<team> football club" search mismatches for a few names (city
# pages, ambiguous short names, etc.) - override those with a query that
# resolves to the right Wikipedia article.
SEARCH_OVERRIDES = {
    "Inter Milan": "Inter Milan football club",
    "Napoli": "SSC Napoli",
    "Union": "Union Saint-Gilloise",
    "Como": "Como 1907",
    "Viking": "Viking FK",
    "Union Saint-Gilloise": "Royale Union Saint-Gilloise",
    "Sporting CP": "Sporting CP football",
    "Bodo/Glimt": "FK Bodo/Glimt",
    "Slavia Praha": "SK Slavia Prague",
    "PSG": "Paris Saint-Germain F.C.",
    "Inter": "Inter Milan football club",
}


def get_badge_url(team_name: str, timeout: float = 4.0) -> str | None:
    query = SEARCH_OVERRIDES.get(team_name, f"{team_name} football club")
    try:
        # Step 1: resolve the best-matching Wikipedia article title for
        # this query (handles name variants/spelling without us having to
        # hand-map all ~95 teams to an exact title).
        resp = requests.get(API_URL, params={
            "action": "opensearch", "search": query, "limit": 1,
            "namespace": 0, "format": "json",
        }, timeout=timeout, headers=HEADERS)
        resp.raise_for_status()
        titles = resp.json()[1]
        if not titles:
            return None
        title = titles[0]

        # Step 2: fetch that article's page image - for a football club's
        # page this is reliably its crest/badge.
        resp = requests.get(API_URL, params={
            "action": "query", "titles": title, "prop": "pageimages",
            "format": "json", "pithumbsize": 200,
        }, timeout=timeout, headers=HEADERS)
        resp.raise_for_status()
        pages = resp.json().get("query", {}).get("pages", {})
        for page in pages.values():
            thumb = (page.get("thumbnail") or {}).get("source")
            if thumb:
                return thumb
        return None
    except Exception:
        return None
