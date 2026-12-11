"""Looks up a club crest image URL via TheSportsDB's free public API
(test key '3', no registration needed). Returns None on any failure so
callers can fall back to a placeholder - this always needs a real internet
connection (unavailable in the sandbox this was built in, so it's untested
against the live API; verify it works when you first run the app)."""
import requests

SEARCH_URL = "https://www.thesportsdb.com/api/v1/json/3/searchteams.php"

# A few club names search better under a different spelling than our
# canonical name - override those here.
SEARCH_OVERRIDES = {
    "PSG": "Paris Saint-Germain",
    "Inter Milan": "Inter Milan",
    "Bayern Munich": "Bayern Munich",
    "AEK Athens": "AEK Athens",
    "Slavia Prague": "Slavia Praha",
    "Bodo/Glimt": "Bodo Glimt",
}


def get_badge_url(team_name: str, timeout: float = 3.0) -> str | None:
    query = SEARCH_OVERRIDES.get(team_name, team_name)
    try:
        resp = requests.get(SEARCH_URL, params={"t": query}, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        teams = data.get("teams") or []
        if not teams:
            return None
        badge = teams[0].get("strTeamBadge") or teams[0].get("strTeamLogo")
        return badge or None
    except Exception:
        return None
