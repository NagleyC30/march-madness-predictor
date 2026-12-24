# cbbd.py — CollegeBasketballData.com (CBBD) API client + team-name matching.
#
# BOB's live data source for the schedule, final scores and betting lines. It
# replaces the old Barttorvik schedule-page HTML scraping (weekly_slate.py), which
# broke whenever the page layout or Cloudflare changed. CBBD is a real JSON API
# with a free key.
#
#   GET /games  ?startDateRange&endDateRange  -> schedule + scores (<=3000 games)
#   GET /lines  ?startDateRange&endDateRange  -> spread / total / moneylines
#   GET /teams  ?season                       -> team names (for matching)
#
# Ratings still come from Barttorvik's published team_results.csv (a file
# download, not a page scrape), because the model was trained on those columns.
# So every CBBD team name has to be mapped onto a Barttorvik TEAM name. That's
# TeamMatcher below: exact name, then known aliases, then a punctuation/"State"-
# insensitive key. Anything it can't place is reported, never guessed.
#
# Auth: Bearer key from https://collegebasketballdata.com/key, read from the
# CBBD_API_KEY env var (GitHub Actions secret) or a gitignored `.cbbd_key` file.
#
# Field names follow the CBBD SDK schema (camelCase on the wire). Every field is
# read through _g(), which also accepts snake_case, so a casing surprise on the
# first live run degrades gracefully. Run `python cbbd.py --probe` to dump the
# real response shape.

import json
import os
import re
import sys
import time
import unicodedata
from datetime import date, datetime, time as dtime, timedelta, timezone
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo

import pandas as pd

BASE_URL = "https://api.collegebasketballdata.com"
ET = ZoneInfo("America/New_York")
# CBBD sits behind Cloudflare, which rejects urllib's default User-Agent.
USER_AGENT = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
              "(KHTML, like Gecko) Chrome/124.0 Safari/537.36")
# One representative line per game, in this order of preference.
PROVIDER_PREF = ["consensus", "Draft Kings", "DraftKings", "ESPN Bet", "Bovada",
                 "William Hill (US)", "Caesars"]

GAME_COLUMNS = ["game_id", "season", "season_type", "date", "tip_et", "start_utc",
                "neutral", "conf_game", "tournament", "status",
                "home_cbbd", "away_cbbd", "home_points", "away_points"]
LINE_COLUMNS = ["game_id", "spread_home", "spread_open", "total", "ml_home", "ml_away",
                "provider"]


# ──────────────────────────────────────────────────────────────
# AUTH + HTTP
# ──────────────────────────────────────────────────────────────

def get_key(required=True):
    """CBBD key from CBBD_API_KEY or a `.cbbd_key` file (repo root or home)."""
    key = os.environ.get("CBBD_API_KEY", "").strip()
    if key:
        return key
    for p in (".cbbd_key", os.path.join(os.path.expanduser("~"), ".cbbd_key")):
        if os.path.exists(p):
            with open(p) as f:
                k = f.read().strip()
            if k:
                return k
    if not required:
        return None
    raise SystemExit(
        "No CBBD API key found. Get a free one at "
        "https://collegebasketballdata.com/key, then either:\n"
        "  set CBBD_API_KEY=<key>      (env var / GitHub Actions secret), or\n"
        "  echo <key> > .cbbd_key      (gitignored file in the repo root)")


class CBBDError(RuntimeError):
    pass


def _retry_after(err, default, cap=60):
    """Seconds the server asked us to wait (its Retry-After header), capped."""
    try:
        return min(max(int(err.headers.get("Retry-After")), 1), cap)
    except (TypeError, ValueError, AttributeError):
        return default


def api_get(path, params, key, retries=3, timeout=60):
    """GET a CBBD endpoint and return parsed JSON. Clear errors on 401/429."""
    url = f"{BASE_URL}{path}?{urlencode({k: v for k, v in params.items() if v is not None})}"
    req = Request(url, headers={"Authorization": f"Bearer {key}",
                                "Accept": "application/json",
                                "User-Agent": USER_AGENT})
    last = None
    for attempt in range(retries):
        try:
            with urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read())
        except HTTPError as e:              # noqa: PERF203
            if e.code == 401:
                raise CBBDError("CBBD returned 401: the API key is missing or invalid.")
            if e.code == 429:           # too many calls at once, or the month's quota
                if attempt == retries - 1:
                    raise CBBDError("CBBD returned 429: too many requests just now, or "
                                    "the monthly quota is used up.")
                time.sleep(_retry_after(e, 10 * (attempt + 1)))
                continue
            last = e
        except URLError as e:
            last = e
        if attempt < retries - 1:
            time.sleep(2 * (attempt + 1))
    raise CBBDError(f"CBBD request failed after {retries} tries: {url} ({last})")


def _g(d, *names, default=None):
    """First present, non-null value among camelCase/snake_case spellings."""
    for n in names:
        if isinstance(d, dict) and d.get(n) is not None:
            return d[n]
    return default


def _range_params(start, end):
    """ET calendar days [start, end] -> the UTC timestamps CBBD filters on."""
    lo = datetime.combine(start, dtime(0, 0), tzinfo=ET).astimezone(timezone.utc)
    hi = datetime.combine(end + timedelta(days=1), dtime(0, 0), tzinfo=ET) \
        .astimezone(timezone.utc) - timedelta(seconds=1)
    fmt = "%Y-%m-%dT%H:%M:%SZ"
    return {"startDateRange": lo.strftime(fmt), "endDateRange": hi.strftime(fmt)}


# ──────────────────────────────────────────────────────────────
# GAMES + LINES
# ──────────────────────────────────────────────────────────────

def _parse_start(v):
    """CBBD startDate (ISO, UTC) -> aware datetime, or None."""
    if not v:
        return None
    s = str(v).replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def normalize_games(raw):
    """CBBD /games JSON -> one tidy row per game (CBBD team names). Pure."""
    rows = []
    for g in raw or []:
        gid = _g(g, "id", "gameId", "game_id")
        home = _g(g, "homeTeam", "home_team")
        away = _g(g, "awayTeam", "away_team")
        start = _parse_start(_g(g, "startDate", "start_date"))
        if gid is None or not home or not away or start is None:
            continue
        local = start.astimezone(ET)
        tbd = bool(_g(g, "startTimeTbd", "start_time_tbd", default=False))
        hp, ap = _g(g, "homePoints", "home_points"), _g(g, "awayPoints", "away_points")
        rows.append({
            "game_id": f"cbbd:{gid}",
            "season": _g(g, "season"),
            "season_type": str(_g(g, "seasonType", "season_type", default="")).lower(),
            "date": local.date().isoformat(),
            "tip_et": "" if tbd else local.strftime("%I:%M %p"),
            "start_utc": start.astimezone(timezone.utc).isoformat(timespec="minutes"),
            "neutral": bool(_g(g, "neutralSite", "neutral_site", default=False)),
            "conf_game": bool(_g(g, "conferenceGame", "conference_game", default=False)),
            "tournament": _g(g, "tournament", default="") or "",
            "status": str(_g(g, "status", default="")).lower(),
            "home_cbbd": str(home).strip(), "away_cbbd": str(away).strip(),
            "home_points": None if hp is None else int(hp),
            "away_points": None if ap is None else int(ap),
        })
    return pd.DataFrame(rows, columns=GAME_COLUMNS)


def is_final(row):
    """A game counts as played once CBBD says final (or, if the status field is
    missing, once both scores are in)."""
    st = str(row.get("status", "")).lower()
    has_score = pd.notna(row.get("home_points")) and pd.notna(row.get("away_points"))
    if st:
        return st == "final" and has_score
    return has_score


def is_void(row):
    return str(row.get("status", "")).lower() in ("postponed", "cancelled", "canceled")


def _pick_line(lines):
    if not lines:
        return None
    by = {}
    for ln in lines:
        by.setdefault(_g(ln, "provider", default="?"), ln)
    for p in PROVIDER_PREF:
        if p in by:
            return by[p]
    return lines[0]


def normalize_lines(raw):
    """CBBD /lines JSON -> one representative line per game. Spread is from the
    home side (negative = home favored). Pure."""
    rows = []
    for g in raw or []:
        gid = _g(g, "gameId", "game_id", "id")
        ln = _pick_line(_g(g, "lines", default=[]) or [])
        if gid is None or ln is None:
            continue
        num = lambda v: None if v is None else float(v)   # noqa: E731
        rows.append({
            "game_id": f"cbbd:{gid}",
            "spread_home": num(_g(ln, "spread")),
            "spread_open": num(_g(ln, "spreadOpen", "spread_open")),
            "total": num(_g(ln, "overUnder", "over_under")),
            "ml_home": num(_g(ln, "homeMoneyline", "home_moneyline")),
            "ml_away": num(_g(ln, "awayMoneyline", "away_moneyline")),
            "provider": _g(ln, "provider", default=""),
        })
    return pd.DataFrame(rows, columns=LINE_COLUMNS)


def fetch_games(start, end, key):
    """Games whose tip (ET) falls on days start..end, inclusive."""
    return normalize_games(api_get("/games", _range_params(start, end), key))


def fetch_lines(start, end, key):
    return normalize_lines(api_get("/lines", _range_params(start, end), key))


def fetch_teams(season, key):
    return api_get("/teams", {"season": season}, key)


# ──────────────────────────────────────────────────────────────
# TEAM-NAME MATCHING  (CBBD/ESPN spelling -> Barttorvik TEAM)
# ──────────────────────────────────────────────────────────────

# CBBD (ESPN-style) name -> Barttorvik name, for the ones the normalizer can't
# get. Add to data/team_aliases.csv (cbbd,torvik) to extend without code.
ALIASES = {
    "UConn": "Connecticut", "Ole Miss": "Mississippi", "NC State": "N.C. State",
    "Miami": "Miami FL", "Miami (FL)": "Miami FL", "Miami (OH)": "Miami OH",
    "Miami Ohio": "Miami OH", "UMass": "Massachusetts", "Hawai'i": "Hawaii",
    "App State": "Appalachian St.", "Appalachian State": "Appalachian St.",
    "UL Monroe": "Louisiana Monroe", "ULM": "Louisiana Monroe",
    "Louisiana-Lafayette": "Louisiana", "UL Lafayette": "Louisiana",
    "Omaha": "Nebraska Omaha", "Kansas City": "UMKC", "UT Martin": "Tennessee Martin",
    "Texas A&M-Corpus Christi": "Texas A&M Corpus Chris",
    "Texas A&M Corpus Christi": "Texas A&M Corpus Chris",
    "Texas A&M-Commerce": "East Texas A&M", "SIUE": "SIU Edwardsville",
    "Southern Illinois-Edwardsville": "SIU Edwardsville",
    "IUPUI": "IU Indy", "IU Indianapolis": "IU Indy",
    "Long Island University": "LIU", "Long Island": "LIU", "LIU Brooklyn": "LIU",
    "Grambling": "Grambling St.", "McNeese": "McNeese St.", "Nicholls": "Nicholls St.",
    "Sam Houston": "Sam Houston St.", "Seattle U": "Seattle",
    "St. Thomas-Minnesota": "St. Thomas", "St. Thomas (MN)": "St. Thomas",
    "Loyola Maryland": "Loyola MD", "Loyola (MD)": "Loyola MD",
    "Loyola (Chi)": "Loyola Chicago", "UIC": "Illinois Chicago",
    "Detroit": "Detroit Mercy", "UAlbany": "Albany",
    "College of Charleston": "Charleston", "Florida International": "FIU",
    "Arkansas-Pine Bluff": "Arkansas Pine Bluff", "Bethune-Cookman": "Bethune Cookman",
    "Gardner-Webb": "Gardner Webb", "Cal State Bakersfield": "Cal St. Bakersfield",
    "Cal State Fullerton": "Cal St. Fullerton", "Cal State Northridge": "Cal St. Northridge",
    "CSU Bakersfield": "Cal St. Bakersfield", "CSU Fullerton": "Cal St. Fullerton",
    "CSU Northridge": "Cal St. Northridge", "CSUN": "Cal St. Northridge",
    "California Baptist": "Cal Baptist", "Pitt": "Pittsburgh",
    "Southern Miss": "Southern Miss", "Southern Mississippi": "Southern Miss",
    "UTRGV": "UT Rio Grande Valley", "Purdue Fort Wayne": "Purdue Fort Wayne",
    "Fort Wayne": "Purdue Fort Wayne", "Little Rock": "Little Rock",
    "Arkansas-Little Rock": "Little Rock", "UNC Wilmington": "UNC Wilmington",
    "Saint Mary's (CA)": "Saint Mary's", "St. Mary's": "Saint Mary's",
    "St. Joseph's": "Saint Joseph's", "St. Peter's": "Saint Peter's",
    "Saint John's": "St. John's", "St. Bonaventure": "St. Bonaventure",
    "Mount Saint Mary's": "Mount St. Mary's", "Mt. St. Mary's": "Mount St. Mary's",
    "Southeast Missouri": "Southeast Missouri St.", "SE Missouri St.": "Southeast Missouri St.",
    "Southeast Missouri State": "Southeast Missouri St.",
    "Mississippi Valley State": "Mississippi Valley St.",
    "Prairie View": "Prairie View A&M", "Penn": "Penn", "Pennsylvania": "Penn",
    "Boston U": "Boston University", "BU": "Boston University",
    "Central Connecticut State": "Central Connecticut",
    "Houston Baptist": "Houston Christian", "Queens University": "Queens",
    "Queens (NC)": "Queens", "Tarleton": "Tarleton St.", "UMES": "Maryland Eastern Shore",
    "Maryland-Eastern Shore": "Maryland Eastern Shore", "William & Mary": "William & Mary",
    "East Tennessee State": "East Tennessee St.", "ETSU": "East Tennessee St.",
    "Middle Tennessee State": "Middle Tennessee", "MTSU": "Middle Tennessee",
    "FGCU": "Florida Gulf Coast", "FAU": "Florida Atlantic", "USF": "South Florida",
    "UNCG": "UNC Greensboro", "UNCW": "UNC Wilmington", "UNCA": "UNC Asheville",
    "SFA": "Stephen F. Austin", "Stephen F Austin": "Stephen F. Austin",
    "UCSB": "UC Santa Barbara", "UCSD": "UC San Diego", "Utah Tech": "Utah Tech",
    "Dixie State": "Utah Tech", "Cal Poly SLO": "Cal Poly",
    "Green Bay": "Green Bay", "Milwaukee": "Milwaukee",
    "Southern University": "Southern", "UMass Lowell": "UMass Lowell",
    "Texas-Arlington": "UT Arlington", "UT-Arlington": "UT Arlington",
    "Texas-San Antonio": "UTSA", "Texas-El Paso": "UTEP",
    "N.C. A&T": "North Carolina A&T", "NC A&T": "North Carolina A&T",
    "NC Central": "North Carolina Central", "N.C. Central": "North Carolina Central",
    "Lindenwood": "Lindenwood", "Le Moyne": "Le Moyne", "New Haven": "New Haven",
    "West Georgia": "West Georgia", "Mercyhurst": "Mercyhurst",
    "SE Louisiana": "Southeastern Louisiana", "Brigham Young": "BYU",
    "Wisconsin-Milwaukee": "Milwaukee", "Wisconsin-Green Bay": "Green Bay",
    "Virginia Commonwealth": "VCU", "Central Florida": "UCF",
    "Southern California": "USC", "Louisiana State": "LSU",
    "Southern Methodist": "SMU", "Texas Christian": "TCU",
    "Nevada-Las Vegas": "UNLV", "UNC Asheville": "UNC Asheville",
    "South Carolina Upstate": "USC Upstate",
}
ALIAS_FILE = os.path.join("data", "team_aliases.csv")


def _key(name):
    """Spelling-insensitive key: lowercase, '&'->'and', 'State'->'st', drop
    punctuation and spaces. 'Kansas State' and 'Kansas St.' collide (good);
    'Saint' is left alone because Barttorvik uses both 'Saint' and 'St.'."""
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode()
    s = s.lower().replace("&", " and ")
    s = re.sub(r"\bstate\b", "st", s)
    s = re.sub(r"\buniversity\b|\buniv\b", "", s)
    return re.sub(r"[^a-z0-9]", "", s)


def load_alias_file(path=ALIAS_FILE):
    if not os.path.exists(path):
        return {}
    df = pd.read_csv(path, keep_default_na=False)
    return {r["cbbd"].strip(): r["torvik"].strip() for r in df.to_dict("records")
            if r.get("cbbd") and r.get("torvik")}


class TeamMatcher:
    """Map CBBD team names onto a fixed set of Barttorvik names."""

    def __init__(self, torvik_names, extra_aliases=None):
        self.names = set(torvik_names)
        self.aliases = {**ALIASES, **(extra_aliases or {})}
        by_key = {}
        for n in self.names:
            by_key.setdefault(_key(n), []).append(n)
        self._by_key = {k: v[0] for k, v in by_key.items() if len(v) == 1}
        self.unmatched = set()

    def match(self, name):
        n = str(name).strip()
        if n in self.names:
            return n
        a = self.aliases.get(n)
        if a in self.names:
            return a
        hit = self._by_key.get(_key(n))
        if hit is None and a:
            hit = self._by_key.get(_key(a))
        if hit is None:
            self.unmatched.add(n)
        return hit

    def map_games(self, games):
        """Add home/away Barttorvik names; rows that don't map get None."""
        g = games.copy()
        g["home"] = [self.match(t) for t in g["home_cbbd"]]
        g["away"] = [self.match(t) for t in g["away_cbbd"]]
        return g


# ──────────────────────────────────────────────────────────────

def _probe(argv):
    """`python cbbd.py --probe [YYYY-MM-DD]`: print one day's raw JSON shapes."""
    key = get_key()
    d = date.fromisoformat(argv[0]) if argv else date.today()
    games = api_get("/games", _range_params(d, d), key)
    print(f"/games {d}: {len(games)} games")
    if games:
        print("game keys:", sorted(games[0].keys()))
        print(json.dumps(games[0], indent=2, default=str)[:1500])
    lines = api_get("/lines", _range_params(d, d), key)
    print(f"\n/lines {d}: {len(lines)} games")
    if lines:
        print("line keys:", sorted(lines[0].keys()))
        print(json.dumps(lines[0], indent=2, default=str)[:1200])
    tidy = normalize_games(games)
    print(f"\nnormalized {len(tidy)} games; statuses: {tidy['status'].value_counts().to_dict()}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--probe":
        _probe(sys.argv[2:])
    else:
        print("Usage: python cbbd.py --probe [YYYY-MM-DD]")
