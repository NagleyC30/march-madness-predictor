# bob_pages/extras.py — cached loaders for site_data.py's files, plus logos.
# Every file is optional: a missing one just hides what it feeds.

import html
import json
import os

import pandas as pd
import streamlit as st

from bob_pages.shared import mtime

LIVE = os.path.join("data", "live")


@st.cache_data(max_entries=20)
def _csv(path, stamp):
    # "" stays "" only for text; keep_default_na would turn a team called "NA" into a gap
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def table(name):
    path = os.path.join(LIVE, f"{name}.csv")
    return _csv(path, mtime(path)) if os.path.exists(path) else pd.DataFrame()


def last_run():
    path = os.path.join(LIVE, "status.json")
    try:
        with open(path) as f:
            return json.load(f).get("last_run_utc")
    except (OSError, ValueError):
        return None


def _by_team(name, col):
    t = table(name)
    return dict(zip(t["team"], t[col])) if not t.empty else {}


def logos():
    """team -> logo URL."""
    return {k: v for k, v in _by_team("teams", "logo").items() if isinstance(v, str)}


def poll_ranks():
    return _by_team("polls", "rank")


def tv():
    """game_id -> where to watch."""
    t = table("tv")
    return dict(zip(t["game_id"], t["tv"])) if not t.empty else {}


def logo_img(team, size=26):
    """An <img> tag for st.markdown(..., unsafe_allow_html=True); "" if unknown."""
    url = logos().get(team)
    if not url:
        return ""
    return (f"<img src='{html.escape(url, quote=True)}' alt='' width='{size}' "
            f"height='{size}' style='vertical-align:middle;margin-right:.35rem'>")


def ranked(team):
    """'#8 Florida' while the team is in the AP Top 25."""
    r = poll_ranks().get(team)
    return f"#{int(r)} {team}" if r else team


def _rgb(c):
    return tuple(int(c[i:i + 2], 16) for i in (1, 3, 5))


def pair_colors(a, b, fallback=("#E8590C", "#1C6DD0")):
    """Each team's own colour for a two-bar chart, swapped for its second colour
    when it would vanish on the cream background or match the other team's."""
    t = table("teams")
    if t.empty:
        return list(fallback)
    t = t.set_index("team")

    def usable(c):
        return isinstance(c, str) and len(c) == 7 and sum(_rgb(c)) < 560
    out = []
    for team, spare in zip((a, b), fallback):
        opts = [t.at[team, k] for k in ("color", "color2")] if team in t.index else []
        good = [c for c in opts if usable(c)
                and all(sum(abs(x - y) for x, y in zip(_rgb(c), _rgb(o))) > 120 for o in out)]
        out.append((good + [spare])[0])
    return out
