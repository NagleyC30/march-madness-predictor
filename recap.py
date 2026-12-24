# recap.py — the family league's weekly recap: one week's standings, best call
# and worst miss, as a picture to drop in the family chat. Everyone sees it, so it
# uses names only (never an email) and only games that are over.

import io
import os
import unicodedata
from datetime import date

from PIL import Image, ImageDraw, ImageFont

import league as lg
import slate_contest as sc
from branding import SYSTEM_COLORS

FONTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "fonts")
W, PAD = 1080, 64
CREAM, SAND, INK, SOFT, ORANGE = "#FBF3E4", "#F2E0C4", "#2B1D12", "#7A6552", "#E8590C"
GREEN, RED = "#2B8A3E", "#C92A2A"


# ── What happened ───────────────────────────────────────────────

def weeks(finished):
    """Slates with a finished league game, newest first."""
    return sorted(finished["slate_id"].unique(), reverse=True)


def _call(finished, picks, who, right):
    """The boldest family pick that was right (or wrong): the one BOB gave the
    least chance. {'names', 'pick', 'beat', 'chance'} or None."""
    games = {g.game_id: g for g in finished.itertuples()}
    calls = {}
    for p in picks.itertuples():
        g = games.get(p.game_id)
        if g is None or p.player not in who or (p.user_pick == g.result_winner) != right:
            continue
        prob = float(g.model_prob_pick)
        chance = prob if p.user_pick == g.model_pick else 1 - prob
        calls.setdefault((chance, p.game_id, p.user_pick), []).append(who[p.player])
    if not calls:
        return None
    (chance, gid, pick), names = min(calls.items(), key=lambda kv: (kv[0][0], len(kv[1]), kv[0][1]))
    g = games[gid]
    return {"names": sorted(names), "pick": pick, "chance": chance,
            "other": g.away if pick == g.home else g.home}


def build(slate_id, slates, results, bobs, picks, who, since):
    """Everything the picture shows for one week; None if nothing has finished."""
    done = lg.finished_games(slates, results, bobs, since)
    week = done[done["slate_id"] == slate_id]
    if week.empty:
        return None
    over = lg.weeks_over(slates, results)
    start = week["week_start"].iloc[0]
    pts = sc.bob_points(slates, bobs) if sc.has_points(start) else None
    season = done[done["week_start"] <= start]       # an old week shows the season as it stood
    return {"start": start, "end": week["week_end"].iloc[0], "over": slate_id in over,
            "games": len(week), "season_games": len(season), "points": pts is not None,
            "week": lg.standings(week, picks, who, over, pts),
            "season": lg.standings(season, picks, who, over),
            "season_points": lg.standings(season, picks, who, over, pts) if pts is not None else None,
            "best": _call(week, picks, who, True), "worst": _call(week, picks, who, False)}


# ── The picture ─────────────────────────────────────────────────

def _font(size, bold=False):
    return ImageFont.truetype(os.path.join(FONTS, f"Inter-{'Bold' if bold else 'Medium'}.otf"), size)


def _plain(text):
    """Only what the font can draw (no emoji), so a name never shows as a box."""
    text = "".join(c for c in unicodedata.normalize("NFC", str(text)) if ord(c) < 0x250)
    return " ".join(text.split()) or "Player"


def _fit(d, text, font, width):
    if d.textlength(text, font=font) <= width:
        return text
    while text and d.textlength(text + "…", font=font) > width:
        text = text[:-1]
    return text.rstrip() + "…"


def _wrap(d, text, font, width, lines):
    out, line = [], ""
    for word in text.split():
        trial = f"{line} {word}".strip()
        if line and d.textlength(trial, font=font) > width:
            out.append(line)
            line = word
        else:
            line = trial
    out.append(line)
    if len(out) > lines:
        out = out[:lines - 1] + [" ".join(out[lines - 1:])]
    return [_fit(d, x, font, width) for x in out]


def _ball(im, x, y, r):
    """A basketball, drawn large and shrunk so its seams are smooth."""
    k = 4
    n = 2 * r * k
    ball = Image.new("RGB", (n, n), ORANGE)
    d = ImageDraw.Draw(ball)
    pen = 4 * k
    d.line((0, n / 2, n, n / 2), fill=INK, width=pen)
    d.line((n / 2, 0, n / 2, n), fill=INK, width=pen)
    for cx in (-0.12 * n, 1.12 * n):
        d.ellipse((cx - .42 * n, .08 * n, cx + .42 * n, .92 * n), outline=INK, width=pen)
    d.ellipse((0, 0, n - 1, n - 1), outline=INK, width=pen)
    mask = Image.new("L", (n, n), 0)
    ImageDraw.Draw(mask).ellipse((0, 0, n - 1, n - 1), fill=255)
    size = (2 * r, 2 * r)
    im.paste(ball.resize(size, Image.LANCZOS), (x - r, y - r), mask.resize(size, Image.LANCZOS))


def _names(names, fits=lambda text: True):
    names = [_plain(n) for n in names]
    if len(names) > 3:
        return f"{names[0]} and {len(names) - 1} more"
    if len(names) > 1 and not fits(" and ".join([", ".join(names[:-1]), names[-1]])):
        return f"{min(names, key=len)} and {len(names) - 1} more"
    return " and ".join([", ".join(names[:-1]), names[-1]] if len(names) > 1 else names)


def _span(start, end):
    a, b = date.fromisoformat(start), date.fromisoformat(end)
    return f"{a:%B} {a.day} – {'' if a.month == b.month else f'{b:%B} '}{b.day}, {b.year}"


def _winner_line(r, col="Right", unit="right"):
    t = r["week"]
    top = t[(t[col] == t[col].max()) & (t[col] > 0)]
    if top.empty:
        return "Nobody got one right"
    many = len(top) > 1
    verb = ("tied for" if many else "won") if r["over"] else ("lead" if many else "leads")
    return f"{_names(top['Player'])} {verb} the week with {int(top[col].iloc[0])} {unit}"


def draw(r):
    """The recap as PNG bytes."""
    season, rows = r["season"].set_index("Player"), r["week"].to_dict("records")
    sp = r["season_points"].set_index("Player") if r["points"] else None
    cols = [("THIS WEEK", 640), ("SEASON", 910)] if not r["points"] else \
        [("RIGHT", 540), ("POINTS", 670), ("RIGHT", 815), ("POINTS", 945)]
    if r["points"]:                       # the table is led by picks right, like the league
        rows.sort(key=lambda x: (-x["Right"], -x["Points"]))
    row_h, head = 66, 350 + (90 if r["points"] else 0)
    calls = [c for c in ((r["best"], "BEST CALL", GREEN), (r["worst"], "WORST MISS", RED)) if c[0]]
    h = head + row_h * len(rows) + 36 + (244 if calls else 0) + 80
    im = Image.new("RGB", (W, h), CREAM)
    d = ImageDraw.Draw(im)

    d.rectangle((0, 0, W, 14), fill=ORANGE)
    _ball(im, PAD + 46, 104, 46)
    d.text((PAD + 116, 56), "Family league recap", font=_font(54, True), fill=INK)
    d.text((PAD + 116, 122), _span(r["start"], r["end"]) + ("" if r["over"] else " (so far)"),
           font=_font(30), fill=SOFT)
    f = _font(38, True)
    d.text((PAD, 200), _fit(d, _winner_line(r), f, W - 2 * PAD), font=f, fill=ORANGE)
    if r["points"]:
        f = _font(30, True)
        line = "Confidence points: " + _winner_line(r, "Points", "points")
        d.text((PAD, 252), _fit(d, line, f, W - 2 * PAD), font=f, fill=INK)

    y = head - 70
    if r["points"]:
        for label, x in (("THIS WEEK", 605), ("SEASON", 880)):
            d.text((x, y - 38), label, font=_font(24, True), fill=INK, anchor="ma")
    d.text((PAD + 24, y), "PLAYER", font=_font(24, True), fill=SOFT)
    for label, x in cols:
        d.text((x, y), label, font=_font(24, True), fill=SOFT, anchor="ma")
    y = head - 24
    best = max(x["Right"] for x in rows)
    for i, x in enumerate(rows):
        if i % 2 == 0:
            d.rounded_rectangle((PAD, y, W - PAD, y + row_h - 6), 14, fill=SAND)
        mid, name = y + (row_h - 6) / 2, x["Player"]
        left = PAD + 24
        if name in SYSTEM_COLORS:
            d.ellipse((left, mid - 9, left + 18, mid + 9), fill=SYSTEM_COLORS[name])
            left += 32
        f = _font(32, x["Right"] == best and best > 0)
        d.text((left, mid), _fit(d, _plain(name), f, cols[0][1] - 80 - left), font=f, fill=INK, anchor="lm")
        s = season.loc[name]
        if r["points"]:
            vals = [x["Right"], x["Points"], int(s["Right"]), sp.loc[name, "Points"]]
        else:
            vals = [f"{x['Right']} of {r['games']}", f"{int(s['Right'])} of {r['season_games']}"]
        if not x["Picked"]:                # sat the week out, or hadn't joined yet
            vals[:len(vals) // 2] = ["—"] * (len(vals) // 2)
        for (_, cx), v in zip(cols, vals):
            d.text((cx, mid), str(v), font=f, fill=INK, anchor="mm")
        y += row_h

    y += 24
    gap, n = 32, len(calls)
    w = (W - 2 * PAD - gap * (n - 1)) / n if n else 0
    for i, (c, title, color) in enumerate(calls):
        x = PAD + i * (w + gap)
        d.rounded_rectangle((x, y, x + w, y + 220), 18, fill="#FFFFFF", outline=color, width=3)
        d.text((x + 24, y + 22), title, font=_font(24, True), fill=color)
        f = _font(30, True)
        lines = [_fit(d, _names(c["names"], lambda t: d.textlength(t, font=f) <= w - 48), f, w - 48)]
        lines += _wrap(d, f"took {_plain(c['pick'])} over {_plain(c['other'])}", f, w - 48, 2)
        for k, line in enumerate(lines):
            d.text((x + 24, y + 58 + 38 * k), line, font=f, fill=INK)
        d.text((x + 24, y + 178), f"BOB gave that pick a {c['chance']:.0%} chance",
               font=_font(24), fill=SOFT)
    note = "B.O.B. · Betting on Basketball"
    if r["points"]:
        note += "  ·  Points: 10 for your surest pick, down to 1"
    d.text((W / 2, h - 50), note, font=_font(24), fill=SOFT, anchor="mm")
    out = io.BytesIO()
    im.save(out, "PNG", optimize=True)
    return out.getvalue()
