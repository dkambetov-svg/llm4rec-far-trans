"""Feature matrix of L: one row per P2 candidate, everything strictly before t.

Standard library only. This module never opens labels.json. User ID, split name
and group size are not features. See LAMBDARANK.md for the four feature groups.
"""
from collections import Counter, defaultdict
from datetime import date
from statistics import median

from shared.protocol import DATA, starter

from .classical import HALF_LIFE_DAYS

NAN = float("nan")
MIN_BUY_DAYS = 3  # at least two gaps between buy days before an interval is used

FEATURES = (
    # recency
    "days_since_buy", "days_since_sell", "buy_date_rank", "sell_date_rank",
    "is_last_bought", "never_bought", "never_sold",
    # frequency
    "buys_30", "buys_90", "buys_all", "buy_days_30", "buy_days_90", "buy_days_all", "decay30",
    # repeatability
    "asset_share", "median_gap", "recency_to_gap",
    # background
    "cbf", "buyers_30", "buyers_90", "category_share", "p2_rank",
)


def age(day, cutoff):
    days = (date.fromisoformat(cutoff) - date.fromisoformat(day[:10])).days
    if days <= 0:
        raise ValueError("Event on or after the cutoff")
    return days


def recent_buyers(events, cutoff, window):
    """Distinct buyers of every asset during the last `window` days, all clients."""
    buyers = Counter()
    for rows in events.values():
        buyers.update({isin for day, isin, kind in rows
                       if kind == "Buy" and age(day, cutoff) <= window})
    return buyers


def date_ranks(ages):
    """1 = most recent date. Equal dates share a rank, so ISIN order adds nothing."""
    place = {a: n for n, a in enumerate(sorted(set(ages.values())), 1)}
    return {isin: place[a] for isin, a in ages.items()}


def user_rows(row, assets, tokens, buyers30, buyers90):
    """50 feature rows in the P2 order of this user."""
    buys, sells = defaultdict(list), defaultdict(list)
    for day, isin, kind in row["events"]:
        days = age(day, row["cutoff"])
        if kind == "Buy":
            buys[isin].append(days)
        elif kind == "Sell":
            sells[isin].append(days)
    last = {i: min(a) for i, a in buys.items()}
    sold = {i: min(a) for i, a in sells.items()}
    buy_rank, sell_rank = date_ranks(last), date_ranks(sold)
    total = sum(map(len, buys.values()))
    by_category = Counter()
    for isin, ages in buys.items():
        by_category[assets[isin]["assetCategory"]] += len(ages)
    needed = set(row["candidates"]) | buys.keys()
    cbf = starter.content_scores({i: len(buys[i]) for i in sorted(buys)},
                                 {i: tokens[i] for i in sorted(needed)})
    out = []
    for position, isin in enumerate(row["candidates"], 1):
        ages = buys.get(isin, [])
        days = sorted(set(ages))
        gap = (median(b - a for a, b in zip(days, days[1:]))
               if len(days) >= MIN_BUY_DAYS else NAN)
        out.append([float(x) for x in (
            last.get(isin, NAN), sold.get(isin, NAN),
            buy_rank.get(isin, NAN), sell_rank.get(isin, NAN),
            buy_rank.get(isin) == 1, not ages, isin not in sold,
            sum(a <= 30 for a in ages), sum(a <= 90 for a in ages), len(ages),
            sum(a <= 30 for a in days), sum(a <= 90 for a in days), len(days),
            sum(2 ** (-a / HALF_LIFE_DAYS) for a in sorted(ages)),
            len(ages) / total if total else 0, gap, last[isin] / gap if gap == gap else NAN,
            cbf[isin], buyers30[isin], buyers90[isin],
            by_category[assets[isin]["assetCategory"]] / total if total else 0, position)])
    return out


def matrix(meta, rows, assets):
    """Rows of all users in slice order. Group n is rows 50n to 50n + 49."""
    events = starter.scan_recent_events(DATA, meta["cutoff"], assets)
    b30, b90 = (recent_buyers(events, meta["cutoff"], w) for w in (30, 90))
    tokens = {i: starter.tokens(a) for i, a in assets.items()}
    x = []
    for uid, row in rows.items():
        if row["cutoff"] != meta["cutoff"] or len(set(row["candidates"])) != 50:
            raise ValueError("Every group needs one date and 50 different candidates")
        x.extend(user_rows(row, assets, tokens, b30, b90))
    if len(x) != 50 * len(rows) or any(len(r) != len(FEATURES) for r in x):
        raise ValueError("Bad matrix shape")
    return x
