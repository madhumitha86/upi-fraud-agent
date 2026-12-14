"""Generate synthetic UPI-style transactions with labelled fraud.

No real people, accounts or banks: every VPA, merchant and device id is made up, and the
random seed makes the data the same on every run. Generating the data ourselves (instead of
using a real dataset) means every fraud has a known label, so precision and recall are real.

What is in it:
  * Normal behaviour: each user has a home city, a typical spend, usual hours, a few regular
    payees and one phone. Salary-day and Diwali spikes are included on purpose, so the
    detector also has to cope with legitimate unusual activity.
  * Five fraud scenarios, each a pattern Indian banks and NPCI warn about:
      account_takeover  - new device, burst of transfers to new payees, often at night
      collect_scam      - fake "refund"/"KYC" collect request from a new payee, approved by the victim
      test_then_big     - Rs 1-2 test payment to a new payee, then a large payment minutes later
      fake_merchant     - a brand-new merchant suddenly paid by many first-time customers
      mule_cashout      - account receives many P2P credits, then forwards them quickly
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

HISTORY_START = pd.Timestamp("2026-09-01")  # first month = history the detector learns from
ANALYSIS_START = pd.Timestamp("2026-10-01")  # Oct-Nov = the period shown and evaluated
END = pd.Timestamp("2026-12-01")
DIWALI = pd.Timestamp("2026-11-08")

CITIES = {
    "Mumbai": "Maharashtra", "Pune": "Maharashtra", "Bengaluru": "Karnataka", "Chennai": "Tamil Nadu",
    "Hyderabad": "Telangana", "Delhi": "Delhi", "Kolkata": "West Bengal", "Ahmedabad": "Gujarat",
    "Jaipur": "Rajasthan", "Lucknow": "Uttar Pradesh", "Kochi": "Kerala", "Indore": "Madhya Pradesh",
}
# category: (share of merchants, median ticket in Rs)
CATEGORIES = {
    "Grocery": (0.22, 450), "Food delivery": (0.14, 350), "Fuel": (0.08, 1200),
    "Utilities": (0.08, 1500), "Mobile recharge": (0.08, 300), "Pharmacy": (0.08, 500),
    "Fashion": (0.10, 1800), "Electronics": (0.07, 6000), "Travel": (0.07, 3500),
    "Gaming": (0.08, 400),
}
NAME_A = ["Shree", "Sai", "New", "Royal", "Green", "Star", "Lakshmi", "City", "Ganesh", "Metro",
          "Krishna", "Om", "Balaji", "Super", "Daily", "Prime", "Annapurna", "Sunrise"]
NAME_B = {
    "Grocery": ["Kirana", "Provisions", "Mart", "Supermarket"], "Food delivery": ["Kitchen", "Biryani", "Tiffins", "Cafe"],
    "Fuel": ["Fuels", "Petroleum", "Service Station"], "Utilities": ["Power", "Gas Agency", "Broadband"],
    "Mobile recharge": ["Recharge Point", "Telecom", "Mobiles"], "Pharmacy": ["Medicals", "Pharma", "Chemists"],
    "Fashion": ["Textiles", "Fashions", "Boutique"], "Electronics": ["Electronics", "Digital", "Appliances"],
    "Travel": ["Travels", "Tours", "Holidays"], "Gaming": ["Games", "Play Zone", "eSports"],
}
HANDLES = ["@okpay", "@ybl-demo", "@upidemo", "@paydemo"]  # deliberately not real PSP handles

COLUMNS = [
    "txn_id", "timestamp", "payer_vpa", "payee_vpa", "payee_name", "payee_type", "merchant_category",
    "amount_inr", "txn_type", "device_id", "city", "state", "status", "is_fraud", "fraud_scenario", "incident_id",
]


@dataclass
class GenConfig:
    n_users: int = 2500
    n_merchants: int = 350
    seed: int = 7
    fraud_events: int = 140  # number of fraud incidents (each can be several transactions)


def generate(config: GenConfig | None = None) -> pd.DataFrame:
    cfg = config or GenConfig()
    rng = np.random.default_rng(cfg.seed)
    rows: list[tuple] = []

    # ---- merchants
    cats = list(CATEGORIES)
    shares = np.array([CATEGORIES[c][0] for c in cats])
    merchants = []
    for i in range(cfg.n_merchants):
        cat = cats[rng.choice(len(cats), p=shares / shares.sum())]
        name = f"{rng.choice(NAME_A)} {rng.choice(NAME_B[cat])}"
        city = rng.choice(list(CITIES))
        merchants.append({"vpa": f"m{i:04d}{HANDLES[i % len(HANDLES)]}", "name": name, "cat": cat, "city": city})
    merch_by_city: dict[str, list[int]] = {}
    for idx, m in enumerate(merchants):
        merch_by_city.setdefault(m["city"], []).append(idx)

    # ---- users
    city_names = list(CITIES)
    users = []
    for i in range(cfg.n_users):
        city = city_names[rng.integers(len(city_names))]
        local = merch_by_city.get(city) or list(range(len(merchants)))
        fav_merchants = rng.choice(local, size=min(len(local), rng.integers(4, 10)), replace=False).tolist()
        fav_merchants += rng.choice(len(merchants), size=2, replace=False).tolist()  # online shops
        users.append({
            "vpa": f"u{i:05d}{HANDLES[(i * 7) % len(HANDLES)]}",
            "city": city,
            "rate": float(rng.gamma(2.0, 0.35)),  # txns per day
            "spend": float(rng.lognormal(np.log(1.0), 0.45)),  # personal multiplier on tickets
            "night_owl": rng.random() < 0.06,
            "device": f"dev-{rng.integers(16**8):08x}",
            "merchants": fav_merchants,
            "friends": [],
        })
    for i, u in enumerate(users):
        u["friends"] = rng.choice(len(users), size=rng.integers(2, 7), replace=False).tolist()

    # ---- normal behaviour, day by day
    days = pd.date_range(HISTORY_START, END - pd.Timedelta(days=1), freq="D")
    for day in days:
        festive = 1.0 + 1.6 * np.exp(-((day - DIWALI).days ** 2) / 8.0)  # build-up around Diwali
        payday = 1.35 if day.day in (1, 2) else 1.0
        for ui, u in enumerate(users):
            n = rng.poisson(u["rate"] * festive * payday)
            if n == 0:
                continue
            if rng.random() < 0.0015:  # a legit phone change now and then
                u["device"] = f"dev-{rng.integers(16**8):08x}"
            for _ in range(n):
                ts = day + _random_time(rng, u["night_owl"])
                r = rng.random()
                if r < 0.68:  # pay a merchant
                    if rng.random() < 0.9 or festive > 1.5:
                        mi = int(rng.choice(u["merchants"])) if rng.random() < 0.85 else int(rng.integers(len(merchants)))
                    else:
                        mi = int(rng.integers(len(merchants)))
                    m = merchants[mi]
                    base = CATEGORIES[m["cat"]][1] * (1.5 if festive > 1.5 and m["cat"] in ("Fashion", "Electronics") else 1)
                    amt = _amount(rng, base * u["spend"])
                    rows.append(_row(ts, u, m["vpa"], m["name"], "P2M", m["cat"], amt, "PAY", u["device"]))
                else:  # pay a person
                    if rng.random() < 0.9:
                        fi = int(rng.choice(u["friends"]))
                    else:
                        fi = int(rng.integers(len(users)))  # first payment to someone new: legit
                    f = users[fi]
                    amt = _amount(rng, 900 * u["spend"] * (2.5 if day.day in (1, 2, 3) else 1))  # rent / splits
                    txn_type = "COLLECT" if rng.random() < 0.05 else "PAY"
                    rows.append(_row(ts, u, f["vpa"], f"Person {fi:05d}", "P2P", "P2P transfer", amt, txn_type, u["device"]))
                if rng.random() < 0.01:  # wrong PIN, then retry
                    rows[-1] = rows[-1][:-4] + ("FAILED",) + rows[-1][-3:]

    # ---- fraud incidents, spread over the whole period (history ones are used to tune the threshold)
    scenarios = ["account_takeover", "collect_scam", "test_then_big", "fake_merchant", "mule_cashout"]
    weights = np.array([0.30, 0.26, 0.20, 0.08, 0.16])
    span_seconds = int((END - HISTORY_START).total_seconds()) - 3 * 86400
    mule_counter = 0
    for k in range(cfg.fraud_events):
        scenario = scenarios[rng.choice(len(scenarios), p=weights)]
        inc = f"F{k + 1:03d}"
        start = HISTORY_START + pd.Timedelta(seconds=int(rng.integers(span_seconds)))
        if k == cfg.fraud_events - 1:  # always one fake-merchant spike in the last week, for the demo
            scenario, start = "fake_merchant", pd.Timestamp("2026-11-25 09:00")
        victim = users[int(rng.integers(len(users)))]
        if scenario == "account_takeover":
            device = f"dev-{rng.integers(16**8):08x}"
            if rng.random() < 0.55:  # attackers like the small hours
                start = start.normalize() + pd.Timedelta(hours=int(rng.integers(0, 5)), minutes=int(rng.integers(60)))
            n_mules = int(rng.integers(1, 4))
            mules = [f"x{mule_counter + j:04d}@paydemo" for j in range(n_mules)]
            mule_counter += n_mules
            ts = start
            if rng.random() < 0.5:  # a couple of wrong PIN tries first
                for _ in range(int(rng.integers(1, 3))):
                    rows.append(_row(ts, victim, mules[0], "Unknown", "P2P", "P2P transfer", float(rng.integers(5000, 20000)), "PAY", device, "FAILED", 1, scenario, inc))
                    ts += pd.Timedelta(seconds=int(rng.integers(20, 90)))
            for _ in range(int(rng.integers(3, 8))):
                amt = float(rng.integers(4, 50)) * 1000 - float(rng.integers(0, 999))
                rows.append(_row(ts, victim, str(rng.choice(mules)), "Unknown", "P2P", "P2P transfer", amt, "PAY", device, "SUCCESS", 1, scenario, inc))
                ts += pd.Timedelta(seconds=int(rng.integers(40, 240)))
        elif scenario == "collect_scam":
            fake = f"x{mule_counter:04d}@paydemo"
            mule_counter += 1
            label = str(rng.choice(["Refund Desk", "KYC Update", "Prize Claim", "Electricity Board"]))
            ts = start
            for _ in range(int(rng.integers(1, 3))):
                amt = float(rng.choice([2999, 4999, 9999, 14999, 24999, 49999]))
                rows.append(_row(ts, victim, fake, label, "P2P", "P2P transfer", amt, "COLLECT", victim["device"], "SUCCESS", 1, scenario, inc))
                ts += pd.Timedelta(minutes=int(rng.integers(3, 25)))
        elif scenario == "test_then_big":
            fake = f"x{mule_counter:04d}@paydemo"
            mule_counter += 1
            ts = start
            for amt in (1.0, float(rng.choice([1, 2]))):
                rows.append(_row(ts, victim, fake, "Unknown", "P2P", "P2P transfer", amt, "PAY", victim["device"], "SUCCESS", 1, scenario, inc))
                ts += pd.Timedelta(seconds=int(rng.integers(30, 180)))
            for _ in range(int(rng.integers(1, 3))):
                amt = float(rng.integers(8, 60)) * 1000 - 1
                rows.append(_row(ts, victim, fake, "Unknown", "P2P", "P2P transfer", amt, "PAY", victim["device"], "SUCCESS", 1, scenario, inc))
                ts += pd.Timedelta(minutes=int(rng.integers(2, 15)))
        elif scenario == "fake_merchant":
            vpa = f"fm{k:03d}@paydemo"
            cat = str(rng.choice(["Electronics", "Gaming", "Travel", "Fashion"]))
            name = f"{rng.choice(NAME_A)} {rng.choice(NAME_B[cat])} Deals"
            for _ in range(int(rng.integers(25, 60))):  # many first-time customers within ~2 days
                ts = start + pd.Timedelta(minutes=int(rng.integers(0, 48 * 60)))
                cust = users[int(rng.integers(len(users)))]
                amt = float(rng.choice([999, 1499, 1999, 2499, 3999, 4999]))
                rows.append(_row(ts, cust, vpa, name, "P2M", cat, amt, "PAY", cust["device"], "SUCCESS", 1, scenario, inc))
        else:  # mule_cashout: many credits in, then quick transfers out
            mule = users[int(rng.integers(len(users)))]
            out_to = f"x{mule_counter:04d}@paydemo"
            mule_counter += 1
            total = 0.0
            ts = start
            for _ in range(int(rng.integers(6, 14))):
                sender = users[int(rng.integers(len(users)))]
                amt = float(rng.integers(2, 15)) * 1000
                total += amt
                rows.append(_row(ts, sender, mule["vpa"], "Person", "P2P", "P2P transfer", amt, "PAY", sender["device"], "SUCCESS", 1, scenario, inc))
                ts += pd.Timedelta(minutes=int(rng.integers(5, 40)))
            while total > 1000:
                amt = min(total, float(rng.integers(20, 50)) * 1000)
                total -= amt
                ts += pd.Timedelta(minutes=int(rng.integers(1, 10)))
                rows.append(_row(ts, mule, out_to, "Unknown", "P2P", "P2P transfer", amt, "PAY", mule["device"], "SUCCESS", 1, scenario, inc))

    df = pd.DataFrame(rows, columns=COLUMNS[1:])
    df = df[df["timestamp"] < END].sort_values("timestamp", kind="stable").reset_index(drop=True)
    df.insert(0, "txn_id", [f"T{i:07d}" for i in range(1, len(df) + 1)])
    df["amount_inr"] = df["amount_inr"].round(2)
    return df


def _random_time(rng: np.random.Generator, night_owl: bool) -> pd.Timedelta:
    if night_owl and rng.random() < 0.35:
        hour = float(rng.choice([22, 23, 0, 1, 2])) + rng.random()
    elif rng.random() < 0.03:  # early travel, night shifts, milk and newspaper bills
        hour = rng.random() * 6
    else:
        hour = float(np.clip(rng.normal(15, 3.8), 6, 23.98))
    return pd.Timedelta(seconds=int(hour * 3600) % 86400)


def _amount(rng: np.random.Generator, median: float) -> float:
    return float(max(10.0, round(rng.lognormal(np.log(median), 0.7), 0)))


def _row(ts, user, payee_vpa, payee_name, payee_type, category, amount, txn_type, device,
         status="SUCCESS", is_fraud=0, scenario="none", incident=""):
    return (ts, user["vpa"], payee_vpa, payee_name, payee_type, category, float(amount), txn_type, device,
            user["city"], CITIES[user["city"]], status, is_fraud, scenario, incident)


if __name__ == "__main__":
    import time

    t = time.time()
    data = generate()
    print(f"{len(data):,} rows in {time.time() - t:.1f}s")
    print(data["fraud_scenario"].value_counts())
