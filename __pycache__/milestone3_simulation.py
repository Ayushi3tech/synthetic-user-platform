"""
Milestone 3 - Product Testing, User Journey Simulation, Large-Scale Experiments, Feedback Analysis
Domain: Banking / Fintech (Kaggle "Bank Customer Churn" dataset, Churn_Modelling.csv)

Covers:
  Task 1: product testing + feature evaluation simulation workflows (features + marketing campaigns)
  Task 2: user journey + decision-making simulation engine (5-stage funnel)
  Task 3: multi-user simulation environment for large-scale experiments (thousands of personas, A/B tests)
  Task 4: capture + analysis of simulated feedback (SQLite store, text analysis, segments, validation)

Run:  python milestone3_simulation.py --csv Churn_Modelling.csv --n 2000 --seed 7
Needs milestone1_synthetic_personas.py in the same folder.
Optional: set ANTHROPIC_API_KEY and use --llm 5 to let Claude write a few feedback comments.
"""
import argparse
import hashlib
import math
import os
import random
import re
import sqlite3
import warnings
from dataclasses import asdict

import pandas as pd

warnings.filterwarnings("ignore")
from milestone1_synthetic_personas import ProfileGenerator, PersonaStore  # noqa: E402

LLM_MODEL = "claude-sonnet-5-5"   # used only for the optional --llm comments
STAGES = ["awareness", "consideration", "trial", "adoption", "retention"]

LEVEL = {"low": 0.0, "medium": 0.5, "high": 1.0, "conservative": 0.0, "balanced": 0.5,
         "aggressive": 1.0, "light": 0.0, "regular": 0.5, "heavy": 1.0, "middle": 0.5}


# ----------------------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------------------
def clip(x, lo=0.0, hi=1.0):
    return max(lo, min(hi, x))


def sigmoid(x):
    return 1 / (1 + math.exp(-x))


def rng_for(*parts):
    """Seeded random generator: same inputs -> same random numbers (repeatable experiments)."""
    seed = int(hashlib.md5("|".join(str(x) for x in parts).encode()).hexdigest()[:8], 16)
    return random.Random(seed)


def traits(p):
    """Turn a persona dict into numeric traits (0-1) that every simulation formula uses."""
    b, d = p["behavior"], p["demographics"]
    t = {k: LEVEL[b[k2]] for k, k2 in [("tech", "tech_savviness"), ("risk", "risk_appetite"),
                                       ("price", "price_sensitivity"), ("usage", "product_usage"),
                                       ("loyalty", "loyalty")]}
    t.update({k: b[k] for k in ["openness", "conscientiousness", "extraversion",
                                "agreeableness", "neuroticism"]})
    t["income"] = LEVEL[d["income_band"]]
    t["age_young"] = clip((65 - d["age"]) / 45)          # 1 = young, 0 = old
    t["low_income"], t["low_risk"] = 1 - t["income"], 1 - t["risk"]
    return t


def preferred_channel(t):
    return "mobile app" if t["tech"] >= 0.8 else "branch visit" if t["tech"] <= 0.2 else "website"


def motivators(t):
    m = []
    if t["neuroticism"] > 0.6 or t["risk"] == 0.0: m.append("security")
    if t["price"] >= 1.0: m.append("low fees")
    if t["tech"] >= 0.8: m.append("convenience")
    if t["extraversion"] > 0.6 and t["tech"] < 0.8: m.append("personal service")
    if t["risk"] == 1.0: m.append("high returns")
    return m or ["trust"]


# ----------------------------------------------------------------------------------------
# Task 1: products / features / campaigns under test
# ----------------------------------------------------------------------------------------
# weights = how strongly each trait drives interest (weights of one feature add up to 1)
FEATURES = {
    "F1": dict(name="Redesigned mobile app", complexity=.3, risk_level=.2, cost_level=0.0,
               weights={"tech": .40, "openness": .20, "age_young": .25, "usage": .15}),
    "F2": dict(name="Zero-fee savings account", complexity=.1, risk_level=.1, cost_level=.1,
               weights={"price": .45, "low_income": .25, "low_risk": .15, "loyalty": .15}),
    "F3": dict(name="AI chatbot assistant", complexity=.4, risk_level=.5, cost_level=0.0,
               weights={"tech": .35, "openness": .30, "age_young": .20, "agreeableness": .15}),
    "F4": dict(name="Cashback credit card", complexity=.3, risk_level=.4, cost_level=.5,
               weights={"price": .30, "usage": .25, "income": .20, "risk": .25}),
    "F5": dict(name="Biometric login", complexity=.3, risk_level=.6, cost_level=0.0,
               weights={"tech": .35, "neuroticism": .30, "openness": .15, "conscientiousness": .20}),
    "F6": dict(name="Instant personal loan", complexity=.4, risk_level=.6, cost_level=.7,
               weights={"risk": .35, "usage": .25, "income": .20, "age_young": .20}),
}

CAMPAIGNS = {
    "C1": dict(name="Save more, pay less", motivator="low fees", channel="website", feature="F2"),
    "C2": dict(name="Your bank in your pocket", motivator="convenience", channel="mobile app", feature="F1"),
    "C3": dict(name="Your money, protected", motivator="security", channel="website", feature="F5"),
    "C4": dict(name="Talk to a real person", motivator="personal service", channel="branch visit", feature="F4"),
    "C5": dict(name="Grow your wealth", motivator="high returns", channel="website", feature="F6"),
}


def interest(t, f):
    return clip(sum(w * t[k] for k, w in f["weights"].items()))


def friction(f):
    return (f["complexity"] + f["risk_level"] + f["cost_level"]) / 3


def main_concern(t, f):
    """The biggest worry this persona has about this feature (used for drop reasons + comments)."""
    if t["neuroticism"] > 0.6 and f["risk_level"] >= 0.3: return "privacy/security"
    if t["price"] >= 1.0 and f["cost_level"] >= 0.3: return "cost"
    if t["tech"] <= 0.5 and f["complexity"] >= 0.4: return "complexity"
    if t["loyalty"] == 0.0 and f["risk_level"] >= 0.3: return "trust"
    return "none"


def likert(score, noise):
    return int(clip(round(1 + 4 * score + noise), 1, 5))


def evaluate_feature(p, t, fid, f, seed):
    """Feature evaluation: one persona rates one feature concept (1-5) and states a concern."""
    r = rng_for(seed, p["persona_id"], fid, "rate")
    it = interest(t, f)
    rating = likert(it, r.gauss(0, 0.35))
    return {"persona_id": p["persona_id"], "feature_id": fid, "feature": f["name"],
            "interest": round(it, 3), "rating": rating, "would_use": rating >= 4,
            "concern": main_concern(t, f)}


def click_prob(t, c):
    top = motivators(t)
    appeal = 1.0 if c["motivator"] == top[0] else 0.5 if c["motivator"] in top else 0.1
    chan = 1.0 if c["channel"] == preferred_channel(t) else 0.4
    return clip(0.03 + 0.35 * appeal + 0.12 * chan + 0.10 * t["extraversion"])


def respond_campaign(p, t, cid, c, seed):
    """Marketing test: does the persona click, and does the click turn into a sign-up?"""
    r = rng_for(seed, p["persona_id"], cid, "campaign")
    pc = click_prob(t, c)
    pconv = pc * (0.3 + 0.7 * interest(t, FEATURES[c["feature"]]))
    clicked = r.random() < pc
    return {"persona_id": p["persona_id"], "campaign_id": cid, "campaign": c["name"],
            "p_click": round(pc, 3), "clicked": clicked,
            "converted": clicked and r.random() < (0.3 + 0.7 * interest(t, FEATURES[c["feature"]]))}


# ----------------------------------------------------------------------------------------
# Task 2: user journey + decision-making engine
# ----------------------------------------------------------------------------------------
def simulate_journey(p, t, fid, f, seed, channel="website"):
    """Walk one persona through awareness -> consideration -> trial -> adoption -> retention.
    At every stage a probability is computed from traits and a seeded random draw decides pass/drop."""
    r = rng_for(seed, p["persona_id"], fid, "journey")
    it, fr = interest(t, f), friction(f)
    cm = 1.0 if channel == preferred_channel(t) else 0.4
    experience = clip(it + 0.10 + r.gauss(0, 0.15))          # how good the product felt during the trial
    concern = main_concern(t, f)
    steps = [
        ("awareness", clip(0.25 + 0.35 * cm + 0.25 * t["extraversion"]), "never noticed the offer"),
        ("consideration", sigmoid(6 * (it - 0.42)), "not relevant to their needs"),
        ("trial", sigmoid(7 * (0.5 * it + 0.25 * t["openness"] + 0.25 * (1 - fr)
                              - 0.15 * t["neuroticism"] * f["risk_level"] - 0.5)),
         f"worry: {concern}" if concern != "none" else "too much friction"),
        ("adoption", sigmoid(6 * (0.6 * it + 0.4 * experience - 0.45)), "trial did not meet expectations"),
        ("retention", sigmoid(6 * (0.4 * experience + 0.3 * t["loyalty"] + 0.2 * t["conscientiousness"]
                                  + 0.1 * t["usage"] - 0.4)), "churned after adopting"),
    ]
    row = {"persona_id": p["persona_id"], "feature_id": fid, "channel": channel,
           "experience": round(experience, 3), "drop_stage": None, "drop_reason": None}
    for name, prob, reason in steps:
        passed = r.random() < prob
        row[name] = passed
        if not passed:
            row["drop_stage"], row["drop_reason"] = name, reason
            for later in STAGES[STAGES.index(name) + 1:]:
                row[later] = False
            break
    return row


# ----------------------------------------------------------------------------------------
# Task 4a: feedback generation + storage
# ----------------------------------------------------------------------------------------
THEME_TEXT = {"privacy/security": "I worry about my data and security.",
              "cost": "The fees and cost put me off.",
              "complexity": "It sounds complicated to use.",
              "trust": "I don't trust it enough yet.",
              "none": "It just isn't relevant to me."}


def offline_comment(fname, rating, concern, r):
    if rating >= 4:
        return r.choice([f"I like the {fname}; it fits how I use my bank.",
                         f"The {fname} looks really useful for me.",
                         f"Happy to try the {fname} soon."])
    if rating == 3:
        return f"The {fname} is okay, I'm not sure I'd change my habits. {THEME_TEXT[concern]}"
    return f"I'm not interested in the {fname}. {THEME_TEXT[concern]}"


def llm_comment(p, fname, rating, concern):
    """Optional: let Claude write the comment in the persona's voice. Returns None if unavailable."""
    if not os.environ.get("ANTHROPIC_API_KEY"):
        return None
    try:
        import anthropic
        msg = anthropic.Anthropic().messages.create(
            model=LLM_MODEL, max_tokens=120, system=p["backstory"],
            messages=[{"role": "user", "content":
                       f"You rated the bank feature '{fname}' {rating}/5 (main concern: {concern}). "
                       f"Give your feedback in 1-2 sentences."}])
        return msg.content[0].text.strip()
    except Exception:
        return None


class FeedbackStore:
    """SQLite table that stores every piece of simulated feedback."""
    def __init__(self, db):
        self.conn = sqlite3.connect(db)
        self.conn.execute("""CREATE TABLE IF NOT EXISTS feedback(
            id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT, persona_id TEXT,
            feature_id TEXT, rating INTEGER, comment TEXT, source TEXT)""")

    def add_many(self, rows):
        self.conn.executemany(
            "INSERT INTO feedback(run_id,persona_id,feature_id,rating,comment,source) VALUES(?,?,?,?,?,?)", rows)
        self.conn.commit()

    def all(self, run_id):
        return pd.read_sql_query("SELECT * FROM feedback WHERE run_id=?", self.conn, params=(run_id,))


# ----------------------------------------------------------------------------------------
# Task 4b: analysing feedback text
# ----------------------------------------------------------------------------------------
POS = {"like", "useful", "happy", "okay"}
NEG = {"worry", "off", "complicated", "trust", "relevant", "interested"}
THEME_WORDS = {"privacy/security": ["data", "security", "privacy"], "cost": ["fee", "cost"],
               "complexity": ["complicated"], "trust": ["trust"], "not relevant": ["relevant"]}


def text_sentiment(text):
    words = re.findall(r"[a-z']+", text.lower())
    score = sum(w in POS for w in words) - sum(w in NEG for w in words)
    return "positive" if score > 0 else "negative" if score < 0 else "neutral"


def text_themes(text):
    low = text.lower()
    return [th for th, ws in THEME_WORDS.items() if any(w in low for w in ws)] or ["none"]


def age_group(a):
    return "<30" if a < 30 else "30-44" if a < 45 else "45-59" if a < 60 else "60+"


# ----------------------------------------------------------------------------------------
# Task 3: multi-user simulation environment
# ----------------------------------------------------------------------------------------
class Simulator:
    def __init__(self, personas, seed=7):
        self.personas, self.seed = personas, seed
        self.t = {p["persona_id"]: traits(p) for p in personas}
        self.by_id = {p["persona_id"]: p for p in personas}

    def evaluate_features(self):
        return pd.DataFrame([evaluate_feature(p, self.t[p["persona_id"]], fid, f, self.seed)
                             for p in self.personas for fid, f in FEATURES.items()])

    def run_journeys(self, channel="website"):
        return pd.DataFrame([simulate_journey(p, self.t[p["persona_id"]], fid, f, self.seed, channel)
                             for p in self.personas for fid, f in FEATURES.items()])

    def run_campaigns(self):
        return pd.DataFrame([respond_campaign(p, self.t[p["persona_id"]], cid, c, self.seed)
                             for p in self.personas for cid, c in CAMPAIGNS.items()])

    def ab_test(self, cid_a, cid_b):
        """Randomly split personas into two groups; show each group one campaign; compare conversion."""
        ids = [p["persona_id"] for p in self.personas]
        rng_for(self.seed, "ab", cid_a, cid_b).shuffle(ids)
        half = len(ids) // 2
        groups = {cid_a: ids[:half], cid_b: ids[half:]}
        res = {}
        for cid, members in groups.items():
            rows = [respond_campaign(self.by_id[i], self.t[i], cid, CAMPAIGNS[cid], self.seed) for i in members]
            res[cid] = (len(rows), sum(r["clicked"] for r in rows), sum(r["converted"] for r in rows))
        (na, ca, va), (nb, cb, vb) = res[cid_a], res[cid_b]
        pa, pb = va / na, vb / nb
        pool = (va + vb) / (na + nb)
        se = math.sqrt(pool * (1 - pool) * (1 / na + 1 / nb)) or 1e-9
        z = (pa - pb) / se
        pval = math.erfc(abs(z) / math.sqrt(2))
        return {"campaign_A": cid_a, "campaign_B": cid_b, "n_A": na, "n_B": nb,
                "clicks_A": ca, "clicks_B": cb, "conv_rate_A": round(pa, 4), "conv_rate_B": round(pb, 4),
                "z": round(z, 3), "p_value": round(pval, 4),
                "winner": (cid_a if pa > pb else cid_b) if pval < 0.05 else "no significant difference"}


def build_population(csv, n, seed, store=None):
    import numpy as np
    np.random.seed(seed)                       # M1 samples CSV rows with pandas (numpy RNG), so seed it too
    gen = ProfileGenerator(csv, seed=seed)
    out = []
    for i in range(n):
        p = gen.generate()
        p.persona_id = f"P{i + 1:05d}"          # fixed IDs -> experiments repeat exactly
        if store:
            store.create(p)
        out.append(asdict(p))
    return out


# ----------------------------------------------------------------------------------------
# Analysis + validation + reporting
# ----------------------------------------------------------------------------------------
def funnel_table(j):
    rows = []
    for fid, g in j.groupby("feature_id"):
        row = {"feature_id": fid, "feature": FEATURES[fid]["name"], "exposed": len(g)}
        for s in STAGES:
            row[s] = int(g[s].sum())
        row["overall_conversion_%"] = round(100 * row["retention"] / len(g), 1)
        rows.append(row)
    return pd.DataFrame(rows)


def feedback_analysis(fb, personas):
    fb = fb.copy()
    fb["text_sentiment"] = fb["comment"].apply(text_sentiment)
    fb["themes"] = fb["comment"].apply(lambda s: ", ".join(text_themes(s)))
    fb["feature"] = fb["feature_id"].map(lambda x: FEATURES[x]["name"])
    summary = fb.groupby("feature").agg(
        responses=("rating", "size"), avg_rating=("rating", "mean"),
        pct_positive=("text_sentiment", lambda s: 100 * (s == "positive").mean()),
        pct_negative=("text_sentiment", lambda s: 100 * (s == "negative").mean())).round(2)
    summary["net_score"] = (summary["pct_positive"] - summary["pct_negative"]).round(1)
    themes = fb[fb["text_sentiment"] != "positive"]["themes"].str.split(", ").explode().value_counts()
    return fb, summary.reset_index(), themes


def segment_report(ev, personas):
    meta = pd.DataFrame([{"persona_id": p["persona_id"], "age_group": age_group(p["demographics"]["age"]),
                          "country": p["demographics"]["country"], "gender": p["demographics"]["gender"],
                          "tech": p["behavior"]["tech_savviness"]} for p in personas])
    m = ev.merge(meta, on="persona_id")
    parts = []
    for seg in ["age_group", "country", "gender", "tech"]:
        g = m.groupby(["feature", seg]).agg(avg_rating=("rating", "mean"),
                                            would_use_pct=("would_use", lambda s: 100 * s.mean())).round(2)
        g = g.reset_index().rename(columns={seg: "segment_value"})
        g.insert(1, "segment", seg)
        parts.append(g)
    return pd.concat(parts, ignore_index=True)


def validate(sim, ev, j, fbx):
    checks = []

    def add(name, ok, detail):
        checks.append({"check": name, "result": "PASS" if ok else "FAIL", "detail": detail})

    f = funnel_table(j)
    mono = all(all(r[a] >= r[b] for a, b in zip(STAGES, STAGES[1:])) for _, r in f.iterrows())
    add("Funnel never grows from stage to stage", mono, "awareness >= consideration >= ... >= retention")

    sub = Simulator(sim.personas[:200], sim.seed)
    a, b = sub.run_journeys(), Simulator(sim.personas[:200], sim.seed).run_journeys()
    add("Same seed gives identical journeys", a.equals(b), "200 personas x 6 features run twice")

    tech = pd.Series({p["persona_id"]: traits(p)["tech"] for p in sim.personas})
    price = pd.Series({p["persona_id"]: traits(p)["price"] for p in sim.personas})
    e1 = ev[ev.feature_id == "F1"].set_index("persona_id")["rating"]
    e2 = ev[ev.feature_id == "F2"].set_index("persona_id")["rating"]
    c1, c2 = e1.corr(tech.reindex(e1.index)), e2.corr(price.reindex(e2.index))
    add("Tech-savvy personas rate the mobile app higher", c1 > 0.3, f"correlation = {c1:.2f} (need > 0.30)")
    add("Price-sensitive personas rate zero-fee savings higher", c2 > 0.3, f"correlation = {c2:.2f} (need > 0.30)")

    agree = (fbx["text_sentiment"] == fbx["rating"].map(lambda r: "positive" if r >= 4 else "neutral" if r == 3 else "negative")).mean()
    add("Text analysis agrees with star ratings", agree > 0.85, f"agreement = {agree:.1%} (need > 85%)")

    ab = sim.ab_test("C2", "C4")
    add("A/B groups are balanced", abs(ab["n_A"] - ab["n_B"]) <= 1, f"n_A={ab['n_A']}, n_B={ab['n_B']}")

    spread = ev.groupby("feature_id")["rating"].mean()
    add("Features differ in popularity (not all equal)", spread.max() - spread.min() > 0.3,
        f"best-worst average rating gap = {spread.max() - spread.min():.2f}")
    return pd.DataFrame(checks)


def make_charts(funnel, summary, outdir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return []
    paths = []
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = range(len(funnel))
    for i, s in enumerate(STAGES):
        ax.bar([k + i * 0.16 - 0.32 for k in x], 100 * funnel[s] / funnel["exposed"], width=0.16, label=s)
    ax.set_xticks(list(x)); ax.set_xticklabels(funnel["feature"], rotation=25, ha="right")
    ax.set_ylabel("% of personas reaching stage"); ax.set_title("User journey funnel by feature"); ax.legend()
    fig.tight_layout(); p1 = os.path.join(outdir, "funnel_by_feature.png"); fig.savefig(p1, dpi=130); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4))
    s = summary.sort_values("avg_rating")
    ax.barh(s["feature"], s["avg_rating"]); ax.set_xlabel("Average rating (1-5)")
    ax.set_title("Feature evaluation: average rating")
    fig.tight_layout(); p2 = os.path.join(outdir, "feature_ratings.png"); fig.savefig(p2, dpi=130); plt.close(fig)
    return [p1, p2]


# ----------------------------------------------------------------------------------------
# Main workflow
# ----------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="Churn_Modelling.csv")
    ap.add_argument("--n", type=int, default=2000, help="number of simulated users")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="m3_outputs")
    ap.add_argument("--llm", type=int, default=0, help="number of comments to write with Claude (needs API key)")
    ap.add_argument("--store", action="store_true", help="also save the personas in personas_m3.db")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    csv = a.csv if os.path.exists(a.csv) else None
    run_id = f"run_seed{a.seed}_n{a.n}"

    print(f"[1/6] Building {a.n} synthetic users from {'Churn_Modelling.csv' if csv else 'demo distributions'}")
    if a.store and os.path.exists("personas_m3.db"):
        os.remove("personas_m3.db")
    personas = build_population(csv, a.n, a.seed, PersonaStore("personas_m3.db") if a.store else None)
    sim = Simulator(personas, a.seed)

    print("[2/6] Product testing: feature evaluation")
    ev = sim.evaluate_features()
    ev.to_csv(f"{a.out}/feature_evaluation.csv", index=False)

    print("[3/6] User journey simulation (5 stages x 6 features)")
    j = sim.run_journeys()
    j.to_csv(f"{a.out}/journeys.csv", index=False)
    funnel = funnel_table(j)
    funnel.to_csv(f"{a.out}/funnel_by_feature.csv", index=False)
    drops = j.dropna(subset=["drop_stage"]).groupby(["drop_stage", "drop_reason"]).size() \
             .sort_values(ascending=False).head(8)

    print("[4/6] Marketing campaigns + A/B test")
    camp = sim.run_campaigns()
    ctab = camp.groupby("campaign").agg(shown=("clicked", "size"), ctr_pct=("clicked", lambda s: 100 * s.mean()),
                                        conv_pct=("converted", lambda s: 100 * s.mean())).round(2).reset_index()
    ctab.to_csv(f"{a.out}/campaign_results.csv", index=False)
    ab = sim.ab_test("C2", "C4")
    pd.DataFrame([ab]).to_csv(f"{a.out}/ab_test.csv", index=False)

    print("[5/6] Capturing and analysing simulated feedback")
    fs = FeedbackStore(f"{a.out}/feedback_m3.db")
    fs.conn.execute("DELETE FROM feedback WHERE run_id=?", (run_id,))
    rows, llm_left = [], a.llm
    for rec in ev.itertuples():
        p = sim.by_id[rec.persona_id]
        f = FEATURES[rec.feature_id]
        r = rng_for(a.seed, rec.persona_id, rec.feature_id, "comment")
        text, src = None, "template"
        if llm_left > 0:
            text = llm_comment(p, f["name"], rec.rating, rec.concern)
            if text:
                llm_left -= 1; src = f"llm:{LLM_MODEL}"
        rows.append((run_id, rec.persona_id, rec.feature_id, rec.rating,
                     text or offline_comment(f["name"], rec.rating, rec.concern, r), src))
    fs.add_many(rows)
    fbx, fsum, themes = feedback_analysis(fs.all(run_id), personas)
    fbx.to_csv(f"{a.out}/feedback.csv", index=False)
    fsum.to_csv(f"{a.out}/feedback_summary.csv", index=False)
    seg = segment_report(ev, personas)
    seg.to_csv(f"{a.out}/segment_report.csv", index=False)
    charts = make_charts(funnel, fsum, a.out)

    print("[6/6] Validation")
    val = validate(sim, ev, j, fbx)
    val.to_csv(f"{a.out}/validation_report.csv", index=False)

    best = fsum.sort_values("avg_rating", ascending=False).iloc[0]
    worst = fsum.sort_values("avg_rating").iloc[0]
    lines = [f"# Milestone 3 summary ({run_id})", "",
             f"- Simulated users: {a.n}; features tested: {len(FEATURES)}; journeys: {len(j)}; campaigns: {len(CAMPAIGNS)}",
             f"- Best-rated feature: {best['feature']} ({best['avg_rating']:.2f}/5); lowest: {worst['feature']} ({worst['avg_rating']:.2f}/5)",
             f"- Best end-to-end conversion: {funnel.sort_values('overall_conversion_%').iloc[-1]['feature']} "
             f"({funnel['overall_conversion_%'].max()}% reach 'retained')",
             f"- A/B test {ab['campaign_A']} vs {ab['campaign_B']}: {ab['conv_rate_A']:.2%} vs {ab['conv_rate_B']:.2%}, "
             f"p={ab['p_value']} -> {ab['winner']}",
             f"- Top complaint themes: {', '.join(f'{k} ({v})' for k, v in themes.head(3).items())}",
             f"- Validation: {(val['result'] == 'PASS').sum()}/{len(val)} checks passed", ""]
    open(f"{a.out}/summary_report.md", "w").write("\n".join(lines))

    pd.set_option("display.width", 200)
    print("\n=== Feature funnel ===\n", funnel.to_string(index=False))
    print("\n=== Feature ratings and feedback sentiment ===\n", fsum.to_string(index=False))
    print("\n=== Biggest drop reasons ===\n", drops.to_string())
    print("\n=== Campaigns ===\n", ctab.to_string(index=False))
    print("\n=== A/B test ===\n", ab)
    print("\n=== Validation ===\n", val.to_string(index=False))
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
