"""
Milestone 4 - Analytics dashboard, automated reports, performance/realism evaluation, optimization.
Run:  python milestone4_dashboard.py --csv Churn_Modelling.csv --n 2000 --seed 7
Needs milestone1_synthetic_personas.py + milestone3_simulation.py in the same folder.
Outputs (folder m4_outputs/): dashboard.html (open in any browser), automated_report.md,
technical_report.md, evaluation_report.csv, benchmark.csv, optimization.csv
"""
import argparse, os, time
import pandas as pd
from milestone3_simulation import (FEATURES, CAMPAIGNS, STAGES, Simulator, build_population, funnel_table,
                                   feedback_analysis, segment_report, validate, offline_comment,
                                   rng_for, age_group, interest, click_prob)


# ---------- analysis helpers ----------
def make_feedback(sim, ev, seed):
    rows = [(r.persona_id, r.feature_id, r.rating,
             offline_comment(FEATURES[r.feature_id]["name"], r.rating, r.concern,
                             rng_for(seed, r.persona_id, r.feature_id, "comment"))) for r in ev.itertuples()]
    return pd.DataFrame(rows, columns=["persona_id", "feature_id", "rating", "comment"])


def biggest_leaks(funnel):
    out = []
    for _, r in funnel.iterrows():
        prev, worst = r["exposed"], None
        for s in STAGES:
            keep = r[s] / prev if prev else 0
            if worst is None or keep < worst[1]:
                worst = (s, keep)
            prev = r[s]
        out.append((r["feature"], worst[0], round(100 * (1 - worst[1]), 1)))
    return out


def optimize_targeting(sim):
    """Optimization: choose the best campaign per segment (age group x tech level) instead of one for everyone."""
    rows = []
    for p in sim.personas:
        t = sim.t[p["persona_id"]]
        seg = f"{age_group(p['demographics']['age'])} / tech {p['behavior']['tech_savviness']}"
        for cid, c in CAMPAIGNS.items():
            rows.append({"segment": seg, "campaign": cid,
                         "exp_conv": click_prob(t, c) * (0.3 + 0.7 * interest(t, FEATURES[c["feature"]]))})
    d = pd.DataFrame(rows)
    seg_mean = d.groupby(["segment", "campaign"])["exp_conv"].mean().reset_index()
    best_each = seg_mean.loc[seg_mean.groupby("segment")["exp_conv"].idxmax()]
    one_for_all = d.groupby("campaign")["exp_conv"].mean()
    n_seg = d.groupby("segment").size() / len(CAMPAIGNS)
    targeted = (best_each.set_index("segment")["exp_conv"] * n_seg).sum() / n_seg.sum()
    best_single = one_for_all.max()
    best_each["campaign_name"] = best_each["campaign"].map(lambda c: CAMPAIGNS[c]["name"])
    return best_each, one_for_all.idxmax(), best_single, targeted


def realism_checks(ps, csv, ev, j, sim):
    df = pd.read_csv(csv)
    g = pd.DataFrame([{"gender": p["demographics"]["gender"].lower(), "country": p["demographics"]["country"].lower(),
                       "age": p["demographics"]["age"]} for p in ps])
    gd = (g.gender.value_counts(normalize=True) - df.Gender.str.lower().value_counts(normalize=True)).abs().max()
    cd = (g.country.value_counts(normalize=True) - df.Geography.str.lower().value_counts(normalize=True)).abs().max()
    ad = abs(g.age.mean() - df.Age.mean())
    big5 = pd.DataFrame([{k: p["behavior"][k] for k in ["openness", "conscientiousness", "extraversion",
                                                        "agreeableness", "neuroticism"]} for p in ps])
    combos = pd.Series([(p["behavior"]["tech_savviness"], p["behavior"]["risk_appetite"], p["behavior"]["loyalty"],
                         age_group(p["demographics"]["age"]), p["demographics"]["country"]) for p in ps])
    sub = Simulator(ps[:200], sim.seed)
    same = sub.run_journeys().equals(Simulator(ps[:200], sim.seed).run_journeys())
    rows = [("Diversity", "Gender share gap vs dataset", f"{gd:.3f}", gd < 0.05),
            ("Realism", "Country share gap vs dataset", f"{cd:.3f}", cd < 0.05),
            ("Realism", "Mean age gap vs dataset (years)", f"{ad:.2f}", ad < 2),
            ("Diversity", "Min Big Five std dev", f"{big5.std().min():.2f}", big5.std().min() > 0.2),
            ("Diversity", "Distinct persona combos", f"{combos.nunique()}", combos.nunique() >= 20),
            ("Consistency", "Same seed -> identical journeys", str(same), same)]
    return pd.DataFrame(rows, columns=["criterion", "test", "value", "pass"])


def benchmark(csv, seed, sizes=(250, 500, 1000)):
    rows = []
    for n in sizes:
        t0 = time.perf_counter(); ps = build_population(csv, n, seed); t1 = time.perf_counter()
        s = Simulator(ps, seed); s.evaluate_features(); s.run_journeys(); s.run_campaigns(); t2 = time.perf_counter()
        rows.append({"users": n, "generate_s": round(t1 - t0, 2), "simulate_s": round(t2 - t1, 2),
                     "users_per_sec": round(n / (t2 - t0))})
    return pd.DataFrame(rows)


# ---------- dashboard ----------
def bars(items, unit=""):
    mx = max(v for _, v in items) or 1
    return "".join(f'<div class="r"><span>{n}</span><div class="b"><i style="width:{100 * v / mx:.0f}%"></i></div>'
                   f'<b>{v:.1f}{unit}</b></div>' for n, v in items)


def dashboard(a, path):
    kpi = "".join(f'<div class="k"><small>{k}</small><b>{v}</b></div>' for k, v in a["kpis"])
    tbl = lambda d: d.to_html(index=False, border=0)
    body = f"""<h1>Synthetic User Platform - Analytics Dashboard</h1><div class="g">{kpi}</div>
<h2>Average feature rating (1-5)</h2>{bars(a['ratings'])}
<h2>Journey funnel: % of users reaching "retained"</h2>{bars(a['conv'], '%')}
<h2>Campaign conversion %</h2>{bars(a['camp'], '%')}
<h2>Where users drop off</h2><div class="w">{tbl(a['drops'])}</div>
<h2>Top complaint themes</h2>{bars(a['themes'])}
<h2>Best campaign per segment (optimization)</h2><div class="w">{tbl(a['opt'])}</div>
<h2>Validation and realism tests</h2><div class="w">{tbl(a['tests'])}</div>"""
    css = """:root{--bg:#fff;--fg:#1c1c1e;--card:#f2f3f5;--ac:#3b6fd4;color-scheme:light dark}
@media(prefers-color-scheme:dark){:root{--bg:#1b1c1f;--fg:#ececec;--card:#2a2c31;--ac:#7aa2f7}}
body{margin:0;padding:16px;font:15px system-ui,sans-serif;background:var(--bg);color:var(--fg);max-width:900px;margin:auto}
h1{font-size:20px}h2{font-size:16px;margin-top:22px}.g{display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:8px}
.k{background:var(--card);padding:10px;border-radius:8px}.k small{display:block;opacity:.7}.k b{font-size:18px}
.r{display:flex;align-items:center;gap:8px;margin:5px 0}.r span{width:42%;font-size:13px}.r b{width:52px;text-align:right}
.b{flex:1;background:var(--card);border-radius:4px;height:14px}.b i{display:block;height:100%;background:var(--ac);border-radius:4px}
.w{overflow-x:auto}table{border-collapse:collapse;font-size:13px}td,th{padding:4px 8px;text-align:left;white-space:nowrap}"""
    open(path, "w", encoding="utf-8").write(
        f'<!DOCTYPE html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,'
        f'initial-scale=1,viewport-fit=cover"><title>Analytics Dashboard</title><style>{css}</style></head>'
        f'<body>{body}</body></html>')


# ---------- main ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="Churn_Modelling.csv"); ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=7); ap.add_argument("--out", default="m4_outputs")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)

    ps = build_population(a.csv, a.n, a.seed); sim = Simulator(ps, a.seed)
    ev, j, camp = sim.evaluate_features(), sim.run_journeys(), sim.run_campaigns()
    fbx, fsum, themes = feedback_analysis(make_feedback(sim, ev, a.seed), ps)
    funnel, seg, ab = funnel_table(j), segment_report(ev, ps), sim.ab_test("C2", "C4")
    val = validate(sim, ev, j, fbx)
    real = realism_checks(ps, a.csv, ev, j, sim)
    bench = benchmark(a.csv, a.seed)
    best_each, best_cid, best_single, targeted = optimize_targeting(sim)
    uplift = 100 * (targeted / best_single - 1)
    leaks = biggest_leaks(funnel)
    ctab = camp.groupby("campaign_id")["converted"].mean().mul(100).round(2)
    drops = j.dropna(subset=["drop_stage"]).groupby(["drop_stage", "drop_reason"]).size() \
             .sort_values(ascending=False).head(6).reset_index(name="users")

    evaluation = pd.concat([val.assign(criterion="Product testing / journeys").rename(columns={"check": "test", "detail": "value", "result": "pass"})
                            .assign(**{"pass": lambda d: d["pass"] == "PASS"})[["criterion", "test", "value", "pass"]], real])
    evaluation.to_csv(f"{a.out}/evaluation_report.csv", index=False)
    bench.to_csv(f"{a.out}/benchmark.csv", index=False)
    best_each.to_csv(f"{a.out}/optimization.csv", index=False)
    passed, total = int(evaluation["pass"].sum()), len(evaluation)
    rt = fsum.sort_values("avg_rating", ascending=False)

    dashboard({"kpis": [("Simulated users", f"{a.n:,}"), ("Journeys", f"{len(j):,}"),
                        ("Best feature", rt.iloc[0]["feature"]), ("Tests passed", f"{passed}/{total}"),
                        ("A/B winner", ab["winner"]), ("Targeting uplift", f"{uplift:.1f}%")],
               "ratings": [(r.feature, r.avg_rating) for r in rt.itertuples()],
               "conv": [(r.feature, r._asdict()["_9"]) for r in funnel.itertuples()],
               "camp": [(f"{c} {CAMPAIGNS[c]['name']}", v) for c, v in ctab.items()],
               "drops": drops, "themes": [(k, int(v)) for k, v in themes.head(5).items()],
               "opt": best_each[["segment", "campaign_name"]].assign(exp_conv_pct=(best_each.exp_conv * 100).round(1)),
               "tests": evaluation[["criterion", "test", "value", "pass"]]}, f"{a.out}/dashboard.html")

    # automated report: text insights written straight from the data
    gap = seg.groupby(["feature", "segment"])["would_use_pct"].agg(lambda s: s.max() - s.min()).idxmax()
    gv = seg[(seg.feature == gap[0]) & (seg.segment == gap[1])].sort_values("would_use_pct")
    rep = [f"# Automated behavior report ({a.n} simulated users, seed {a.seed})", "",
           f"- **Most liked:** {rt.iloc[0]['feature']} ({rt.iloc[0]['avg_rating']:.2f}/5). **Least liked:** {rt.iloc[-1]['feature']} ({rt.iloc[-1]['avg_rating']:.2f}/5).",
           f"- **Biggest funnel leak per feature:** " + "; ".join(f"{f} loses {p}% at {s}" for f, s, p in leaks) + ".",
           f"- **Segment pattern:** for {gap[0]}, would-use ranges from {gv.iloc[0].would_use_pct:.0f}% ({gap[1]} = {gv.iloc[0].segment_value}) to {gv.iloc[-1].would_use_pct:.0f}% ({gv.iloc[-1].segment_value}).",
           f"- **Campaigns:** best single campaign is {CAMPAIGNS[best_cid]['name']}; A/B test {ab['campaign_A']} vs {ab['campaign_B']}: {ab['conv_rate_A']:.1%} vs {ab['conv_rate_B']:.1%} (p={ab['p_value']}, {ab['winner']}).",
           f"- **Optimization:** matching a campaign to each age/tech segment lifts expected conversion by {uplift:.1f}% over the best single campaign.",
           f"- **Top complaints:** " + ", ".join(f"{k} ({v})" for k, v in themes.head(3).items()) + ".",
           f"- **Speed:** {bench.iloc[-1].users_per_sec} users/sec at {bench.iloc[-1].users} users.", ""]
    open(f"{a.out}/automated_report.md", "w").write("\n".join(rep))

    crit = [("1. Diversity, realism, consistency of personas", "Distribution gaps vs dataset, Big Five spread, distinct combos, repeatable runs"),
            ("2. Quality/relevance of simulated responses", "Trait-to-rating correlations, text vs rating agreement"),
            ("3. Product testing and journey simulation", "6 features, 5 campaigns, 5-stage funnel, A/B test, funnel monotonic check"),
            ("4. Accuracy/usefulness of analytics", "Dashboard, automated insights, segment report, targeting optimization"),
            ("5. Completeness of implementation/testing/docs", f"{passed}/{total} tests pass, benchmark, this report")]
    tech = ["# Technical Report: Synthetic User Generation Platform (Banking)", "",
            "## 1. Objective", "Generate realistic virtual bank customers and use them to simulate interviews, feature tests, campaigns and journeys, so product teams can predict reactions without real customer data.", "",
            "## 2. Architecture", "Churn_Modelling.csv -> M1 ProfileGenerator/PersonaStore (SQLite, lifecycle) -> M2 psychology, interviews, surveys, memory -> M3 Simulator (features, journeys, campaigns, A/B, feedback) -> M4 dashboard, reports, evaluation, optimization.", "",
            "## 3. Methods", "Weighted trait scoring, sigmoid decision probabilities per journey stage, seeded randomness for repeatability, Big Five personality traits, two-proportion z-test for A/B tests, keyword text analysis. Claude (claude-sonnet-5-5) is an optional text generator; no trained ML model is used by default.", "",
            "## 4. Results", *[f"- {l[2:]}" for l in rep[2:-1]], "",
            "## 5. Evaluation against criteria", "| Criterion | Evidence |", "|---|---|", *[f"| {c} | {e} |" for c, e in crit], "",
            "## 6. Performance", bench.to_markdown(index=False) if hasattr(bench, "to_markdown") else bench.to_string(index=False), "",
            "## 7. Limitations", "Personas follow programmed rules, so tests show internal consistency, not proof of real customer behavior. Calibrate weights with real survey data and use the Exited column for churn risk in future work.", "",
            "## 8. How to demo", "Run milestone1, milestone2, milestone3, then milestone4; open m4_outputs/dashboard.html; show automated_report.md and evaluation_report.csv."]
    open(f"{a.out}/technical_report.md", "w").write("\n".join(tech))
    print("\n".join(rep)); print(evaluation.to_string(index=False)); print(bench.to_string(index=False))
    print(f"\nTests passed: {passed}/{total}. Files in {a.out}/")


if __name__ == "__main__":
    main()
