"""
MILESTONE 2 EXTENSION - Evaluation, Trade-offs, Explainability, Memory and Context Management
(ONE FILE, every line explained)

NEEDS (all in the SAME folder):
  milestone1_full_explained.py, milestone2_full_explained.py, Churn_Modelling.csv
HOW TO RUN: open this file in VS Code and click the Run (triangle) button.

ORDER OF THE OUTPUT (as mam asked: evaluation first, memory and context management after it)
  PART 1: Evaluate the model (how accurate / realistic are the personas?)
  PART 2: Trade-off between accuracy, realism (variation) and consistency
  PART 3: Explainable answers (WHY did the persona answer like this?)
  PART 4: Memory and context management (comes AFTER the evaluation)
  PART 5: Improvements
"""
import warnings
warnings.filterwarnings("ignore")                   # hide harmless warnings
import copy                                         # to copy a persona for "what-if" tests
import os
import random
from dataclasses import asdict
import pandas as pd
from milestone1_full_explained import ProfileGenerator, PersonaStore             # Milestone 1 code
from milestone2_full_explained import (generate_psychology, PersonaMemory, topic_terms, topic_score,
                                       to_stance, interview, lv, clip, CSV_FILE)  # Milestone 2 code

N_EVAL = 1000                                       # personas used for fidelity evaluation
N_TRADE = 300                                       # personas used for the trade-off experiment
report = []                                         # every metric is collected here and saved to a CSV


def make_people(gen, n):                            # makes n personas as dictionaries, with psychology
    people = []
    for _ in range(n):
        d = asdict(gen.generate())
        d["psychology"] = generate_psychology(d)
        people.append(d)
    return people


# ======================= PART 1: EVALUATE THE MODEL =======================
def tvd(a, b):
    """Total Variation Distance: 0 = identical distributions, 1 = completely different."""
    pa, pb = a.value_counts(normalize=True), b.value_counts(normalize=True)
    return 0.5 * sum(abs(pa.get(i, 0) - pb.get(i, 0)) for i in pa.index.union(pb.index))


def evaluate_fidelity(gen, people):
    """How close are the generated personas to the REAL customers? (our accuracy measure)"""
    if gen.df is None:                              # no dataset -> cannot compare
        print("  Dataset not loaded, fidelity check skipped.")
        return
    bins, labels = [0, 30, 40, 50, 60, 200], ["<30", "30-39", "40-49", "50-59", "60+"]
    syn = pd.DataFrame({"Gender": [x["demographics"]["gender"] for x in people],
                        "Country": [x["demographics"]["country"] for x in people],
                        "Age": [x["demographics"]["age"] for x in people]})
    real = gen.df
    scores = {
        "Gender": 1 - tvd(syn["Gender"], real["Gender"]),
        "Country": 1 - tvd(syn["Country"], real["Geography"]),
        "Age group": 1 - tvd(pd.cut(syn["Age"], bins, labels=labels, right=False).astype(str),
                             pd.cut(real["Age"], bins, labels=labels, right=False).astype(str)),
    }
    for name, val in scores.items():
        print(f"  {name:<10} fidelity: {val * 100:5.1f}%   (100% = same as real customers)")
        report.append({"section": "fidelity", "metric": name, "value": round(val * 100, 1)})
    avg = sum(scores.values()) / len(scores) * 100
    print(f"  AVERAGE FIDELITY: {avg:.1f}%")
    report.append({"section": "fidelity", "metric": "average", "value": round(avg, 1)})


def evaluate_logic(people):
    """Internal accuracy: do personas follow the rules (no contradictions)?"""
    bad = 0
    for x in people:
        d, b = x["demographics"], x["behavior"]
        bad += d["occupation"] == "Retired" and d["age"] <= 62                  # retired must be old
        bad += (d["occupation"] == "Student") != (d["age"] < 25)               # students are young
        bad += d["age"] > 55 and b["risk_appetite"] != "conservative"          # older -> conservative
        bad += (d["income_band"] == "low") != (b["price_sensitivity"] == "high")  # low income <-> price sensitive
    rate = 100 * (1 - bad / (4 * len(people)))
    print(f"  Logic rule accuracy: {rate:.1f}%  ({bad} violations in {len(people)} personas x 4 rules)")
    report.append({"section": "logic", "metric": "rule accuracy", "value": round(rate, 1)})


def part1(gen):
    print("\n" + "=" * 70 + "\nPART 1: EVALUATION OF THE MODEL\n" + "=" * 70)
    people = make_people(gen, N_EVAL)
    evaluate_fidelity(gen, people)
    evaluate_logic(people)
    print("  NOTE: there is no real 'correct answer' for opinions, so we measure fidelity to real data,")
    print("        logical correctness and consistency. Real-user validation is future work.")


# ======================= PART 2: TRADE-OFF =======================
def part2(gen):
    """More randomness (noise) = more human-like variation, but lower accuracy and consistency.
    Memory fixes consistency. We measure all of this for different noise levels."""
    print("\n" + "=" * 70 + "\nPART 2: TRADE-OFF  (accuracy vs variation vs consistency)\n" + "=" * 70)
    people = make_people(gen, N_TRADE)
    rows = []
    for sigma in [0.0, 0.35, 0.7, 1.0]:             # sigma = how much random noise is added to an opinion
        rnd = random.Random(7)
        ask1, ask2, tech = [], [], []
        for x in people:
            s = topic_score(x, "app")                # the "true" opinion score of this persona
            ask1.append(int(clip(round(1 + 4 * s + rnd.gauss(0, sigma)), 1, 5)))   # first time asked
            ask2.append(int(clip(round(1 + 4 * s + rnd.gauss(0, sigma)), 1, 5)))   # asked again, NO memory
            tech.append(lv(x["behavior"]["tech_savviness"]))
        a1, a2, t = pd.Series(ask1), pd.Series(ask2), pd.Series(tech)
        rows.append({"Noise": sigma,
                     "Accuracy (trait->answer corr)": round(t.corr(a1), 2),     # does the answer follow the traits?
                     "Variation (answer std)": round(a1.std(), 2),              # how varied are answers?
                     "Consistency WITHOUT memory %": round((a1 == a2).mean() * 100),
                     "Consistency WITH memory %": 100})                         # memory reuses the first answer
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    for r in rows:
        report.append({"section": "tradeoff", "metric": f"noise {r['Noise']}: accuracy", "value": r["Accuracy (trait->answer corr)"]})
    print("\n  HOW TO READ THIS:")
    print("  - Noise 0   : very accurate and consistent, but every similar persona answers the same (unrealistic).")
    print("  - Noise 1.0 : lots of variation, but answers stop following the persona's traits and contradict themselves.")
    print("  - We use 0.35 as a balance, and memory keeps repeated answers consistent (100%).")


# ======================= PART 3: EXPLAINABILITY =======================
QUESTIONS = {"app": "Would you use a mobile app for banking?", "loan": "Would you take a personal loan?"}


def explain(p, topic):
    """Shows WHY the persona has this opinion: every factor, its weight and its contribution."""
    terms = topic_terms(p, topic)
    rows = [{"Factor": n, "Weight": w, "Persona value": round(v, 2), "Contribution": round(w * v, 2)}
            for n, w, v in terms]
    score = topic_score(p, topic)
    print(pd.DataFrame(rows).sort_values("Contribution", ascending=False).to_string(index=False))
    print(f"  Total score = {score:.2f}  ->  stance: {to_stance(score).upper()}")
    return score


def what_if(p, topic):
    """Counterfactual: what small change in the persona would flip the answer?"""
    base = to_stance(topic_score(p, topic))
    flip = {"low": "high", "medium": "high", "high": "low", "conservative": "aggressive",
            "balanced": "aggressive", "aggressive": "conservative"}
    for field in ["tech_savviness", "risk_appetite", "price_sensitivity"]:
        q = copy.deepcopy(p)
        q["behavior"][field] = flip[p["behavior"][field]]                # change ONE trait
        new = to_stance(topic_score(q, topic))
        mark = "CHANGES" if new != base else "no change"
        print(f"  If {field} were '{q['behavior'][field]}' (was '{p['behavior'][field]}'): {new}  ({mark})")


def part3(gen):
    print("\n" + "=" * 70 + "\nPART 3: EXPLAINABLE QUESTIONS AND ANSWERS\n" + "=" * 70)
    people = make_people(gen, 200)
    young = next(x for x in people if lv(x["behavior"]["tech_savviness"]) == 1.0)    # a high-tech persona
    older = next(x for x in people if lv(x["behavior"]["tech_savviness"]) == 0.0)    # a low-tech persona
    for p in (young, older):
        d, b = p["demographics"], p["behavior"]
        print(f"\nPersona: {p['name']}, {d['age']}, {d['occupation']}, tech: {b['tech_savviness']}, "
              f"risk: {b['risk_appetite']}, price sensitivity: {b['price_sensitivity']}")
        for topic, q in QUESTIONS.items():
            print(f"\n  Q: {q}")
            explain(p, topic)
            what_if(p, topic)
    print("\n  WHY THIS IS EXPLAINABLE: every answer is a weighted sum of visible traits, so we can")
    print("  show exactly which trait caused the opinion, and test what would change it.")


# ======================= PART 4: MEMORY AND CONTEXT MANAGEMENT (after evaluation) =======================
def build_context(mem, pid, k=5):
    """Context sent to an LLM: a SHORT summary of opinions + only the last k exchanges (not the whole history)."""
    rows = mem.conn.execute("SELECT topic, content FROM memory WHERE persona_id=? AND kind='stance' "
                            "AND topic LIKE 'stance:%'", (pid,)).fetchall()
    summary = "Known opinions: " + ", ".join(f"{t.replace('stance:', '')}={c}" for t, c in rows)
    return summary + "\nRecent exchanges:\n" + mem.recent(pid, k)


def part4(gen):
    print("\n" + "=" * 70 + "\nPART 4: MEMORY AND CONTEXT MANAGEMENT\n" + "=" * 70)
    store = PersonaStore(":memory:")                 # temporary database, nothing saved on disk
    mem = PersonaMemory(store.conn)
    persona = gen.generate()
    store.create(persona)
    store.update(persona.persona_id, psychology=generate_psychology(asdict(persona)))
    pid = persona.persona_id
    qs = ["Would you use a mobile app?", "What about monthly fees?", "Would a savings feature help?",
          "Do you trust an AI chatbot?", "How do you feel about security?", "Would you take a loan?",
          "Do rewards matter to you?", "Do you like visiting a branch?"]
    stances = {}
    for i in range(40):                              # a LONG conversation of 40 questions
        topic, stance, _ = interview(store, mem, pid, qs[i % len(qs)])
        stances.setdefault(topic, set()).add(stance)
    full = sum(len(r[0]) for r in store.conn.execute(
        "SELECT content FROM memory WHERE persona_id=? AND kind='interview'", (pid,)))
    managed = len(build_context(mem, pid, k=5))
    print(f"  Conversation length: 40 questions")
    print(f"  Full history size      : {full} characters (grows with every question)")
    print(f"  Managed context size   : {managed} characters (opinion summary + last 5 exchanges)")
    print(f"  Context reduced by     : {100 * (1 - managed / full):.0f}%")
    conflicts = sum(len(v) > 1 for v in stances.values())
    print(f"  Topics where the persona contradicted itself: {conflicts} of {len(stances)}  (0 = fully consistent)")
    report.append({"section": "memory", "metric": "context reduction %", "value": round(100 * (1 - managed / full))})
    report.append({"section": "memory", "metric": "contradictions", "value": conflicts})
    print("\n  Two kinds of memory are used:")
    print("  - Long-term stance memory : one fixed opinion per topic, never changes (consistency).")
    print("  - Episodic memory         : the conversation log; only the LAST k exchanges go to the LLM (context management).")


# ======================= PART 5: IMPROVEMENTS =======================
def part5():
    print("\n" + "=" * 70 + "\nPART 5: IMPROVEMENTS (future work)\n" + "=" * 70)
    for i, t in enumerate([
        "Compare persona survey answers with a REAL survey to measure true accuracy.",
        "Replace hand-made rules with a model learned from real behavior data.",
        "Use a real LLM for natural answers, with the same stance memory for consistency.",
        "Summarize old conversation turns instead of dropping them (better long-term memory).",
        "Add more datasets (for example banking marketing data) for more countries and variety.",
        "Let stances change slowly with new information (realistic opinion change)."], 1):
        print(f"  {i}. {t}")


# ======================= MAIN =======================
if __name__ == "__main__":
    gen = ProfileGenerator(CSV_FILE if os.path.exists(CSV_FILE) else None)
    print("Dataset loaded:", "YES" if gen.df is not None else "NO (demo values used)")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 20)
    part1(gen)                                       # evaluation first
    part2(gen)                                       # trade-offs
    part3(gen)                                       # explainability
    part4(gen)                                       # memory and context management AFTER evaluation
    part5()                                          # improvements
    pd.DataFrame(report).to_csv("evaluation_report.csv", index=False)
    print("\nSaved: evaluation_report.csv")
