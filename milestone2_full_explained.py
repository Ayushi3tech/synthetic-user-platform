
import warnings                     
warnings.filterwarnings("ignore")
import hashlib                      
import json                         
import os                           
import random                       
import re                           
from dataclasses import asdict      
import pandas as pd 
from milestone1_full_explained import ProfileGenerator, PersonaStore  
CSV_FILE = "Churn_Modelling.csv"    
DB_FILE = "personas_m2.db"          
NUM_PERSONAS = 30                  
N_VALIDATE = 300                    
LLM_MODEL = "claude-sonnet-5-5"     
LEVEL = {"low": 0.0, "medium": 0.5, "high": 1.0,                  
         "conservative": 0.0, "balanced": 0.5, "aggressive": 1.0,
         "light": 0.0, "regular": 0.5, "heavy": 1.0, "middle": 0.5}
def lv(word):                       
    return LEVEL[word]
def clip(x, lo=0.0, hi=1.0):      
    return max(lo, min(hi, x))
def rng_for(*parts):               
    seed = int(hashlib.md5("|".join(parts).encode()).hexdigest()[:8], 16)
    return random.Random(seed)
def generate_psychology(p):
    """Builds psychology + preferences from the Big Five scores and the persona's behavior."""
    b, d = p["behavior"], p["demographics"]
    tech, risk, price = lv(b["tech_savviness"]), lv(b["risk_appetite"]), lv(b["price_sensitivity"])
    O, C, E, A, N = (b["openness"], b["conscientiousness"], b["extraversion"],
                     b["agreeableness"], b["neuroticism"])
    if C > 0.6:
        decision = "analytical"                     
    elif C < 0.35:
        decision = "impulsive"                    
    else:
        decision = "balanced"
    if N > 0.65:
        decision = "cautious"                     
    style = "expressive" if E > 0.55 else "reserved"       
    trust_ai = "high" if (tech + O) / 2 > 0.65 else "low" if (tech + O) / 2 < 0.35 else "medium"
    channel = "mobile app" if tech >= 0.8 else "branch visit" if tech <= 0.2 else "website"
    motivators = []                                  
    if risk <= 0.2 or N > 0.6:
        motivators.append("security")
    if price >= 0.5:
        motivators.append("cashback and low fees")
    if tech >= 0.8:
        motivators.append("convenience")
    if tech <= 0.2 or A > 0.65:
        motivators.append("personal service")
    if risk >= 0.8:
        motivators.append("high returns")
    if not motivators:
        motivators.append("trust in the bank")
    age = d["age"]                                  
    goal = ("build savings and plan a first home" if age < 30 else
            "home loan and family security" if age < 50 else
            "retirement planning" if age <= 62 else "stable income and safety")
    return {"decision_style": decision, "communication_style": style, "trust_in_ai": trust_ai,
            "preferred_channel": channel, "motivators": motivators, "top_motivator": motivators[0],
            "financial_goal": goal}
class PersonaMemory:
    """Remembers what each persona said, so the same persona never contradicts itself."""
    def __init__(self, conn):
        self.conn = conn                                          
        self.conn.execute("""CREATE TABLE IF NOT EXISTS memory(
            id INTEGER PRIMARY KEY AUTOINCREMENT, persona_id TEXT, kind TEXT,
            topic TEXT, content TEXT)""")                         
    def remember(self, pid, kind, topic, content):           
        self.conn.execute("INSERT INTO memory(persona_id,kind,topic,content) VALUES(?,?,?,?)",
                          (pid, kind, topic, content))
        self.conn.commit()
    def recall(self, pid, topic):                                
        row = self.conn.execute("SELECT content FROM memory WHERE persona_id=? AND kind='stance' "
                                "AND topic=? ORDER BY id LIMIT 1", (pid, topic)).fetchone()
        return row[0] if row else None                           
    def talked_about(self, pid, topic):                         
        row = self.conn.execute("SELECT 1 FROM memory WHERE persona_id=? AND kind='interview' "
                                "AND topic=? LIMIT 1", (pid, topic)).fetchone()
        return row is not None
    def recent(self, pid, k=5):                                 
        rows = self.conn.execute("SELECT content FROM memory WHERE persona_id=? AND kind='interview' "
                                 "ORDER BY id DESC LIMIT ?", (pid, k)).fetchall()
        return "\n".join(r[0] for r in reversed(rows))
TOPIC_WORDS = {                                
    "security": ["secure", "security", "safe", "fraud", "privacy"],
    "fees": ["fee", "fees", "charge", "charges", "cost", "price"],
    "loan": ["loan", "loans", "credit", "borrow", "emi"],
    "savings": ["saving", "savings", "interest", "deposit"],
    "rewards": ["cashback", "reward", "rewards", "offer", "discount"],
    "ai": ["ai", "chatbot", "bot", "assistant"],
    "branch": ["branch", "visit", "in-person"],
    "app": ["app", "apps", "mobile", "digital", "online"],
}
def detect_topic(question):                      
    q = question.lower()
    for topic, words in TOPIC_WORDS.items():
        for w in words:
            if re.search(r"\b" + re.escape(w) + r"\b", q):
                return topic
    return "general"
def topic_terms(p, topic):
    """EXPLAINABLE version: returns the list of (factor, weight, value) that build the opinion score."""
    b, d = p["behavior"], p["demographics"]
    tech, risk, price = lv(b["tech_savviness"]), lv(b["risk_appetite"]), lv(b["price_sensitivity"])
    loyal, usage, income = lv(b["loyalty"]), lv(b["product_usage"]), lv(d["income_band"])
    O, E, N = b["openness"], b["extraversion"], b["neuroticism"]
    older = 1.0 if d["age"] > 55 else 0.0
    terms = {                                  
        "app": [("tech savviness", 0.55, tech), ("openness", 0.25, O), ("product usage", 0.20, usage)],
        "branch": [("baseline", 1.0, 1.0), ("tech savviness", -0.55, tech), ("openness", -0.25, O),
                   ("product usage", -0.20, usage), ("extraversion above average", 0.15, E - 0.5)],
        "savings": [("price sensitivity", 0.4, price), ("low risk appetite", 0.3, 1 - risk), ("loyalty", 0.3, loyal)],
        "fees": [("price sensitivity", 0.7, price), ("low income", 0.3, 1 - income)],
        "loan": [("risk appetite", 0.6, risk), ("income", 0.2, income), ("openness", 0.2, O)],
        "ai": [("tech savviness", 0.5, tech), ("openness", 0.3, O), ("calmness (low neuroticism)", 0.2, 1 - N)],
        "security": [("neuroticism", 0.5, N), ("low risk appetite", 0.3, 1 - risk), ("age over 55", 0.2, older)],
        "rewards": [("price sensitivity", 0.6, price), ("low loyalty", 0.2, 1 - loyal), ("openness", 0.2, O)],
        "general": [("openness", 0.5, O), ("calmness (low neuroticism)", 0.3, 1 - N), ("loyalty", 0.2, loyal)],
    }
    return terms[topic]
def topic_score(p, topic):
    """How positive (0 to 1) this persona is about a topic = sum of weight x value of every factor."""
    return clip(sum(w * v for _, w, v in topic_terms(p, topic)))
ANSWERS = {                                      
    "app": {"positive": "I already do most of my banking on my phone and I would happily use a new app feature.",
            "neutral": "I use the app sometimes, but it depends on how simple it is.",
            "negative": "I am not comfortable with apps, I prefer a more traditional way."},
    "branch": {"positive": "I like visiting the branch, talking to a person makes me feel confident.",
               "neutral": "I go to the branch only when there is a real need.",
               "negative": "I avoid branches, they waste my time."},
    "savings": {"positive": "A savings feature with good interest would definitely interest me.",
                "neutral": "I would look at the interest rate and the conditions first.",
                "negative": "I am not really looking for new savings products right now."},
    "fees": {"positive": "Fees matter a lot to me, I always compare charges before choosing a bank.",
             "neutral": "Fees matter, but they are not my only concern.",
             "negative": "I do not worry much about small fees if the service is good."},
    "loan": {"positive": "I would consider a loan if the terms are clear, it can help me grow.",
             "neutral": "I would think about a loan only if I really needed one.",
             "negative": "I try to avoid loans, debt makes me uncomfortable."},
    "ai": {"positive": "I trust AI assistants for routine banking questions, they save time.",
           "neutral": "AI is fine for simple things, but I want a human for important matters.",
           "negative": "I do not trust AI chatbots with my money."},
    "security": {"positive": "Security is my first priority, I would never trade it for convenience.",
                 "neutral": "Security matters, but I also want things to be easy.",
                 "negative": "I do not think about security much, I trust the bank."},
    "rewards": {"positive": "Cashback and rewards can easily make me switch banks.",
                "neutral": "Rewards are nice, but they would not be the only reason to switch.",
                "negative": "Rewards do not influence me, I value reliability more."},
    "general": {"positive": "I am open to new banking ideas if they are useful.",
                "neutral": "I would need more details before forming an opinion.",
                "negative": "I am happy with how things are and do not want big changes."},
}
def to_stance(score):                              
    return "positive" if score >= 0.62 else "negative" if score < 0.38 else "neutral"
def llm_answer(p, topic, stance, context, question):
    """OPTIONAL: if ANTHROPIC_API_KEY is set, a real LLM answers in character. Otherwise returns None."""
    if not os.getenv("ANTHROPIC_API_KEY"):
        return None
    try:
        import anthropic                                         #
        client = anthropic.Anthropic()
        system = (p["backstory"] + "\nYour psychology: " + json.dumps(p["psychology"]) +
                  f"\nYour stance on this topic is: {stance}. Never contradict it." +
                  "\nWhat you already said earlier:\n" + context + "\nReply in 2 sentences, in character.")
        r = client.messages.create(model=LLM_MODEL, max_tokens=200, system=system,
                                   messages=[{"role": "user", "content": question}])
        return r.content[0].text.strip()
    except Exception:
        return None                                             
def soften(text):                                
    return text if text.startswith(("I ", "AI ", "I'")) else text[0].lower() + text[1:]
def interview(store, mem, pid, question):
    """Asks one interview question to one persona and returns (topic, stance, answer)."""
    p = store.get(pid)                                        
    topic = detect_topic(question)                            
    stance = mem.recall(pid, "stance:" + topic)                  
    if stance is None:                                           
        stance = to_stance(topic_score(p, topic))
        mem.remember(pid, "stance", "stance:" + topic, stance)
    repeat = mem.talked_about(pid, topic)                        
    text = llm_answer(p, topic, stance, mem.recent(pid), question) or ANSWERS[topic][stance]
    if repeat:
        text = "As I said earlier, " + soften(text)           
    elif p["psychology"]["communication_style"] == "expressive":
        text = "Honestly, " + soften(text)                     
    mem.remember(pid, "interview", topic, f"Q: {question} | A: {text}")
    return topic, stance, text
SURVEY = {                                          
    "S1": ("I would use a mobile app for most of my banking.", "app"),
    "S2": ("I prefer visiting a branch over using digital channels.", "branch"),
    "S3": ("A new savings feature with higher interest would attract me.", "savings"),
    "S4": ("Monthly fees strongly affect my choice of bank.", "fees"),
    "S5": ("I would try a personal loan offered inside the app.", "loan"),
    "S6": ("I trust AI chatbots to handle my banking queries.", "ai"),
    "S7": ("Security matters more to me than convenience.", "security"),
    "S8": ("Cashback and rewards would make me switch banks.", "rewards"),
}
def likert(p, item_id, topic):                     
    noise = rng_for(p["persona_id"], item_id).gauss(0, 0.35)     
    return int(clip(round(1 + 4 * topic_score(p, topic) + noise), 1, 5))
def run_survey(store, mem, pid):                   
    p = store.get(pid)
    answers = {}
    for item_id, (_, topic) in SURVEY.items():
        saved = mem.recall(pid, "survey:" + item_id)             
        if saved is None:
            value = likert(p, item_id, topic)
            mem.remember(pid, "stance", "survey:" + item_id, str(value))
        else:
            value = int(saved)                                  
        answers[item_id] = value
    return answers
def validate(gen, store, mem):
    """Runs checks and returns a list of {check, passed, detail}."""
    checks = []
    def add(name, passed, detail):                 
        checks.append({"check": name, "result": "PASS" if passed else "FAIL", "detail": detail})
    big = []                                        
    for _ in range(N_VALIDATE):
        d = asdict(gen.generate())
        d["psychology"] = generate_psychology(d)
        big.append(d)
    num = lambda x: lv(x)                          
    if gen.df is not None:
        g_diff = abs((pd.Series([x["demographics"]["gender"] for x in big]).value_counts(normalize=True)
                      - gen.df["Gender"].value_counts(normalize=True)).dropna()).max()
        c_diff = abs((pd.Series([x["demographics"]["country"] for x in big]).value_counts(normalize=True)
                      - gen.df["Geography"].value_counts(normalize=True)).dropna()).max()
        a_diff = abs(pd.Series([x["demographics"]["age"] for x in big]).mean() - gen.df["Age"].mean())
        add("Gender split matches dataset", g_diff < 0.08, f"max difference {g_diff:.3f}")
        add("Country split matches dataset", c_diff < 0.08, f"max difference {c_diff:.3f}")
        add("Average age matches dataset", a_diff < 3, f"difference {a_diff:.1f} years")
    bad = 0
    for x in big:
        d, b = x["demographics"], x["behavior"]
        if d["occupation"] == "Retired" and d["age"] <= 62: bad += 1       
        if (d["occupation"] == "Student") != (d["age"] < 25): bad += 1       
        if d["age"] > 55 and b["risk_appetite"] != "conservative": bad += 1   
        if d["age"] < 35 and b["tech_savviness"] != "high": bad += 1          
        if (d["income_band"] == "low") != (b["price_sensitivity"] == "high"): bad += 1   
    add("No logical contradictions inside personas", bad == 0, f"{bad} violations in {N_VALIDATE} personas")
    df = pd.DataFrame({
        "tech": [num(x["behavior"]["tech_savviness"]) for x in big],
        "price": [num(x["behavior"]["price_sensitivity"]) for x in big],
        "S1": [likert(x, "S1", "app") for x in big],
        "S2": [likert(x, "S2", "branch") for x in big],
        "S4": [likert(x, "S4", "fees") for x in big]})
    add("Tech skill -> likes mobile app (correlation > 0.4)", df["tech"].corr(df["S1"]) > 0.4,
        f"correlation {df['tech'].corr(df['S1']):.2f}")
    add("Price sensitivity -> cares about fees (correlation > 0.4)", df["price"].corr(df["S4"]) > 0.4,
        f"correlation {df['price'].corr(df['S4']):.2f}")
    add("Opposite survey items move in opposite directions (S1 vs S2 < -0.4)", df["S1"].corr(df["S2"]) < -0.4,
        f"correlation {df['S1'].corr(df['S2']):.2f}")
    ids = [r[0] for r in store.list()][:10]
    same = sum(run_survey(store, mem, pid) == run_survey(store, mem, pid) for pid in ids)
    add("Same survey asked twice gives same answers", same == len(ids), f"{same}/{len(ids)} personas consistent")
    ok = 0
    for pid in ids:                                             
        s1 = interview(store, mem, pid, "Would you use a mobile app for banking?")[1]
        s2 = interview(store, mem, pid, "How do you feel about digital banking apps?")[1]
        ok += (s1 == s2)
    add("Rephrased question keeps the same stance", ok == len(ids), f"{ok}/{len(ids)} personas consistent")
    spread = min(pd.Series([x["behavior"][t] for x in big]).std()
                 for t in ["openness", "conscientiousness", "extraversion", "agreeableness", "neuroticism"])
    add("Personality scores are diverse (std > 0.2)", spread > 0.2, f"lowest std {spread:.2f}")
    keys = {(x["name"], x["demographics"]["age"], x["demographics"]["country"], x["demographics"]["occupation"],
             x["behavior"]["tech_savviness"], x["behavior"]["risk_appetite"], x["behavior"]["loyalty"]) for x in big}
    add("Personas are unique (>95% distinct)", len(keys) / len(big) > 0.95, f"{len(keys)}/{len(big)} distinct")
    types = {(x["behavior"]["tech_savviness"], x["behavior"]["risk_appetite"], x["behavior"]["loyalty"]) for x in big}
    add("At least 8 different customer types", len(types) >= 8, f"{len(types)} types found")
    return checks

if __name__ == "__main__":
    if os.path.exists(DB_FILE):
        os.remove(DB_FILE)                                      
    gen = ProfileGenerator(CSV_FILE if os.path.exists(CSV_FILE) else None)
    print("Dataset loaded:", "YES" if gen.df is not None else "NO (demo values used)")
    print("Interview mode:", "LLM (Claude)" if os.getenv("ANTHROPIC_API_KEY") else "Offline rule-based")
    store = PersonaStore(DB_FILE)
    mem = PersonaMemory(store.conn)
    ids = []
    for _ in range(NUM_PERSONAS):
        persona = gen.generate()
        store.create(persona)
        store.update(persona.persona_id, psychology=generate_psychology(asdict(persona)))
        ids.append(persona.persona_id)
    rows = []
    for pid in ids[:6]:
        x = store.get(pid)
        rows.append({"Name": x["name"], "Age": x["demographics"]["age"], "Decision": x["psychology"]["decision_style"],
                     "Style": x["psychology"]["communication_style"], "AI trust": x["psychology"]["trust_in_ai"],
                     "Channel": x["psychology"]["preferred_channel"], "Top motivator": x["psychology"]["top_motivator"],
                     "Goal": x["psychology"]["financial_goal"]})
    pd.set_option("display.width", 300)
    pd.set_option("display.max_columns", 20)
    print("\n=== STEP 1: Psychological traits and preferences (first 6 personas) ===")
    print(pd.DataFrame(rows).to_string(index=False))
    print("\n=== STEP 2: Synthetic interview ===")
    questions = ["Would you use a mobile app for banking?",
                 "What do you think about monthly fees?",
                 "Would a new savings feature interest you?",
                 "Do you trust an AI chatbot for banking help?",
                 "How do you feel about digital banking apps?"]     
    for pid in ids[:3]:
        x = store.get(pid)
        print(f"\n{x['name']} ({x['demographics']['age']}, {x['demographics']['occupation']}, "
              f"{x['behavior']['risk_appetite']}, tech: {x['behavior']['tech_savviness']})")
        for q in questions:
            topic, stance, ans = interview(store, mem, pid, q)
            print(f"  Q: {q}\n  A [{stance}]: {ans}")
    print("\n=== STEP 3: Synthetic survey (1 = strongly disagree, 5 = strongly agree) ===")
    results = []
    for pid in ids:
        results.append({"persona": store.get(pid)["name"], **run_survey(store, mem, pid)})
    sdf = pd.DataFrame(results)
    summary = [{"Item": k, "Statement": SURVEY[k][0], "Average": round(sdf[k].mean(), 2),
                "% Agree (4-5)": round((sdf[k] >= 4).mean() * 100)} for k in SURVEY]
    print(pd.DataFrame(summary).to_string(index=False))
    sdf.to_csv("survey_results.csv", index=False)
    print("\n=== STEP 4: Memory of the first persona (what the system remembers) ===")
    for row in store.conn.execute("SELECT kind, topic, content FROM memory WHERE persona_id=? "
                                  "AND kind='stance' AND topic LIKE 'stance:%'", (ids[0],)):
        print(" ", row[1], "->", row[2])
    print("\n=== STEP 5: Validation of realism and consistency ===")
    report = pd.DataFrame(validate(gen, store, mem))
    print(report.to_string(index=False))
    score = (report["result"] == "PASS").mean() * 100
    print(f"\nOVERALL REALISM + CONSISTENCY SCORE: {score:.0f}%  ({(report['result'] == 'PASS').sum()}/{len(report)} checks passed)")
    report.to_csv("validation_report.csv", index=False)
    print("\nSaved files: personas_m2.db, survey_results.csv, validation_report.csv")
