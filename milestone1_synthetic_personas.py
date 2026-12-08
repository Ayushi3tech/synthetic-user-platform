"""
Milestone 1 - Synthetic User Generation Platform
Domain: Banking / Fintech (Kaggle: "Bank Customer Churn" dataset, Churn_Modelling.csv)

Covers:
  Task 2: persona data model
  Task 3: demographic + behavioral profile generation
  Task 4: persona storage + lifecycle management (SQLite)

Run:  python milestone1_synthetic_personas.py --csv Churn_Modelling.csv --n 20
If no CSV is given, it falls back to built-in demo distributions.
"""
import argparse
import json
import random
import sqlite3
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime

import pandas as pd

LIFECYCLE = ["created", "active", "archived", "deleted"]
ALLOWED = {
    "created": ["active", "deleted"],
    "active": ["archived", "deleted"],
    "archived": ["active", "deleted"],
    "deleted": [],
}


# ---------- Task 2: data model ----------
@dataclass
class Demographics:
    age: int
    gender: str
    country: str
    income_band: str
    occupation: str


@dataclass
class Behavior:
    openness: float            # Big Five traits (0-1)
    conscientiousness: float
    extraversion: float
    agreeableness: float
    neuroticism: float
    tech_savviness: str        # low / medium / high
    risk_appetite: str         # conservative / balanced / aggressive
    price_sensitivity: str     # low / medium / high
    product_usage: str         # light / regular / heavy
    loyalty: str               # low / medium / high


@dataclass
class Persona:
    persona_id: str
    name: str
    demographics: Demographics
    behavior: Behavior
    backstory: str = ""
    status: str = "created"
    created_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    updated_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    version: int = 1


# ---------- Task 3: generation ----------
FIRST = ["Aarav", "Diya", "Rohan", "Sneha", "Vikram", "Ananya", "Karan", "Meera", "Arjun", "Pooja"]
LAST = ["Sharma", "Verma", "Iyer", "Singh", "Patel", "Reddy", "Khan", "Das", "Gupta", "Nair"]
JOBS = ["Software Engineer", "Teacher", "Shop Owner", "Student", "Nurse", "Accountant",
        "Freelancer", "Driver", "Manager", "Retired"]


class ProfileGenerator:
    def __init__(self, csv_path=None, seed=42):
        random.seed(seed)
        self.df = pd.read_csv(csv_path) if csv_path else None

    def _income_band(self, salary):
        if salary < 50000: return "low"
        if salary < 120000: return "middle"
        return "high"

    def _sample_row(self):
        if self.df is None:
            return {"Age": random.randint(18, 70), "Gender": random.choice(["Male", "Female"]),
                    "Geography": random.choice(["France", "Spain", "Germany"]),
                    "EstimatedSalary": random.randint(10000, 200000),
                    "Balance": random.choice([0, random.randint(1000, 150000)]),
                    "NumOfProducts": random.randint(1, 4), "IsActiveMember": random.randint(0, 1),
                    "Tenure": random.randint(0, 10), "CreditScore": random.randint(350, 850)}
        return self.df.sample(1).iloc[0].to_dict()

    def generate(self) -> Persona:
        r = self._sample_row()
        age = int(r["Age"])
        demo = Demographics(
            age=age, gender=r["Gender"], country=r["Geography"],
            income_band=self._income_band(r["EstimatedSalary"]),
            occupation="Retired" if age > 62 else random.choice(JOBS[:-1]),
        )
        # behaviour derived from real columns + controlled randomness
        tech = "high" if age < 35 else "medium" if age < 55 else "low"
        risk = "aggressive" if r["CreditScore"] > 720 and age < 40 else \
               "conservative" if age > 55 else "balanced"
        usage = "heavy" if r["NumOfProducts"] >= 3 else "regular" if r["IsActiveMember"] else "light"
        loyalty = "high" if r["Tenure"] >= 7 else "medium" if r["Tenure"] >= 3 else "low"
        beh = Behavior(
            openness=round(random.random(), 2), conscientiousness=round(random.random(), 2),
            extraversion=round(random.random(), 2), agreeableness=round(random.random(), 2),
            neuroticism=round(random.random(), 2), tech_savviness=tech, risk_appetite=risk,
            price_sensitivity="high" if demo.income_band == "low" else "medium",
            product_usage=usage, loyalty=loyalty,
        )
        name = f"{random.choice(FIRST)} {random.choice(LAST)}"
        p = Persona(str(uuid.uuid4()), name, demo, beh)
        p.backstory = self.to_prompt(p)
        return p

    @staticmethod
    def to_prompt(p: Persona) -> str:
        """Text used later (Milestone 2) as the LLM system prompt for simulation."""
        d, b = p.demographics, p.behavior
        return (f"You are {p.name}, a {d.age}-year-old {d.gender.lower()} {d.occupation} from {d.country} "
                f"with {d.income_band} income. You are {b.tech_savviness} in tech skills, "
                f"{b.risk_appetite} with money, {b.price_sensitivity} price-sensitive, a {b.product_usage} "
                f"user of banking products and {b.loyalty} in brand loyalty. Answer product questions "
                f"strictly in this character.")


# ---------- Task 4: storage + lifecycle ----------
class PersonaStore:
    def __init__(self, db="personas.db"):
        self.conn = sqlite3.connect(db)
        self.conn.execute("""CREATE TABLE IF NOT EXISTS personas(
            persona_id TEXT PRIMARY KEY, name TEXT, data TEXT, status TEXT,
            version INTEGER, created_at TEXT, updated_at TEXT)""")
        self.conn.execute("""CREATE TABLE IF NOT EXISTS audit_log(
            id INTEGER PRIMARY KEY AUTOINCREMENT, persona_id TEXT, action TEXT, ts TEXT)""")

    def _log(self, pid, action):
        self.conn.execute("INSERT INTO audit_log(persona_id,action,ts) VALUES(?,?,?)",
                          (pid, action, datetime.utcnow().isoformat()))

    def create(self, p: Persona):
        self.conn.execute("INSERT INTO personas VALUES(?,?,?,?,?,?,?)",
                          (p.persona_id, p.name, json.dumps(asdict(p)), p.status,
                           p.version, p.created_at, p.updated_at))
        self._log(p.persona_id, "create"); self.conn.commit()

    def get(self, pid):
        row = self.conn.execute("SELECT data FROM personas WHERE persona_id=?", (pid,)).fetchone()
        return json.loads(row[0]) if row else None

    def list(self, status=None):
        q, a = "SELECT persona_id,name,status FROM personas", ()
        if status:
            q, a = q + " WHERE status=?", (status,)
        return self.conn.execute(q, a).fetchall()

    def update(self, pid, **changes):
        data = self.get(pid)
        data.update(changes)
        data["version"] += 1
        data["updated_at"] = datetime.utcnow().isoformat()
        self.conn.execute("UPDATE personas SET data=?,version=?,updated_at=? WHERE persona_id=?",
                          (json.dumps(data), data["version"], data["updated_at"], pid))
        self._log(pid, "update"); self.conn.commit()

    def transition(self, pid, new_status):
        cur = self.get(pid)["status"]
        if new_status not in ALLOWED[cur]:
            raise ValueError(f"Invalid transition {cur} -> {new_status}")
        self.update(pid, status=new_status)
        self.conn.execute("UPDATE personas SET status=? WHERE persona_id=?", (new_status, pid))
        self._log(pid, f"{cur}->{new_status}"); self.conn.commit()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=None)
    ap.add_argument("--n", type=int, default=10)
    args = ap.parse_args()

    gen, store = ProfileGenerator(args.csv), PersonaStore()
    ids = []
    for _ in range(args.n):
        p = gen.generate(); store.create(p); ids.append(p.persona_id)

    store.transition(ids[0], "active")      # demo lifecycle
    store.transition(ids[0], "archived")
    print("Total personas:", len(store.list()))
    print("Active:", store.list("active"))
    print("Sample persona prompt:\n", store.get(ids[1])["backstory"])
