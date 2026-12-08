"""
MILESTONE 1 - Synthetic User Generation Platform (ONE FILE, every line explained)
Domain  : Banking / Fintech
Dataset : Kaggle "Bank Customer Churn" -> Churn_Modelling.csv (10,000 rows, 14 columns)

HOW TO RUN: keep Churn_Modelling.csv in the same folder, then click the Run (triangle) button in VS Code.

MILESTONE POINTS COVERED IN THIS FILE
  Point 2: Design persona data models        -> PART 2 (Demographics, Behavior, Persona)
  Point 3: Demographic + behavioral profiles -> PART 3 (ProfileGenerator)
  Point 4: Persona storage + lifecycle       -> PART 4 (PersonaStore)
  (Point 1, the study, is in the README / slides)
"""

# ======================= PART 1: IMPORTS AND SETTINGS =======================
import warnings                  # used to hide harmless warning messages
warnings.filterwarnings("ignore")  # keeps the output clean for the demo
import json                      # converts a persona to text (JSON) for the database and back
import os                        # used to delete the old database file for a fresh demo
import random                    # random choices and random numbers
import sqlite3                   # built-in lightweight database (saved in a single file)
import uuid                      # creates a unique ID for every persona
from dataclasses import dataclass, field, asdict   # easy way to define data structures
from datetime import datetime    # current time for timestamps

import pandas as pd              # reads the CSV dataset

CSV_FILE = "Churn_Modelling.csv"   # dataset file name (must be in the same folder)
DB_FILE = "personas.db"            # database file that will be created
NUM_PERSONAS = 10                  # how many personas to generate

# Lifecycle rules: key = current status, value = statuses it is allowed to move to
ALLOWED = {
    "created": ["active", "deleted"],     # a new persona can be activated or deleted
    "active": ["archived", "deleted"],    # an active persona can be archived or deleted
    "archived": ["active", "deleted"],    # an archived persona can be re-activated or deleted
    "deleted": [],                        # deleted is the final state, no way back
}


# ======================= PART 2: DATA MODEL (Milestone point 2) =======================
@dataclass
class Demographics:                 # WHO the person is
    age: int                        # age in years
    gender: str                     # Male / Female
    country: str                    # France / Spain / Germany (from the dataset)
    income_band: str                # low / middle / high (derived from salary)
    occupation: str                 # job title


@dataclass
class Behavior:                     # HOW the person acts
    openness: float                 # Big Five personality scores, each between 0 and 1
    conscientiousness: float
    extraversion: float
    agreeableness: float
    neuroticism: float
    tech_savviness: str             # low / medium / high
    risk_appetite: str              # conservative / balanced / aggressive
    price_sensitivity: str          # low / medium / high
    product_usage: str              # light / regular / heavy
    loyalty: str                    # low / medium / high


@dataclass
class Persona:                      # the full persona = demographics + behavior + meta data
    persona_id: str                 # unique ID
    name: str                       # persona name
    demographics: Demographics      # the "who" part
    behavior: Behavior              # the "how" part
    backstory: str = ""             # text prompt for the LLM (filled in after generation)
    status: str = "created"         # every new persona starts as "created"
    created_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())  # creation time
    updated_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())  # last update time
    version: int = 1                # goes up by 1 on every update


# ======================= PART 3: PROFILE GENERATION (Milestone point 3) =======================
FIRST = ["Aarav", "Diya", "Rohan", "Sneha", "Vikram", "Ananya", "Karan", "Meera", "Arjun", "Pooja"]
LAST = ["Sharma", "Verma", "Iyer", "Singh", "Patel", "Reddy", "Khan", "Das", "Gupta", "Nair"]
JOBS = ["Software Engineer", "Teacher", "Shop Owner", "Nurse", "Accountant",
        "Freelancer", "Driver", "Manager"]   # random job list (Retired and Student are assigned by age rule)


class ProfileGenerator:
    def __init__(self, csv_path=None, seed=42):
        random.seed(seed)                                  # makes random choices repeatable
        self.df = pd.read_csv(csv_path) if csv_path else None   # load dataset if a path is given

    def _income_band(self, salary):                        # turns a salary number into a label
        if salary < 50000:
            return "low"                                   # below 50,000 -> low income
        if salary < 120000:
            return "middle"                                # below 120,000 -> middle income
        return "high"                                      # otherwise -> high income

    def _sample_row(self):                                 # picks ONE customer's data
        if self.df is None:                                # no dataset loaded -> make demo values
            return {"Age": random.randint(18, 70), "Gender": random.choice(["Male", "Female"]),
                    "Geography": random.choice(["France", "Spain", "Germany"]),
                    "EstimatedSalary": random.randint(10000, 200000),
                    "NumOfProducts": random.randint(1, 4), "IsActiveMember": random.randint(0, 1),
                    "Tenure": random.randint(0, 10), "CreditScore": random.randint(350, 850)}
        return self.df.sample(1).iloc[0].to_dict()         # random real row from the CSV as a dictionary

    def generate(self):                                    # builds ONE complete persona
        r = self._sample_row()                             # 1. get one real customer row
        age = int(r["Age"])                                # 2. read the age as a whole number

        demo = Demographics(                               # 3. demographics: mostly copied from the row
            age=age,
            gender=r["Gender"],                            # copied directly
            country=r["Geography"],                        # copied directly
            income_band=self._income_band(r["EstimatedSalary"]),   # derived from salary
            occupation=("Retired" if age > 62 else "Student" if age < 25     # retired if older than 62, student if under 25
                        else random.choice(JOBS)),                           # everyone else gets a random job
        )

        # 4. behavior rules (derived from dataset columns)
        tech = "high" if age < 35 else "medium" if age < 55 else "low"    # younger -> more tech savvy
        risk = ("aggressive" if r["CreditScore"] > 720 and age < 40       # high credit + young -> aggressive
                else "conservative" if age > 55                           # older -> conservative
                else "balanced")                                          # everyone else -> balanced
        usage = ("heavy" if r["NumOfProducts"] >= 3                       # 3+ products -> heavy user
                 else "regular" if r["IsActiveMember"]                    # active member -> regular user
                 else "light")                                            # otherwise light user
        loyalty = ("high" if r["Tenure"] >= 7                             # 7+ years with the bank -> high
                   else "medium" if r["Tenure"] >= 3                      # 3+ years -> medium
                   else "low")                                            # less than 3 years -> low

        beh = Behavior(                                    # 5. behavior object
            openness=round(random.random(), 2),            # random personality scores (0 to 1) add diversity
            conscientiousness=round(random.random(), 2),
            extraversion=round(random.random(), 2),
            agreeableness=round(random.random(), 2),
            neuroticism=round(random.random(), 2),
            tech_savviness=tech,
            risk_appetite=risk,
            price_sensitivity="high" if demo.income_band == "low" else "medium",  # low income -> price sensitive
            product_usage=usage,
            loyalty=loyalty,
        )

        name = f"{random.choice(FIRST)} {random.choice(LAST)}"    # 6. random full name
        p = Persona(str(uuid.uuid4()), name, demo, beh)           # 7. create persona with a unique ID
        p.backstory = self.to_prompt(p)                           # 8. build the LLM prompt text
        return p                                                  # 9. give the persona back

    @staticmethod
    def to_prompt(p):                                      # persona -> paragraph for the LLM (used in Milestone 2)
        d, b = p.demographics, p.behavior                  # short names for the two parts
        return (f"You are {p.name}, a {d.age}-year-old {d.gender.lower()} {d.occupation} from {d.country} "
                f"with {d.income_band} income. You are {b.tech_savviness} in tech skills, "
                f"{b.risk_appetite} with money, {b.price_sensitivity} price-sensitive, a {b.product_usage} "
                f"user of banking products and {b.loyalty} in brand loyalty. Answer product questions "
                f"strictly in this character.")


# ======================= PART 4: STORAGE + LIFECYCLE (Milestone point 4) =======================
class PersonaStore:
    def __init__(self, db=DB_FILE):
        self.conn = sqlite3.connect(db)                    # open (or create) the database file
        self.conn.execute("""CREATE TABLE IF NOT EXISTS personas(
            persona_id TEXT PRIMARY KEY, name TEXT, data TEXT, status TEXT,
            version INTEGER, created_at TEXT, updated_at TEXT)""")   # table that stores personas
        self.conn.execute("""CREATE TABLE IF NOT EXISTS audit_log(
            id INTEGER PRIMARY KEY AUTOINCREMENT, persona_id TEXT, action TEXT, ts TEXT)""")  # history table

    def _log(self, pid, action):                           # writes one line in the audit log
        self.conn.execute("INSERT INTO audit_log(persona_id,action,ts) VALUES(?,?,?)",
                          (pid, action, datetime.utcnow().isoformat()))

    def create(self, p):                                   # CREATE: save a new persona
        self.conn.execute("INSERT INTO personas VALUES(?,?,?,?,?,?,?)",
                          (p.persona_id, p.name, json.dumps(asdict(p)), p.status,
                           p.version, p.created_at, p.updated_at))   # whole persona saved as JSON text
        self._log(p.persona_id, "create")                  # record the action
        self.conn.commit()                                 # make the save permanent

    def get(self, pid):                                    # READ: fetch one persona by ID
        row = self.conn.execute("SELECT data FROM personas WHERE persona_id=?", (pid,)).fetchone()
        return json.loads(row[0]) if row else None         # JSON text -> dictionary (or None if missing)

    def list(self, status=None):                           # READ: list personas, optionally by status
        q, a = "SELECT persona_id,name,status FROM personas", ()
        if status:                                         # add a filter if a status is given
            q, a = q + " WHERE status=?", (status,)
        return self.conn.execute(q, a).fetchall()

    def update(self, pid, **changes):                      # UPDATE: change fields of a persona
        data = self.get(pid)                               # load the current persona
        data.update(changes)                               # apply the changes
        data["version"] += 1                               # version goes up by 1
        data["updated_at"] = datetime.utcnow().isoformat() # refresh the update time
        self.conn.execute("UPDATE personas SET data=?,version=?,updated_at=? WHERE persona_id=?",
                          (json.dumps(data), data["version"], data["updated_at"], pid))
        self._log(pid, "update")                           # record the action
        self.conn.commit()

    def transition(self, pid, new_status):                 # LIFECYCLE: move to a new status
        cur = self.get(pid)["status"]                      # current status
        if new_status not in ALLOWED[cur]:                 # check the lifecycle rules
            raise ValueError(f"Invalid transition {cur} -> {new_status}")   # block illegal moves
        self.update(pid, status=new_status)                # save the new status (version +1)
        self.conn.execute("UPDATE personas SET status=? WHERE persona_id=?", (new_status, pid))
        self._log(pid, f"{cur}->{new_status}")             # record e.g. "created->active"
        self.conn.commit()


# ======================= PART 5: MAIN PROGRAM (runs when you click Run) =======================
if __name__ == "__main__":
    if os.path.exists(DB_FILE):                            # delete old database so the count starts fresh
        os.remove(DB_FILE)

    gen = ProfileGenerator(CSV_FILE if os.path.exists(CSV_FILE) else None)   # use the CSV if it exists
    print("Dataset loaded:", "YES" if gen.df is not None else "NO (demo values used)")
    if gen.df is not None:
        print("Dataset size (rows, columns):", gen.df.shape)    # should show (10000, 14)

    store = PersonaStore()                                 # open the database
    ids = []                                               # remember each persona's ID
    for _ in range(NUM_PERSONAS):                          # repeat NUM_PERSONAS times
        p = gen.generate()                                 # make one persona from a real row
        store.create(p)                                    # save it in the database
        ids.append(p.persona_id)

    store.transition(ids[0], "active")                     # demo: created -> active
    store.transition(ids[0], "archived")                   # demo: active -> archived

    # ---- show the personas as a table (for mam) ----
    table = []
    for pid, _, _ in store.list():                         # go through all saved personas
        d = store.get(pid)
        table.append({"Name": d["name"], "Age": d["demographics"]["age"],
                      "Gender": d["demographics"]["gender"], "Country": d["demographics"]["country"],
                      "Income": d["demographics"]["income_band"], "Job": d["demographics"]["occupation"],
                      "Tech": d["behavior"]["tech_savviness"], "Risk": d["behavior"]["risk_appetite"],
                      "Usage": d["behavior"]["product_usage"], "Loyalty": d["behavior"]["loyalty"],
                      "Status": d["status"], "Version": d["version"]})
    pd.set_option("display.width", 250)                    # wide output so the table does not wrap
    print("\nTotal personas stored:", len(store.list()))
    print(pd.DataFrame(table).to_string(index=False))      # print the table
    pd.DataFrame(table).to_csv("personas_output.csv", index=False)   # also save it as a CSV for Excel

    print("\nSample persona prompt (this goes to the LLM in Milestone 2):")
    print(store.get(ids[1])["backstory"])                  # show one full prompt

    print("\nAudit log (last 5 actions):")
    for row in store.conn.execute("SELECT persona_id, action, ts FROM audit_log ORDER BY id DESC LIMIT 5"):
        print(row)                                         # proof that every action is recorded
