# Synthetic User Generation Platform (Milestones 1 and 2)

**Domain:** Banking  
**Dataset:** Kaggle Bank Customer Churn (`Churn_Modelling.csv`)

Dataset: https://www.kaggle.com/datasets/shubh0799/churn-modelling

Put `Churn_Modelling.csv` in this folder, then run (in this order):

Synthetic User Generation Platform (Banking)

A Python project that creates virtual bank customers (personas) and uses them to
test product features and marketing campaigns, simulate customer journeys, and
analyze simulated feedback. Results are shown on a dashboard website.
Milestone 1: Persona generation and storage
- Defines the persona data model (demographics, behavior, personality)
- Generates personas by sampling rows from the dataset, with a backstory
- Stores personas in SQLite with a lifecycle (created, active, archived, deleted),
  versions and an audit log

Milestone 2: Psychology, interviews, surveys and memory
- Adds Big Five personality, decision style, preferred channel and motivators
- Persona interviews: trait scores turn into a stance and an answer
- Survey answers on a 1 to 5 scale
- Memory table so a persona answers consistently when asked again
- Validation checks for realism, consistency and diversity

 Milestone 3: Simulation and experiments
- Tests 6 bank features and 5 marketing campaigns on 2,000 virtual users
- 5-stage journey: awareness, consideration, trial, adoption, retention
- A/B testing with a z-test
- Feedback stored in SQLite and analyzed for sentiment, themes and segments

 Milestone 4: Dashboard, reports and evaluation
- Dashboard website with Home, Generate, Library and Results pages
- Automated report and technical report
- 13 evaluation tests (realism, diversity, consistency, response quality)
- Speed benchmark and campaign targeting optimization (about 22% uplift)
All files must stay in the same folder.

**Setup:**
```bash
pip install -r requirements.txt
```
