SynthUsersHomeGenerateLibraryResults

# Test products on virtual customers, before real ones.

A synthetic user platform for banking. It creates realistic personas, simulates their interviews and journeys, and shows what they would think of new features and campaigns.

Simulated users**2,000**

Journeys**12,000**

Best feature**AI chatbot assistant**

Tests passed**13/13**

## How it works

Four steps from data to insight.

*1*

**Generate**\
Personas built from a public bank customer dataset.

*2*

**Add psychology**\
Big Five personality, preferences and memory.

*3*

**Simulate**\
Feature tests, campaigns and 5-stage journeys.

*4*

**Analyze**\
Dashboards, reports and validation checks.

⚡

### Persona generation

Choose traits and create new virtual customers instantly.

📚

### Persona library

Search and filter the generated customers.

📈

### Simulation results

Funnels, campaigns, feedback and test results.

## Persona generation

Pick traits (or leave on Any for random) and generate virtual customers. This page runs a lightweight in-browser version of the Python generator.

## Persona library

Customers produced by the Python generator from the dataset. Tap a card for the backstory and predicted ratings.

SearchCountryGenderTech skill

## Simulation results

2,000 virtual users, 12,000 journeys, 6 features, 5 campaigns.

Simulated users**2,000**

Journeys**12,000**

Best feature**AI chatbot assistant**

Tests passed**13/13**

A/B winner**C2**

Targeting uplift**22.1%**

### Average feature rating (1-5)

AI chatbot assistant

**3.3**

Biometric login

**3.2**

Zero-fee savings account

**3.2**

Redesigned mobile app

**3.2**

Cashback credit card

**3.0**

Instant personal loan

**3.0**

### Journey funnel: % of users retained

Redesigned mobile app

**14.7%**

Zero-fee savings account

**16.3%**

AI chatbot assistant

**13.6%**

Cashback credit card

**9.9%**

Biometric login

**12.3%**

Instant personal loan

**8.2%**

### Campaign conversion %

C1 Save more, pay less

**18.7%**

C2 Your bank in your pocket

**18.9%**

C3 Your money, protected

**23.9%**

C4 Talk to a real person

**15.8%**

C5 Grow your wealth

**15.3%**

A/B test: C2 19.7% vs C4 16.0% (p=0.0307, C2)

### Top complaint themes

not relevant

**4129.0**

privacy/security

**2043.0**

cost

**1989.0**

complexity

**1117.0**

trust

**500.0**

### Where users drop off

| drop_stage | drop_reason | users |
| --- | --- | --- |
| awareness | never noticed the offer | 4528 |
| consideration | not relevant to their needs | 2798 |
| trial | too much friction | 836 |
| adoption | trial did not meet expectations | 724 |
| trial | worry: privacy/security | 603 |
| retention | churned after adopting | 520 |

### Best campaign per segment (optimization)

| segment | campaign_name | exp_conv_pct |
| --- | --- | --- |
| 30-44 / tech high | Your bank in your pocket | 36.4 |
| 30-44 / tech medium | Your money, protected | 23.8 |
| 45-59 / tech low | Your money, protected | 22.3 |
| 45-59 / tech medium | Your money, protected | 24.0 |
| 60+ / tech low | Your money, protected | 25.0 |
| \<30 / tech high | Your bank in your pocket | 37.9 |

### Validation and realism tests

| criterion | test | value | pass |
| --- | --- | --- | --- |
| Product testing / journeys | Funnel never grows from stage to stage | awareness >= consideration >= ... >= retention | True |
| Product testing / journeys | Same seed gives identical journeys | 200 personas x 6 features run twice | True |
| Product testing / journeys | Tech-savvy personas rate the mobile app higher | correlation = 0.78 (need > 0.30) | True |
| Product testing / journeys | Price-sensitive personas rate zero-fee savings higher | correlation = 0.79 (need > 0.30) | True |
| Product testing / journeys | Text analysis agrees with star ratings | agreement = 100.0% (need > 85%) | True |
| Product testing / journeys | A/B groups are balanced | n_A=1000, n_B=1000 | True |
| Product testing / journeys | Features differ in popularity (not all equal) | best-worst average rating gap = 0.31 | True |
| Diversity | Gender share gap vs dataset | 0.004 | True |
| Realism | Country share gap vs dataset | 0.004 | True |
| Realism | Mean age gap vs dataset (years) | 0.05 | True |
| Diversity | Min Big Five std dev | 0.29 | True |
| Diversity | Distinct persona combos | 89 | True |
| Consistency | Same seed -> identical journeys | True | True |

SynthUsers | public Bank Customer Churn dataset | all customers are simulated