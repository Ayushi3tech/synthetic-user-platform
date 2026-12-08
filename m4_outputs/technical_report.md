# Technical Report: Synthetic User Generation Platform (Banking)

## 1. Objective
Generate realistic virtual bank customers and use them to simulate interviews, feature tests, campaigns and journeys, so product teams can predict reactions without real customer data.

## 2. Architecture
Churn_Modelling.csv -> M1 ProfileGenerator/PersonaStore (SQLite, lifecycle) -> M2 psychology, interviews, surveys, memory -> M3 Simulator (features, journeys, campaigns, A/B, feedback) -> M4 dashboard, reports, evaluation, optimization.

## 3. Methods
Weighted trait scoring, sigmoid decision probabilities per journey stage, seeded randomness for repeatability, Big Five personality traits, two-proportion z-test for A/B tests, keyword text analysis. Claude (claude-sonnet-5-5) is an optional text generator; no trained ML model is used by default.

## 4. Results
- **Most liked:** AI chatbot assistant (3.27/5). **Least liked:** Instant personal loan (2.96/5).
- **Biggest funnel leak per feature:** Redesigned mobile app loses 37.5% at consideration; Zero-fee savings account loses 36.8% at awareness; AI chatbot assistant loses 41.6% at trial; Cashback credit card loses 47.5% at trial; Biometric login loses 41.0% at trial; Instant personal loan loses 58.5% at trial.
- **Segment pattern:** for Redesigned mobile app, would-use ranges from 0% (age_group = 60+) to 88% (<30).
- **Campaigns:** best single campaign is Your money, protected; A/B test C2 vs C4: 19.7% vs 16.0% (p=0.0307, C2).
- **Optimization:** matching a campaign to each age/tech segment lifts expected conversion by 22.1% over the best single campaign.
- **Top complaints:** not relevant (4129), privacy/security (2043), cost (1989).
- **Speed:** 1425.0 users/sec at 1000.0 users.

## 5. Evaluation against criteria
| Criterion | Evidence |
|---|---|
| 1. Diversity, realism, consistency of personas | Distribution gaps vs dataset, Big Five spread, distinct combos, repeatable runs |
| 2. Quality/relevance of simulated responses | Trait-to-rating correlations, text vs rating agreement |
| 3. Product testing and journey simulation | 6 features, 5 campaigns, 5-stage funnel, A/B test, funnel monotonic check |
| 4. Accuracy/usefulness of analytics | Dashboard, automated insights, segment report, targeting optimization |
| 5. Completeness of implementation/testing/docs | 13/13 tests pass, benchmark, this report |

## 6. Performance
|   users |   generate_s |   simulate_s |   users_per_sec |
|--------:|-------------:|-------------:|----------------:|
|     250 |         0.17 |         0.06 |            1084 |
|     500 |         0.29 |         0.11 |            1258 |
|    1000 |         0.48 |         0.22 |            1425 |

## 7. Limitations
Personas follow programmed rules, so tests show internal consistency, not proof of real customer behavior. Calibrate weights with real survey data and use the Exited column for churn risk in future work.

## 8. How to demo
Run milestone1, milestone2, milestone3, then milestone4; open m4_outputs/dashboard.html; show automated_report.md and evaluation_report.csv.