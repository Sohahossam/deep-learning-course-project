# Maritime Guardian AI — 12-minute rehearsal
Allow five minutes for questions after the talk. Assignments below are a rehearsal plan using the supplied roles; each person should approve their own part. Use the PDF in full-screen mode.

## 1. Cover (0:00–0:30) — Samira
“Suppose the station reports five kilometres of visibility right now. Is the best six-hour forecast an AI model, or just the current measurement? That simple comparison is the starting point for our work. This study evaluates one part of Maritime Guardian: the visibility forecast.”

## 2. Question (0:30–1:20) — Samira
“We predict an observed visibility distance in metres at one, three and six hours. We want to see whether recent station history gives a neural network useful information beyond the current reading. The station is Alexandria International. It is an observation site near the coast, not a sensor on a moving tanker. Studies of airport nowcasting motivate the use of station data, but our task is continuous visibility regression with its own held-out test set.”

## 3. Data and leakage controls (1:20–2:40) — Samira
“The archive contains ten annual files indexed from 2015 through 2024. Our existing preprocessing interprets composite NOAA fields and combines reports with identical timestamps. We split by time, never by shuffling. We only score cases where both the current reading and the exact future reading are present. At the boundary between partitions, we do not let a training target come from validation or let a validation target come from test. A lag can come from the end of the previous partition because it predates the prediction. The latest raw records are not the same thing as the latest scored observations; the eligible held-out origins end in August 2023.”

## 4. Comparators (2:40–3:40) — Aya
“Persistence predicts that visibility stays where it is now. Ridge is our regularized linear model. Boosted trees provide a stronger nonlinear tabular comparison. We evaluate two neural variants, one with each input set. The dataset changes with the horizon because some exact future timestamps are unavailable, but within a horizon the models all see the same scoreable test cases.”

## 5. MLP and ablation (3:40–5:00) — Aya
“The network has three hidden layers with 64, 32 and 16 units and ReLU activations. It outputs a single visibility estimate for each horizon. We fit preprocessing on training data, then use validation MAE to choose the training checkpoint. We repeat both MLP variants with seeds 17, 42 and 73. The ablation removes the five past time offsets while keeping the architecture, training protocol and present features the same. It tests the block of history features together, not the importance of each individual reading.”

## 6. Overall results (5:00–6:10) — Aya
“On this table, lower is better. Persistence scores 192, 331 and 492 metres in overall MAE at the three horizons. At six hours the history MLP scores 522 metres, while boosted trees score 510. Boosted trees lead on RMSE across the horizons. RMSE gives larger errors more weight, so the ranking depends on which type of error we prioritize. The plus-or-minus for MLPs is the variability across training seeds, not a confidence interval for future weather.”

## 7. Lower visibility (6:10–7:20) — Aya
“The right panel conditions on the target actually being below five kilometres. At six hours, the current-only MLP averages about 6.30 km of absolute error and the history model about 5.61 km. Boosted trees are still slightly lower at 5.57 km. There were only 126 eligible below-five-kilometre cases and just 15 below one kilometre at that horizon. This is a diagnostic of a difficult subset, not a claim that we can detect fog.”

## 8. Engineering scope (7:20–8:20) — Mariam
“Visibility is one input to the wider technical project, alongside separate vessel-dynamics and grounding-risk components. Our reported experiment never takes a vessel action from a forecast. At sea, maneuverability depends on its own validated inputs and operating conditions. So we can report the prediction errors here, but we cannot infer a navigation safety improvement from them.”

## 9. Decision-system follow-on (8:20–9:25) — Wessam
“To evaluate a route-planning use case, we would first define the action and what happens when the forecast is wrong, especially when error costs are asymmetric. Then we would compare a fixed planner with and without a validated forecast under the same simulation scenarios. Calibrated uncertainty and prospective data would be prerequisites. That is a proposed follow-on, not an experiment reported today.”

## 10. Reproducibility (9:25–10:35) — Soha
“The code package has the data-download script, source checksums, split dates and fixed seeds. One command runs the benchmark, another builds the figure, and a third updates the LaTeX results. The test suite checks timestamp alignment and the split boundary. We reran from a fresh NOAA download and matched the metrics. The course upload should point to the exact tagged commit that contains the new work.”

## 11. Conclusion (10:35–11:45) — Soha
“We learned that adding history can help the deep model on the lower-visibility subset without making it the best overall forecaster. Persistence is the MAE benchmark to retain and boosted trees are the RMSE benchmark. The main threats to extending the result are one station, sparse low-visibility cases and irregular availability. A second coastal station and predictors available when a real forecast is issued would tell us much more than adding depth by itself.”

## 12. Questions (11:45–12:00) — Soha, then all
“Thank you. We can take questions about the data, model comparison, maritime scope or how to reproduce the experiment.”

### Q&A prep (5 min)
- **Why persistence?** It is a no-training baseline for a temporally correlated observation and beat all of our models on overall MAE.
- **Why does the ranking change with RMSE?** Squared errors put more weight on large misses; it measures a different cost.
- **Why no fog classifier?** Below 1 km is a distance threshold, not a verified meteorological event label. Counts were small, so the study uses regression and a below-5-km diagnostic.
- **Why no ERA5 or full digital twin result?** The checked experiment isolates the station-only module. ERA5 timing and a validated coupled evaluation would need separate protocols.
- **Did history improve the network?** It lowered subset MAE at all three horizons, worsened aggregate MAE at one hour, and did not win aggregate MAE.
- **Does lower test error make navigation safe?** No. That would need independent operational or simulator validation with explicit decision costs.
- **Why only stochastic methods have seed bars?** The MLP varies with initialization and training, while the configured baseline procedures are deterministic; seed spread is not a confidence interval.
