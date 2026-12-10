# Scrapper DPS Predictor

This package is a self-contained offline predictor for Lost Ark Taijutsu Scrapper DPS.

## Run it

Open `dps_predictor.html` directly in any modern browser. No Python, Node.js, npm, backend server, or internet connection is required.

The app has two tabs:

- **Pre-Raid Predictor** uses boss, difficulty, support class, Scrapper CP, and Support CP.
- **Buff-Uptime What-If** adds AP, Brand, Identity, and Hyper uptime sliders so you can test scenarios.

The Boss and Difficulty fields are restricted to combinations observed in the scoped training data. Invalid combinations show a warning instead of producing a prediction.

## Outputs

The displayed DPS is produced by the embedded Ridge linear export. The expected error is the 5-fold cross-validation MAE for the corresponding model. The range below the result is the prediction plus or minus that MAE; it is an error guide, not a guaranteed confidence interval.

All trained values, one-hot category coefficients, standardized numeric coefficients, valid input ranges, and metadata are embedded in the HTML file. The original training CSV is not required to run the predictor.

## Scope

The model export was created from cleared raid rows for the requested Lost Ark bosses and support classes. It is intended for comparison and what-if exploration, not as a gameplay guarantee.
