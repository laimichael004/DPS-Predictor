# Scrapper DPS Predictor

This package is a self-contained offline predictor for Lost Ark Taijutsu Scrapper DPS. The browser app runs from one HTML file and does not need Python, Node.js, npm, a backend server, or an internet connection.

## Run the packaged predictor

Open `dps_predictor.html` directly in a modern browser. It has two tabs:

- **Pre-Raid Predictor** uses boss, difficulty, support class, Scrapper CP, and Support CP.
- **Buff-Uptime What-If** adds AP, Brand, Identity, and Hyper uptime sliders.

Bosses and difficulties are restricted to combinations observed in the scoped training data. An invalid Boss + Difficulty pair shows a warning instead of producing an unreliable estimate.

## Export a CSV manually from the LOA Logs database

The source database is the SQLite file `encounter.db` created by **LOA Logs**. Make a backup copy before exporting. The query below is the project-specific extraction query. It joins the encounter preview, Scrapper entity, and support entity, then uses `enc.misc` JSON `partyInfo` to keep only encounters where the Scrapper and support were actually paired in the same party.

1. Close LOA Logs or make a copy of `encounter.db` so the export is taken from a stable snapshot.
2. Open the database copy in **DB Browser for SQLite**.
3. Open the **Execute SQL** tab, paste the query below, and run it. Change only the encounter ID cutoff, class name,  player names or excluded specializations if your own export needs different values.

```sql
SELECT 
    enc.id AS encounter_id,
    ep.current_boss,
    ep.difficulty,
    ep.duration,
    ep.cleared,
    s.name AS scrapper_name,
    s.dps AS scrapper_dps,
    s.combat_power AS scrapper_cp,
    s.support_ap,
    s.support_brand,
    s.support_identity,
    s.support_hyper,
    sup.class AS support_class,
    sup.name AS support_name,
    sup.combat_power AS support_cp
FROM encounter enc
JOIN encounter_preview ep ON ep.id = enc.id
JOIN entity s ON s.encounter_id = enc.id
JOIN entity sup ON sup.encounter_id = enc.id
WHERE enc.id >= 12768
  AND ep.difficulty NOT IN ('Solo', 'Matching')
  AND ep.cleared = 1
  AND s.class = 'Scrapper'
  AND (s.spec IS NULL OR s.spec != 'Shock Training')
  AND sup.class IN ('Bard', 'Paladin', 'Artist', 'Valkyrie')
  AND (sup.spec IS NULL OR sup.spec NOT IN ('Shining Knight', 'Judgment', 'True Courage', 'Recurrence'))
  AND s.name IN ('Chickomo', 'Chickommo', 'Chickzap', 'Chickbop', 'Chickpop')
  AND EXISTS (
      SELECT 1
      FROM json_each(enc.misc, '$.partyInfo') AS p
      WHERE EXISTS (SELECT 1 FROM json_each(p.value) AS m1 WHERE m1.value = s.name)
        AND EXISTS (SELECT 1 FROM json_each(p.value) AS m2 WHERE m2.value = sup.name)
  );
```

4. In the results pane, verify that the rows are cleared encounters, that the Scrapper and support names are the intended pair, and that the support class is one of the four expected classes.
5. Choose **File → Export → Query Results to CSV**. Keep the first row as column headers, use comma as the delimiter, and save as UTF-8 `scrapper_raid_data.csv`.
6. If SQLite reports that `json_each` is unavailable, use a current DB Browser for SQLite build with the JSON1 extension enabled. The `partyInfo` checks are important because joining all entities by `encounter_id` alone can create Scrapper/support combinations that were not actually in the same party.

The query exports the fields needed by the predictor. It also preserves `encounter_id`, `duration`, and names so that data quality checks can trace a prediction back to a raid. The current query uses `enc.id >= 12768` and the five Scrapper names listed above; these are project-specific filters, not universal LOA Logs requirements.

The exported CSV should contain these fields:

```text
encounter_id,current_boss,difficulty,duration,cleared,
scrapper_name,scrapper_dps,scrapper_cp,
support_class,support_name,support_cp,
support_ap,support_brand,support_identity,support_hyper
```

The four support uptime columns should use one consistent scale. The training pipeline below uses proportions from 0 to 1. If DB Browser exports percentages such as `85`, convert them to `0.85` before training. Keep `scrapper_dps`, `scrapper_cp`, and `support_cp` numeric rather than values containing commas or units.

## Validate the exported CSV before training

Run this small check from the directory containing the CSV:

```python
import pandas as pd

required = {
    "encounter_id", "current_boss", "difficulty", "duration", "cleared",
    "scrapper_name", "scrapper_dps", "scrapper_cp",
    "support_class", "support_name", "support_cp",
    "support_ap", "support_brand", "support_identity", "support_hyper",
}

df = pd.read_csv("scrapper_raid_data.csv")
missing = required - set(df.columns)
if missing:
    raise ValueError(f"Missing columns: {sorted(missing)}")

numeric = [
    "cleared", "scrapper_dps", "scrapper_cp", "support_cp",
    "support_ap", "support_brand", "support_identity", "support_hyper",
]
for column in numeric:
    df[column] = pd.to_numeric(df[column], errors="coerce")

print("rows:", len(df))
print("missing values:\n", df[numeric].isna().sum())
print("cleared values:", sorted(df["cleared"].dropna().unique().tolist()))
print("support classes:", sorted(df["support_class"].dropna().unique().tolist()))
print("bosses:", df["current_boss"].nunique())
```

Before fitting a model, remove or investigate missing target values, duplicate raid records, failed clears, impossible CP values, and obvious logging errors. Do not silently delete unusual but plausible DPS rows. Record every filter so the model can be reproduced.

## Train the regression models

The two predictor modes use the following feature sets:

- **Pre-Raid:** `support_class`, `support_cp`, `scrapper_cp`, `current_boss`, `difficulty`.
- **Buff-Uptime What-If:** the Pre-Raid fields plus `support_ap`, `support_brand`, `support_identity`, and `support_hyper`.

The following example trains Ridge, Random Forest, and Gradient Boosting with one-hot encoding for categorical fields, scaling for the linear model, and 5-fold cross-validation. Save it as `train_models.py` beside the CSV and run it with Python.

```python
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, RandomizedSearchCV, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CSV = Path("scrapper_raid_data.csv")
OUT = Path("trained_models")
OUT.mkdir(exist_ok=True)

bosses = [
    "Abyss Lord Kazeros", "Death Incarnate Kazeros", "Witch of Agony, Serca",
    "Corvus Tul Rak", "Belgardin, Arbiter of Death", "Phaetus An Kragma",
    "Archbishop Arcenos", "Arcenos, Vanguard of Fanaticism",
]

frame = pd.read_csv(CSV)
frame = frame[frame["cleared"].eq(1)].copy()
frame = frame[frame["current_boss"].isin(bosses)].copy()
if "mode" in frame.columns:
    frame = frame[~frame["mode"].isin(["Solo", "Matching"])]

pre = ["support_class", "support_cp", "scrapper_cp", "current_boss", "difficulty"]
buff = pre + ["support_ap", "support_brand", "support_identity", "support_hyper"]
target = "scrapper_dps"

categorical = ["support_class", "current_boss", "difficulty"]
cv = KFold(n_splits=5, shuffle=True, random_state=42)

for mode, features in [("pre", pre), ("buff", buff)]:
    data = frame[features + [target]].dropna().reset_index(drop=True)
    X, y = data[features], data[target]
    numeric = [column for column in features if column not in categorical]
    prep = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
        ("num", StandardScaler(), numeric),
    ])
    searches = {
        "ridge": (Ridge(), {"model__alpha": [0.1, 1, 10, 50, 100]}),
        "random_forest": (RandomForestRegressor(random_state=42, n_jobs=-1), {
            "model__n_estimators": [100, 200], "model__max_depth": [None, 8, 16],
        }),
        "gradient_boosting": (GradientBoostingRegressor(random_state=42), {
            "model__n_estimators": [80, 150], "model__learning_rate": [0.03, 0.07, 0.12],
        }),
    }
    results = []
    for name, (estimator, params) in searches.items():
        pipe = Pipeline([("prep", prep), ("model", estimator)])
        search = RandomizedSearchCV(pipe, params, n_iter=min(5, np.prod([len(v) for v in params.values()])), scoring="neg_mean_absolute_error", cv=cv, random_state=42, n_jobs=-1)
        search.fit(X, y)
        best = search.best_estimator_
        predictions = cross_val_predict(best, X, y, cv=cv, n_jobs=1)
        metrics = {
            "mode": mode,
            "model": name,
            "r2": float(r2_score(y, predictions)),
            "rmse": float(np.sqrt(mean_squared_error(y, predictions))),
            "mae": float(mean_absolute_error(y, predictions)),
            "best_params": {k: (v.item() if hasattr(v, "item") else v) for k, v in search.best_params_.items()},
            "rows": len(data),
        }
        joblib.dump(best, OUT / f"{mode}_{name}.joblib")
        results.append(metrics)
    (OUT / f"{mode}_metrics.json").write_text(json.dumps(results, indent=2))
    print(mode, json.dumps(results, indent=2))
```

Install the dependencies first if needed:

```bash
python -m venv .venv
.venv/bin/pip install pandas numpy scikit-learn joblib
.venv/bin/python train_models.py
```

## Export a model for the offline HTML

The HTML file does not load `.joblib` files. It contains a compact JavaScript object named `MODEL_SPEC`. To update the offline predictor after training:

1. Choose the model you want to deploy based on cross-validation MAE, RMSE, R², and practical behavior on slices such as boss and support class.
2. Fit the chosen Ridge pipeline on the complete filtered dataset after model selection.
3. Export its intercept, one-hot categorical coefficients, numeric means/scales, numeric coefficients, valid category values, CP ranges, model metrics, and valid Boss + Difficulty combinations to JSON.
4. Convert the JSON values to JavaScript-safe JSON and replace the `const MODEL_SPEC = {...};` object in `dps_predictor.html`.
5. Update the HTML dropdown values and `validDifficulties` map if the new training data changes the supported scope.
6. Open the HTML directly and test representative rows against Python predictions before distributing it.

For Ridge, the deployed formula has this shape:

```text
prediction = intercept
           + matching one-hot categorical coefficients
           + sum(coef * (numeric_value - training_mean) / training_scale)
```

Do not copy Random Forest or Gradient Boosting into this linear formula. Tree models need their serialized tree structure or a separate JavaScript inference implementation. The current offline package intentionally uses the compact Ridge export so it stays portable and dependency-free.

## Outputs and interpretation

The displayed DPS is the embedded Ridge prediction. The expected error is the corresponding 5-fold cross-validation MAE. The displayed range is prediction ± MAE; it is an error guide, not a guaranteed confidence interval.

R² measures explained variance, with 1.0 as an ideal reference. RMSE is the square root of average squared error and penalizes large misses more strongly. MAE is the average absolute DPS miss and is usually the easiest error number to explain.

The model export was created from cleared raid rows for the requested Lost Ark bosses and support classes. It is intended for comparison and what-if exploration, not as a gameplay guarantee.
