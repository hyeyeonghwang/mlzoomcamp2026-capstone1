# Diabetes Risk Prediction

Capstone 1 project for [ML Zoomcamp 2026](https://datatalks.club/courses/ml-zoomcamp/2026/).

## Problem

Diabetes is common and it often goes undiagnosed for years. A blood test (HbA1c or fasting glucose) can confirm it,
but first someone has to decide that the person should be tested.

This project trains a model that estimates the probability that a person has **diabetes or prediabetes** from
**21 answers to a standard health survey**: blood pressure, cholesterol, BMI, smoking, physical activity,
general health, age, income and so on. The model needs no lab values, so it can work as a cheap **screening
tool**. For example, a clinic intake form or a health app can send the answers to the API. If the
person is flagged as high risk, the app can recommend a blood test.

- **Type:** binary classification (`Diabetes_binary`: 0 = no diabetes, 1 = prediabetes or diabetes)
- **Main metric:** ROC-AUC. The classes are imbalanced, so PR-AUC and F1 are reported too.
- **Output:** probability plus a `high_risk` flag. The flag uses the threshold that maximises F1 on the validation set.

## Data

[CDC Diabetes Health Indicators](https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators)
(UCI ML Repository, id 891). It comes from the CDC's Behavioral Risk Factor Surveillance System (BRFSS) 2015
survey. It has about 253k respondents and 21 features, and no missing values.

| Group | Features |
|---|---|
| Binary (0/1) | HighBP, HighChol, CholCheck, Smoker, Stroke, HeartDiseaseorAttack, PhysActivity, Fruits, Veggies, HvyAlcoholConsump, AnyHealthcare, NoDocbcCost, DiffWalk, Sex |
| Ordinal | GenHlth (1–5), Age (1–13 categories), Education (1–6), Income (1–8) |
| Numeric | BMI, MentHlth (0–30 days), PhysHlth (0–30 days) |

Download the data (it is saved to `data/diabetes.csv`):

```bash
uv run python download_data.py
```

## Approach

`notebook.ipynb` contains:
1. **Data preparation:** checks for missing values and removes duplicate rows.
2. **EDA:** value ranges, distributions by class, target imbalance, diabetes rate per feature value,
   mutual information and correlation with the target.
3. **Models**, each tuned on a stratified 60/20/20 train/validation/test split:
   - Logistic Regression: `C`
   - Random Forest: `max_depth`, `min_samples_leaf`, `n_estimators`
   - XGBoost: `eta`, `max_depth`, `min_child_weight`, number of rounds (early stopping)
4. **Model selection:** compares validation ROC-AUC and PR-AUC, picks the decision threshold, and evaluates the final model on the test set.

| Model | Val ROC-AUC | Val PR-AUC |
|---|---|---|
| Logistic Regression | 0.808763 | 0.411160 |
| Random Forest | 0.813694 | 0.436693 |
| **XGBoost (final)** | 0.817507 | 0.444984 |

## Project structure

```
├── README.md
├── notebook.ipynb      # EDA, model training and tuning
├── download_data.py    # downloads the dataset from UCI
├── train.py            # trains the final model and saves model.bin
├── predict.py          # FastAPI web service
├── test_predict.py     # sends a sample request to the service
├── model.bin           # trained model (DictVectorizer + XGBoost + threshold)
├── pyproject.toml / uv.lock / .python-version   # dependencies (uv)
├── Dockerfile
└── render.yaml         # cloud deployment config (Render)
```

## How to run

### 1. Set up the environment

The project uses [uv](https://docs.astral.sh/uv/) to manage the virtual environment and dependencies.

```bash
pip install uv            # or: curl -LsSf https://astral.sh/uv/install.sh | sh
uv sync                   # creates .venv and installs all dependencies (including dev)
source .venv/bin/activate # Windows: .venv\Scripts\activate
```

### 2. Get the data and train

```bash
python download_data.py
python train.py           # prints test metrics and writes model.bin
```

To repeat the analysis, run `jupyter notebook notebook.ipynb`.

### 3. Run the web service locally

```bash
python predict.py         # http://localhost:9696, interactive docs at /docs
python test_predict.py    # sends a sample request
```

Example response:

```json
{"diabetes_probability": 0.71, "high_risk": true, "threshold": 0.3}
```

### 4. Run with Docker

```bash
docker build -t diabetes-risk .
docker run -it --rm -p 9696:9696 diabetes-risk
python test_predict.py    # in another terminal
```

## Cloud deployment (Render)

The service runs on [Render](https://render.com) on the free plan, built from the `Dockerfile`.
The `render.yaml` file in this repository holds the deployment settings.

1. Push this repository to GitHub, with `model.bin` committed.
2. Sign in at render.com with GitHub, then choose **New → Blueprint** and select this repository.
   Render reads `render.yaml` and builds the Docker image.
3. When the deploy finishes, test the service:

```bash
python test_predict.py https://diabetes-risk-api-jbiy.onrender.com/
```

Live URL: `https://<your-service>.onrender.com/docs`

Screenshot of testing the deployed service:

![Cloud deployment test](images/cloud_test.png)

> Note: on the free plan, an instance goes to sleep when it is idle. The first request after that can take about a minute.
