## ScamShield

A web application to detect and advise users on potential phishing/scam attempts.

CPE 595 Group 13: Kofwana Lawson, Megan Yim, Aditya Pradeep

---

## How it fits together

```
Browser  ->  Express app (Node, port 3000)  ->  Model service (Python FastAPI, port 8000)
              form + result pages                 loads ml/models/baseline_app.joblib
```

The Express app posts the subject and content to the model service's `/predict` endpoint and renders the result.

## Tech Stack

- Web app: Node.js, Express, Handlebars (express-handlebars)
- ML: Python, pandas, scikit-learn, FastAPI

## Project structure

```
app.js, routes/, views/, public/   Express web app
ml/
  data/enron_spam_data_new.csv     Enron spam dataset (33,107 emails)
  data/spam_email_dataset.csv      original synthetic dataset (kept for comparison)
  data/splits.csv                  fixed 70/15/15 train/val/test split (seed 42)
  eda.py                           dataset summary and EDA figures
  train_baseline.py                data loading, splits, logistic regression baseline
  train_models.py                  tunes and compares LR, Naive Bayes, linear SVM; exports the app model
  explain.py                       word-level explanations for the linear models
  serve.py                         FastAPI model service used by the web app
  tests/                           API tests (pytest)
  results/                         metrics, confusion matrices, charts
  models/                          trained models (not committed, rebuild with train_models.py)
```

---

## Setup

### 1. Prereqs

- Node.js v22 or higher
- Python 3.9 or higher

### 2. Clone the repo

```
git clone https://github.com/chadybo/CPE595WS-Project-ScamShield.git
cd CPE595WS-Project-ScamShield
```

### 3. Install dependencies

```
npm install

cd ml
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 4. Create a .env file

Copy `.env.example` to `.env` in the project root:

```env
PORT=3000
ML_URL=http://localhost:8000
```

### 5. Train the models (from ml/)

```
python eda.py                    # optional: dataset summary + figures in results/eda/
python train_baseline.py         # untuned logistic regression baseline
python train_models.py           # tune + compare models, save the app model (about 2 minutes)
python train_models.py --test    # also run the final test set evaluation
python -m pytest tests -q        # check the model service
```

### 6. Start both services (two terminals)

```
# Terminal 1
cd ml
uvicorn serve:app --port 8000

# Terminal 2 (project root)
npm start
```

Visit `http://localhost:3000` in your browser.

---

## Data

- Enron spam dataset: 33,107 emails, about half spam.
- Cleaning: 3,071 exact duplicate emails removed (30,036 left) so the same email can't appear in both train and test.
- Shortcut removal: Enron's normal emails are from 2000-2001 and its spam from 2004-2005, so years and Enron names/terms gave the label away. The text features ignore numbers and a short list of Enron terms (`ENRON_TERMS` in `train_baseline.py`). This cost only about 0.003 F1, so the models are reading the emails, not the dates.
- We first used a synthetic Kaggle dataset, but models scored 100% by keying on obvious words and missed realistic phishing, so we switched to Enron.

## Results

### Validation set (tuned models)

| Feature set | Model | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|---|---|
| text_only | Logistic regression | 0.991 | 0.987 | 0.993 | **0.990** | 0.999 |
| text_only | Naive Bayes | 0.983 | 0.984 | 0.981 | 0.982 | 0.999 |
| text_only | Linear SVM | 0.990 | 0.990 | 0.990 | **0.990** | 0.999 |
| subject_only | Logistic regression | 0.925 | 0.914 | 0.927 | 0.921 | 0.978 |
| subject_only | Naive Bayes | 0.916 | 0.934 | 0.884 | 0.908 | 0.978 |
| subject_only | Linear SVM | 0.927 | 0.916 | 0.930 | 0.923 | 0.977 |
| numeric_only | Logistic regression | 0.737 | 0.775 | 0.623 | 0.691 | 0.803 |
| numeric_only | Naive Bayes | 0.662 | 0.885 | 0.327 | 0.477 | 0.817 |
| numeric_only | Linear SVM | 0.725 | 0.777 | 0.587 | 0.668 | 0.793 |
| combined | Logistic regression | 0.990 | 0.989 | 0.991 | 0.990 | 0.999 |
| combined | Naive Bayes | 0.984 | 0.984 | 0.983 | 0.984 | 0.999 |
| combined | Linear SVM | 0.992 | 0.991 | 0.992 | **0.992** | 0.999 |

### Test set (final, run once)

| Model (text_only) | Accuracy | Precision | Recall | F1 | Missed spam | False alarms |
|---|---|---|---|---|---|---|
| Logistic regression | 0.988 | 0.985 | 0.991 | 0.988 | 20 | 32 |
| Naive Bayes | 0.981 | 0.982 | 0.977 | 0.979 | 49 | 38 |
| Linear SVM | 0.989 | 0.986 | 0.991 | 0.989 | 19 | 29 |

Test scores match validation, so tuning did not overfit the validation set. Full tables: `ml/results/model_comparison.csv` and `ml/results/test_metrics.csv`.

### Takeaways

- Text carries almost all the signal. Linear models on TF-IDF reach about 0.99 F1; the 22 numeric features alone reach only 0.69.
- Tuned logistic regression and linear SVM are essentially tied. Naive Bayes is slightly behind and misses about twice as much spam.
- Success criterion: beat the untuned baseline by at least 10% fewer errors. Tuning logistic regression (C=10) took text_only F1 from 0.985 to 0.990, about 35% fewer errors.
- The web app uses the best text model (tuned logistic regression), since the form only collects subject and body. It catches realistic phishing (a fake PayPal "account suspended" email scores 99%) and keeps a normal meeting email at under 1%.

### Limitations

- Enron is mostly 2000s-era spam, not modern phishing, and its normal emails all come from one energy company, so words like "gas" and "energy" lean toward legit.
- Warning signs combine the model's top words with simple keyword rules; they explain the score but are not a full phishing analysis.

---

## Working on the repo

- Branch off `main` for each task: `feature/<short-name>` (e.g. `feature/naive-bayes`, `feature/results-page`)
- Open a pull request into `main` and have one teammate look it over before merging
- Pull `main` often to avoid big merge conflicts
