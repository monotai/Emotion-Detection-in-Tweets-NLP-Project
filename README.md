# Emotion Detection in Tweets — Modular NLP Project

**Task:** Multiclass text classification — predicting the emotion expressed in a tweet (`anger`, `joy`, `optimism`, `sadness`).  
**Dataset:** [TweetEval — emotion subset](https://huggingface.co/datasets/cardiffnlp/tweet_eval) (5,052 tweets: 3,257 train / 374 validation / 1,421 test).

---

## Project Architecture & Design Decisions

This repository refactors a monolithic 80-cell exploratory notebook into a reproducible, modular pipeline aligned with strict train/validation/test isolation:

1. **Preprocessing vs. Fitting Rule:**
   - **Fit-free / dataset-level (`data/processed/`):** `clean_tweet` across all four preprocessing variants, surface token lists, and A1 hand-crafted features have no dataset-fitted parameters. They are computed once in `01_data_eda_preprocessing.ipynb` and stored in `data/processed/{train,val,test}.parquet`.
   - **Fitted on train only (`models/A*/`):** Vectorizers, IDF weights, `StandardScaler` instances, and custom `Word2Vec` models depend on training data statistics and are saved inside each approach's model directory—never in `data/processed/`.
2. **Explicit Model Selection (`spec.json`):**
   - Each training notebook (`02` through `05`) tunes hyperparameters strictly on the validation set, logs all validation runs to `val_log.csv`, saves the winning artifact(s), and writes `spec.json`. Downstream steps (such as `05_train_A4_hybrid.ipynb` combining A2 and A3 representations, and `06_evaluation_prediction.ipynb`) read `spec.json` directly without re-running earlier notebooks.
3. **One-Pass Evaluation & Clean Inference (`06_evaluation_prediction.ipynb`):**
   - The test split (`data/processed/test.parquet`) is evaluated **once** in Notebook 06 to generate comparison tables, per-class F1 scores, confusion matrices, and 500-resample bootstrap confidence intervals, followed by an inference demo on unseen tweets.
4. **Centralized Figures (`results/figures/`):**
   - All EDA, validation selection, and test comparison plots are exported to `results/figures/` so the Technical Report can reference a single unified asset directory.

---

## Setup & Execution Order

### 1. Environment Setup
```bash
pip install -r requirements.txt
```

### 2. Place Raw Data
Place the three TweetEval emotion parquet splits (`train-*.parquet`, `validation-*.parquet`, `test-*.parquet`) inside `data/raw/`.

### 3. Run Notebooks Sequentially
Execute the notebooks in numerical order from `notebooks/`:

1. **`01_data_eda_preprocessing.ipynb`** — Audits data quality/leakage, generates EDA plots, applies all 4 preprocessing variants and A1 feature extraction, and saves `data/processed/{train,val,test}.parquet`.
2. **`02_train_A1_handcrafted.ipynb`** — Trains Logistic Regression & Random Forest on 6 vs. 14 hand-crafted features; saves `models/A1/model.joblib` and `spec.json`.
3. **`03_train_A2_bow_tfidf.ipynb`** — Runs 5-stage ablation (7 classifiers, 4 preprocessing variants, 8 BoW/TF-IDF representations, vocabulary pruning, hyperparameter grid); saves `models/A2/model.joblib`, `vectorizer.joblib`, and `spec.json`.
4. **`04_train_A3_embeddings.ipynb`** — Trains custom Skip-gram/CBOW models (`models/A3/word2vec/`), downloads pretrained `glove-twitter-100`, evaluates mean vs. IDF-weighted pooling across dense classifiers, and saves `models/A3/model.joblib` and `spec.json`.
5. **`05_train_A4_hybrid.ipynb`** — Loads `models/A2/spec.json` and `models/A3/spec.json`, tunes scaling weight $\alpha$ and regularization $C$ for concatenated `[TF-IDF/BoW | scaled GloVe]`, and saves `models/A4/model.joblib`, `vectorizer.joblib`, `scaler.joblib`, and `spec.json`.
6. **`06_evaluation_prediction.ipynb`** — Loads all four finalists, performs the **single test-set evaluation pass**, computes 500-iteration bootstrap 95% confidence intervals, exports all tables/figures to `results/`, and runs live inference examples.

---

## Runtime Download Notes

- **Pretrained GloVe-Twitter (`glove-twitter-100`):** To keep the repository lightweight and avoid redistributing a ~390 MB binary archive, `glove-twitter-100` (1,193,514 vocabulary, 100 dimensions) is **not stored in `models/A3/`**. Instead, `gensim.downloader.load("glove-twitter-100")` downloads and caches it automatically at runtime in Notebooks 04, 05, and 06 (first download takes ~60–90 seconds depending on network speed; subsequent runs load from `~/gensim-data/`). If offline, Notebook 04 gracefully falls back to the locally trained `own Word2Vec` KeyedVectors saved in `models/A3/word2vec/`.
- **NLTK Opinion Lexicon:** `src/features.py` downloads `nltk.corpus.opinion_lexicon` quietly at runtime if not cached, with a built-in offline fallback dictionary.
