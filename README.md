# Emotion Detection in Tweets — Modular NLP Project

**Task:** Multiclass text classification — predicting the emotion expressed in a tweet (`anger`, `joy`, `optimism`, `sadness`).  
**Dataset:** [TweetEval — emotion subset](https://huggingface.co/datasets/cardiffnlp/tweet_eval/viewer/emotion) (5,052 tweets: 3,257 train / 374 validation / 1,421 test).

---

## Project Architecture & Design Decisions

This repository organizes the project as a reproducible, modular pipeline. It separates exploratory analysis, preprocessing, feature construction, model training, final evaluation, and error analysis into notebooks and shared Python modules.

1. **Preprocessing vs. Fitting Rule:**
   - **Fit-free processing (`data/processed/`):** `clean_tweet` is applied using all four preprocessing variants. Surface token lists and A1 hand-crafted features are also created. These operations do not estimate parameters from the dataset, so they are computed in `01_data_eda_preprocessing.ipynb` and saved in `data/processed/{train,val,test}.parquet`.
   - The four preprocessing variants (`config.yaml` → `preprocessing.variants`) are `full preprocessing` (stop-word removal + Porter stemming), `no stemming`, `no stop-word removal` (stemming only), and `only cleaning`. Cleaning handles HTML entities, URLs, `@user` mentions, camel-case hashtag splitting, contractions, and elongated letters. The stop-word list keeps negation words (`not`, `no`, `never`, and similar).
   - **Components fitted on training data (`models/A*/`):** Vectorizers, IDF values, `StandardScaler` instances, and custom `Word2Vec` models depend on training data statistics. They are fitted on the training split and saved with the relevant approach. They are not fitted using validation or test data.

2. **Explicit Model Selection (`spec.json`):**
   - Each training notebook (`02` through `05`) selects settings using validation macro-F1, logs validation runs to `val_log.csv`, saves the selected model artifacts, and writes a `spec.json` file describing the selected configuration.
   - Later notebooks load the saved specifications and artifacts rather than repeating the earlier model searches. In particular, notebook 05 reads `models/A2/spec.json` and `models/A3/spec.json` and reuses the selected A2 vectorizer settings and A3 embedding source for the hybrid experiment.

3. **One-Pass Evaluation (`06_evaluation_prediction.ipynb`):**
   - The test split (`data/processed/test.parquet`) is reserved for the final evaluation in notebook 06. This notebook generates comparison tables, per-class F1 scores, confusion matrices, and 500-resample bootstrap confidence intervals. It also runs a small inference demo on new tweets.
   - Test results are not used to tune hyperparameters.

4. **Post-hoc Error Analysis (`07_error_analysis.ipynb`):**
   - Notebook 07 reads the saved `results/test_predictions.csv` and inspects confusion counts, optimism errors, A2/A4 disagreements, and tweets that all four models miss. It is descriptive only: it does not retrain or re-select any model.

5. **Centralized Results (`results/`):**
   - EDA, validation, and test comparison figures are exported to `results/figures/`.
   - Tables and test predictions are stored in `results/tables/` and `results/test_predictions.csv`.

---

## Project Structure

```text
Tweet-Emotion-Detection/
├── README.md                  # how to run, notebook order, GloVe download note
├── config.yaml                # settings: grids, seeds, paths, labels, colors
├── requirements.txt
│
├── data/
│   ├── raw/                   # original parquet: train / validation / test
│   └── processed/             # train.parquet, val.parquet, test.parquet
│                              # columns include text, label, clean versions,
│                              # tokens, and A1 features
│
├── notebooks/
│   ├── 01_data_eda_preprocessing.ipynb
│   ├── 02_train_A1_handcrafted.ipynb
│   ├── 03_train_A2_bow_tfidf.ipynb
│   ├── 04_train_A3_embeddings.ipynb
│   ├── 05_train_A4_hybrid.ipynb
│   ├── 06_evaluation_prediction.ipynb
│   └── 07_error_analysis.ipynb
│
├── src/
│   ├── config.py              # load_config, resolve_path
│   ├── preprocessing.py       # clean_tweet, contractions, hashtag splitting
│   ├── features.py            # A1 extract_features and lexicons
│   ├── representation.py      # vectorizers, embeddings, pooling, hybrid matrix
│   └── evaluation.py          # scores, fit/evaluation, bootstrap
│
├── models/
│   ├── A1/                    # model.joblib, spec.json, val_log.csv
│   ├── A2/                    # model.joblib, vectorizer.joblib,
│   │                          # spec.json, val_log.csv
│   ├── A3/                    # model.joblib, spec.json, val_log.csv,
│   │                          # word2vec/ (custom Word2Vec files)
│   └── A4/                    # model.joblib, vectorizer.joblib,
│                              # scaler.joblib, spec.json, val_log.csv
│
└── results/
    ├── test_predictions.csv   # written by notebook 06, read by notebook 07
    ├── tables/                # model_comparison.csv, bootstrap_ci.csv,
    │                          # per_class_f1.csv (06);
    │                          # error_optimism_missed.csv,
    │                          # error_all_models_wrong.csv (07)
    └── figures/               # eda_*, a1_coefficients, compare_confusion_matrices
```

---

## Setup & Execution Order

### 1. Environment Setup

```bash
pip install -r requirements.txt
```

Python 3.10 or newer is required (the `src/` modules use `str | None` type-hint syntax). The experiments were run with Python 3.10 in a conda environment. `requirements.txt` does not include Jupyter, so install it separately (for example `pip install jupyter`) to run the notebooks.

### 2. Place Raw Data

Place the three TweetEval emotion parquet splits (`train-*.parquet`, `validation-*.parquet`, `test-*.parquet`) inside `data/raw/`.

Dataset page: [TweetEval emotion subset](https://huggingface.co/datasets/cardiffnlp/tweet_eval/viewer/emotion).

### 3. Run Notebooks Sequentially

Execute the notebooks in numerical order from `notebooks/`:

1. **`01_data_eda_preprocessing.ipynb`** — Loads the data, checks data quality (missing/empty/duplicate text) and split leakage, generates EDA plots, applies the four preprocessing variants and A1 feature extraction, and saves `data/processed/{train,val,test}.parquet`.
2. **`02_train_A1_handcrafted.ipynb`** — Trains Logistic Regression and Random Forest using six and 14 hand-crafted features (with and without balanced class weights), plots the logistic-regression coefficients, and saves the selected model and specification.
3. **`03_train_A2_bow_tfidf.ipynb`** — Runs a five-stage validation ablation (classifier menu, preprocessing variant, representation type, vocabulary settings, hyperparameter grid) and saves the selected classifier, vectorizer, and specification.
4. **`04_train_A3_embeddings.ipynb`** — Trains custom Skip-gram/CBOW Word2Vec models on the training tokens, loads pretrained `glove-twitter-100`, compares mean and IDF-weighted pooling across six dense classifiers, and saves the selected model and specification.
5. **`05_train_A4_hybrid.ipynb`** — Loads the selected A2 and A3 configurations, tunes the embedding scaling weight `alpha` and Logistic Regression regularization `C` on the concatenation `[A2 sparse | alpha × scaled A3 embeddings]`, and saves the selected hybrid artifacts.
6. **`06_evaluation_prediction.ipynb`** — Loads all four selected approaches, performs the final test evaluation, computes 500-resample bootstrap 95% confidence intervals (including a paired A4 − A2 difference), exports tables and figures to `results/`, and runs inference examples.
7. **`07_error_analysis.ipynb`** — Requires `results/test_predictions.csv` from notebook 06. Examines confusion counts, optimism misses and false positives, A2 vs. A4 disagreements, and tweets that all four models misclassify, and exports two error tables to `results/tables/`.

---

## Selected Configurations

Each approach's final configuration was chosen on the validation split (374 tweets) by macro-F1.

| Approach | Selected configuration | Validation macro-F1 |
| --- | --- | ---: |
| A1 Hand-crafted | All 14 features + Logistic Regression (`class_weight="balanced"`) | 0.5083 |
| A2 Binary BoW | Binary bag-of-words (`max_features=3000`, `min_df=1`) on stemmed text with stop words kept (`clean_no_stop`) + Complement Naive Bayes (`alpha=1.0`) | 0.6344 |
| A3 Word embeddings | Pretrained `glove-twitter-100`, mean pooling + Logistic Regression (`C=0.1`) | 0.5836 |
| A4 Hybrid | A2 binary BoW + scaled GloVe mean embeddings (`alpha=0.2`) + Logistic Regression (`C=1`) | 0.6198 |

Two points about these selections:

- The A2 classifier is Complement Naive Bayes, while the A4 hybrid uses Logistic Regression on the combined features. The hybrid therefore differs from A2 in both features and classifier.
- The A3 search also included four custom Word2Vec models trained on the training tweets (three Skip-gram window sizes and one CBOW). The best of them (Skip-gram, window 5) reached 0.5084 validation macro-F1 with a quick Logistic Regression check, so pretrained GloVe-Twitter was clearly stronger.
- On validation, A2 scored higher than A4 (0.6344 vs. 0.6198). The order reversed on the test split, which is consistent with the two models being close and with the validation set being small. The best A4 setting (`alpha=0.2`) is also the largest value in the searched grid, so a larger `alpha` was not explored.

---

## Results

The final models were evaluated once on the held-out test split (1,421 tweets). Macro-F1 is the main comparison metric because the four emotion classes are imbalanced (in the training split: anger 43.0%, sadness 26.3%, joy 21.7%, optimism 9.0%). The confidence intervals below are 95% bootstrap intervals calculated from 500 resamples of the test tweets (seed 42). The saved models are not retrained, and all four approaches are scored on the same resampled tweets, which is what makes the paired A4 − A2 comparison valid.

### Overall test performance

| Approach | Accuracy | Macro-F1 | Weighted F1 | 95% CI for macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| **A4 Hybrid** | **0.7262** | **0.6731** | **0.7227** | 0.644–0.703 |
| A2 Binary BoW | 0.7220 | 0.6665 | 0.7200 | 0.638–0.694 |
| A3 Word embeddings | 0.6854 | 0.6335 | 0.6801 | 0.604–0.661 |
| A1 Hand-crafted | 0.6045 | 0.5607 | 0.6211 | 0.535–0.584 |
| Majority baseline | 0.3927 | 0.1410 | 0.2214 | — |

A4 achieved the highest test macro-F1, but its score was only 0.0066 higher than A2. A paired bootstrap of the difference (A4 − A2) gives a 95% interval of −0.021 to 0.031, which includes zero, so the data do not show a clear difference between the two. A2 is a simpler alternative with a very similar result.

### Per-class test F1

| Emotion | A1 | A2 | A3 | A4 |
| --- | ---: | ---: | ---: | ---: |
| anger | 0.673 | 0.793 | 0.755 | 0.793 |
| joy | 0.704 | 0.705 | 0.693 | 0.724 |
| optimism | 0.293 | 0.456 | 0.455 | 0.478 |
| sadness | 0.573 | 0.712 | 0.631 | 0.697 |

Optimism is the most difficult class for all four approaches. A4 has the best optimism F1 (0.478), but it remains well below the scores for anger and joy.

### Error analysis (A4 on the test split)

These observations come from `07_error_analysis.ipynb`.

- **Optimism:** A4 misses 69 of the 123 optimism tweets (recall ≈ 0.44). The misses are predicted as anger (34), joy (18), and sadness (17). A4 also wrongly predicts optimism for 49 tweets whose true label is anger (20), sadness (19), or joy (10). So the main optimism confusion is with anger and sadness rather than only with joy. This fits the EDA, where frequent optimism words in the training data include "fear" and "worry".
- **A2 vs. A4:** The two models disagree on 289 tweets. A4 is right and A2 wrong on 118 of them; A2 is right and A4 wrong on 112. This near-even split matches the small, statistically unclear difference in macro-F1.
- **Shared failures:** All four models are wrong on 143 of 1,421 tweets (about 10%). A sample of these includes tweets with mixed or sarcastic emotional cues (for example, "love" together with "angry") and tweets whose label is arguably ambiguous.
- A small sample of missed optimism tweets includes quotations, religious messages, and hopeful statements without strongly positive keywords. This is a qualitative impression from a sample of 12 tweets, not a measured result.

### Data notes

- No validation or test tweet appears in the training split.
- The training split contains 25 duplicate tweets; none have conflicting labels. They were kept.
- The validation split is small (374 tweets, 28 of them optimism), so validation scores are noisy and differences of about 0.01–0.02 macro-F1 should not be over-interpreted.

### Figures

The following figures are generated by the notebooks and stored in `results/figures/`. They are embedded here using relative paths, so they will display when the README is viewed from the project root and the image files are included in the repository.

#### Exploratory data analysis

**Class distribution**

![Emotion class distribution across dataset splits](results/figures/eda_class_distribution.png)

**Tweet length by emotion**

![Tweet length distribution by emotion](results/figures/eda_length.png)

**Writing style signals**

![Tweet style signals by emotion](results/figures/eda_style_signals.png)

**Most frequent words**

![Most frequent words for each emotion](results/figures/eda_top_words.png)

#### Model analysis

**A1 feature coefficients**

![A1 hand-crafted feature coefficients](results/figures/a1_coefficients.png)

**Normalized confusion matrices**

![Normalized confusion matrices for A1, A2, A3, and A4](results/figures/compare_confusion_matrices.png)

The confusion matrices provide a class-by-class view of correct and incorrect predictions for the four approaches. The per-class F1 results above show that optimism has the weakest performance across all models.

---

## Runtime Download Notes

- **Pretrained GloVe-Twitter (`glove-twitter-100`):** To keep the repository smaller, the pretrained embedding archive is not included in the project. `gensim.downloader.load("glove-twitter-100")` downloads and caches it when required by notebooks 04, 05, and 06. The first download needs an internet connection; later runs can use the local Gensim cache. The selected A3 and A4 models both use these pretrained vectors, so notebooks 05 and 06 need them (or must be pointed at the locally trained Word2Vec vectors saved in `models/A3/word2vec/own_best.kv`, which would change the results).
- **NLTK Opinion Lexicon:** `src/features.py` uses the NLTK opinion lexicon. If it is not already cached, the required NLTK resource may be downloaded at runtime. A built-in fallback dictionary is available in the implementation, but it is far smaller than the NLTK lexicon, so running with the fallback changes the A1 sentiment-count features and can change A1 results.

---

## Reproducibility Notes

- The original train, validation, and test splits are kept separate.
- Dataset-fitted components are trained using the training split only.
- Model selection is based on validation macro-F1.
- The test split is reserved for the final evaluation in notebook 06; notebook 07 only analyzes the resulting predictions.
- The experiments described in the report use random seed `42`.
- The saved specifications and validation logs document the selected settings and the experiment runs.

## Submission Checklist

The submitted project should include:

- [ ] This `README.md`, `requirements.txt`, and `config.yaml`.
- [ ] All seven Jupyter Notebooks.
- [ ] The shared Python modules in `src/`.
- [ ] The raw and processed dataset files used in the project.
- [ ] The saved model artifacts needed for final evaluation.
- [ ] The result tables, figures, and test predictions.