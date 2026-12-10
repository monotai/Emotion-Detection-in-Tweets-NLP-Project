# Emotion Detection in Tweets — Modular NLP Project

**Task:** Multiclass text classification — predicting the emotion expressed in a tweet (`anger`, `joy`, `optimism`, `sadness`).  
**Dataset:** [TweetEval — emotion subset](https://huggingface.co/datasets/cardiffnlp/tweet_eval/viewer/emotion) (5,052 tweets: 3,257 train / 374 validation / 1,421 test).

---

## Project Architecture & Design Decisions

This repository organizes the project as a reproducible, modular pipeline. It separates exploratory analysis, preprocessing, feature construction, model training, and final evaluation into notebooks and shared Python modules.

1. **Preprocessing vs. Fitting Rule:**
   - **Fit-free processing (`data/processed/`):** `clean_tweet` is applied using all four preprocessing variants. Surface token lists and A1 hand-crafted features are also created. These operations do not estimate parameters from the dataset, so they are computed in `01_data_eda_preprocessing.ipynb` and saved in `data/processed/{train,val,test}.parquet`.
   - **Components fitted on training data (`models/A*/`):** Vectorizers, IDF values, `StandardScaler` instances, and custom `Word2Vec` models depend on training data statistics. They are fitted on the training split and saved with the relevant approach. They are not fitted using validation or test data.

2. **Explicit Model Selection (`spec.json`):**
   - Each training notebook (`02` through `05`) selects settings using validation macro-F1, logs validation runs to `val_log.csv`, saves the selected model artifacts, and writes a `spec.json` file describing the selected configuration.
   - Later notebooks load the saved specifications and artifacts rather than repeating the earlier model searches. In particular, notebook 05 uses the selected A2 and A3 representations for the hybrid experiment.

3. **One-Pass Evaluation (`06_evaluation_prediction.ipynb`):**
   - The test split (`data/processed/test.parquet`) is reserved for the final evaluation in notebook 06. This notebook generates comparison tables, per-class F1 scores, confusion matrices, and 500-resample bootstrap confidence intervals. It also runs a small inference demo on new tweets.
   - Test results are not used to tune hyperparameters.

4. **Centralized Results (`results/`):**
   - EDA, validation, and test comparison figures are exported to `results/figures/`.
   - Tables and test predictions are stored in `results/tables/` and `results/test_predictions.csv`.

---

## Project Structure

```text
Tweet-Emotion-Detection/
├── README.md                  # how to run, notebook order, GloVe download note
├── config.yaml                # settings: grids, seeds, paths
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
│   └── 06_evaluation_prediction.ipynb
│
├── src/
│   ├── preprocessing.py       # clean_tweet, contractions, hashtag splitting
│   ├── features.py            # A1 extract_features and lexicons
│   ├── representation.py      # vectorizers, embeddings, and pooling
│   └── evaluation.py          # scores, fit/evaluation, bootstrap
│
├── models/
│   ├── A1/                    # model.joblib, spec.json, val_log.csv
│   ├── A2/                    # model.joblib, vectorizer.joblib,
│   │                          # spec.json, val_log.csv
│   ├── A3/                    # model.joblib, spec.json, val_log.csv,
│   │                          # word2vec/ (custom Word2Vec files)
│   └── A4/                    # model.joblib, scaler.joblib,
│                              # spec.json, val_log.csv
│
└── results/
    ├── test_predictions.csv   # written by notebook 06
    ├── tables/                # comparison, per-class F1, bootstrap CI
    └── figures/               # eda_*, a1_*, a2_*, ..., compare_*
```

---

## Setup & Execution Order

### 1. Environment Setup

```bash
pip install -r requirements.txt
```

### 2. Place Raw Data

Place the three TweetEval emotion parquet splits (`train-*.parquet`, `validation-*.parquet`, `test-*.parquet`) inside `data/raw/`.

Dataset page: [TweetEval emotion subset](https://huggingface.co/datasets/cardiffnlp/tweet_eval/viewer/emotion).

### 3. Run Notebooks Sequentially

Execute the notebooks in numerical order from `notebooks/`:

1. **`01_data_eda_preprocessing.ipynb`** — Loads the data, checks data quality and possible split leakage, generates EDA plots, applies the four preprocessing variants and A1 feature extraction, and saves `data/processed/{train,val,test}.parquet`.
2. **`02_train_A1_handcrafted.ipynb`** — Trains Logistic Regression and Random Forest using six and 14 hand-crafted features; compares class-weight settings and saves the selected model and specification.
3. **`03_train_A2_bow_tfidf.ipynb`** — Compares classifiers, preprocessing versions, BoW/TF-IDF representations, vocabulary settings, and hyperparameters; saves the selected classifier, vectorizer, and specification.
4. **`04_train_A3_embeddings.ipynb`** — Trains custom Skip-gram/CBOW Word2Vec models, loads pretrained `glove-twitter-100` when available, compares mean and IDF-weighted pooling and classifiers, and saves the selected model and specification.
5. **`05_train_A4_hybrid.ipynb`** — Loads the selected A2 and A3 configurations, tunes the embedding scaling weight `alpha` and Logistic Regression regularization `C` for the combined binary BoW and scaled GloVe representation, and saves the selected hybrid artifacts.
6. **`06_evaluation_prediction.ipynb`** — Loads all four selected approaches, performs the final test evaluation, computes 500-resample bootstrap 95% confidence intervals, exports tables and figures to `results/`, and runs inference examples.

---

## Results

The final models were evaluated once on the held-out test split (1,421 tweets). Macro-F1 is the main comparison metric because the four emotion classes are imbalanced. The confidence intervals below are 95% bootstrap intervals calculated from 500 resamples.

### Overall test performance

| Approach | Accuracy | Macro-F1 | Weighted F1 | 95% CI for macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| **A4 Hybrid** | **0.7262** | **0.6731** | **0.7227** | 0.644–0.703 |
| A2 Binary BoW | 0.7220 | 0.6665 | 0.7200 | 0.638–0.694 |
| A3 Word embeddings | 0.6854 | 0.6335 | 0.6801 | 0.604–0.661 |
| A1 Hand-crafted | 0.6045 | 0.5607 | 0.6211 | 0.535–0.584 |
| Majority baseline | 0.3927 | 0.1410 | 0.2214 | — |

A4 achieved the highest test macro-F1, but its score was only 0.0066 higher than A2. Their bootstrap intervals overlap, so this small difference should not be treated as proof that the hybrid is better. A2 is a simpler alternative with a very similar result.

### Per-class test F1

| Emotion | A1 | A2 | A3 | A4 |
| --- | ---: | ---: | ---: | ---: |
| anger | 0.673 | 0.793 | 0.755 | 0.793 |
| joy | 0.704 | 0.705 | 0.693 | 0.724 |
| optimism | 0.293 | 0.456 | 0.455 | 0.478 |
| sadness | 0.573 | 0.712 | 0.631 | 0.697 |

Optimism is the most difficult class for all four approaches. A4 has the best optimism F1 (0.478), but it remains well below the scores for anger and joy. This may be related to the overlap between positive words used to express joy and optimism.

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

- **Pretrained GloVe-Twitter (`glove-twitter-100`):** To keep the repository smaller, the pretrained embedding archive is not included in the project. `gensim.downloader.load("glove-twitter-100")` downloads and caches it when required by notebooks 04, 05, and 06. The first download needs an internet connection; later runs can use the local Gensim cache. If the pretrained vectors cannot be loaded, notebook 04 can use the locally trained Word2Vec vectors where the notebook's fallback is available.
- **NLTK Opinion Lexicon:** `src/features.py` uses the NLTK opinion lexicon. If it is not already cached, the required NLTK resource may be downloaded at runtime. A built-in fallback dictionary is available in the implementation.

---

## Reproducibility Notes

- The original train, validation, and test splits are kept separate.
- Dataset-fitted components are trained using the training split only.
- Model selection is based on validation macro-F1.
- The test split is reserved for the final evaluation in notebook 06.
- The experiments described in the report use random seed `42`.
- The saved specifications and validation logs document the selected settings and the experiment runs.

## Submission Checklist

The submitted project should include:

- [ ] This `README.md`, `requirements.txt`, and `config.yaml`.
- [ ] All six Jupyter Notebooks.
- [ ] The shared Python modules in `src/`.
- [ ] The raw and processed dataset files used in the project.
- [ ] The saved model artifacts needed for final evaluation.
- [ ] The result tables, figures, and test predictions.
