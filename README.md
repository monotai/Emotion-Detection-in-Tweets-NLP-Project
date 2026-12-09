# Emotion Detection in Tweets

In this project I predict the emotion of a tweet (`anger`, `joy`, `optimism` or `sadness`) and compare four ways of turning text into features. Everything is in one notebook, `Tweet-Emotion-Detection.ipynb`, that I run from top to bottom.

## Dataset

I use the **emotion** subset of [TweetEval](https://huggingface.co/datasets/cardiffnlp/tweet_eval): 3,257 training, 374 validation and 1,421 test tweets (5,052 in total). The classes are imbalanced: anger is 43.0 % of train and optimism only 9.0 %. A model that always says "anger" gets 42.8 % accuracy on validation but only 0.15 macro-F1, so **macro-F1 is my main metric**.

## What I compared

| ID | Approach | Idea |
|---|---|---|
| A1 | Hand-crafted features | 14 numbers per tweet (lexicon counts, negation, hashtags, caps, a small seed lexicon per emotion) + Logistic Regression / Random Forest |
| A2 | Bag-of-Words / TF-IDF | Sparse word vectors, 7 classifiers, preprocessing, n-grams, vocabulary size and tuning, all chosen on validation |
| A3 | Word embeddings | Averaged vectors from my own Skip-gram model and from pretrained GloVe-Twitter |
| A4 | Hybrid | A2 and A3 features together in one Logistic Regression |

**Rules I followed:** every choice is made on the validation set only, the test set is used once per finalist, and everything that is learned (vocabulary, IDF, scaler, embeddings) is fit on the training set only.

## Results (test set)

| Approach | Accuracy | Macro-F1 | 95 % CI of macro-F1 |
|---|---|---|---|
| A4 Hybrid TF-IDF + embeddings | 0.726 | 0.673 | 0.644 to 0.703 |
| A2 TF-IDF / Bag-of-Words (Complement NB) | 0.722 | 0.667 | 0.638 to 0.694 |
| A3 Word embeddings (GloVe-Twitter) | 0.685 | 0.634 | 0.604 to 0.661 |
| A1 Hand-crafted features | 0.605 | 0.561 | 0.535 to 0.584 |
| Majority class (reference) | 0.393 | 0.141 | |

## Main findings

- **A4 and A2 are not clearly different.** The paired difference in macro-F1 is +0.006 with a 95 % interval of [−0.021, +0.031], so A2 is the simpler choice with about the same quality.
- **Simple works.** Complement Naive Bayes on binary bag-of-words was the best A2 model. Bigrams did not help (3.3k training tweets is too few for 9k+ features).
- **Stop-word removal hurt.** The scikit-learn list contains emotional words such as *cry*, *alone* and *empty*. The pipeline still protects negations.
- **My own embeddings are too weak** (50,939 training tokens, 55.5 % of word types missing). Pretrained GloVe-Twitter is clearly better.
- **Optimism is the hardest class** (test F1 between 0.29 and 0.48). Most of its errors are predicted as anger.
- **Errors** come from sarcasm, emojis removed by the cleaning, neutral news-style tweets, and political tweets. 143 tweets (10.1 %) are wrong for all four approaches.

## Limitations

Small dataset, only 4 emotions, hand-made seed lexicons, emojis are removed by the cleaning step, and models are selected on a validation set of only 374 tweets (no cross-validation), so differences of about 1 point are noise. Some dataset words (*musically*, *mhchat*) are topic or hashtag artefacts, not emotion.

## How to run

1. Put the three parquet files (`train-*.parquet`, `validation-*.parquet`, `test-*.parquet`) in a folder named `dataset/` (or next to the notebook). The notebook looks in `dataset/` and then in `.`, even though one text cell says `data/`.
2. Install the packages:
   ```
   pip install pandas numpy scikit-learn matplotlib nltk gensim pyarrow joblib
   ```
3. Open the notebook and run all cells. Two downloads happen on the first run: the NLTK `opinion_lexicon` (a small fallback list is used if it fails) and the `glove-twitter-100` vectors through `gensim` (about 75 s in my run; if it fails, the notebook continues with my own embeddings only).
4. Random seed is 42.

## Output files

| Folder | Content |
|---|---|
| `figures/` | all plots saved by the notebook |
| `save/` | `model_comparison.csv`, `per_class_f1.csv`, `validation_experiments.csv`, `test_predictions.csv`, `best_model.joblib` (the best approach, used by the demo at the end) |

## Future work

Emoji-aware tokens, a fine-tuned transformer (BERTweet or RoBERTa-Twitter), data augmentation for optimism, cross-validation, and class re-weighting.
