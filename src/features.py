import html
import re
import nltk
import numpy as np
import pandas as pd
from nltk.tokenize import wordpunct_tokenize
from src.preprocessing import NEGATIONS, clean_tweet

LABEL_NAMES = ["anger", "joy", "optimism", "sadness"]

PRONOUNS = {
    "i", "me", "my", "mine", "myself",
    "we", "us", "our", "ours", "ourselves",
    "you", "your", "yours", "yourself", "yourselves",
}

EMOTION_SEEDS = {
    "anger": {
        "angry", "anger", "mad", "furious", "rage", "hate", "hated",
        "annoyed", "annoying", "pissed", "irritated", "outraged", "outrage",
        "terrible", "awful", "worst", "stupid", "idiot", "disgusting", "rude",
        "fuming", "livid", "offended", "insult", "bitter", "unacceptable",
    },
    "joy": {
        "happy", "joy", "joyful", "love", "loved", "laugh", "lol", "haha",
        "fun", "funny", "smile", "delighted", "excited", "yay", "awesome",
        "amazing", "great", "wonderful", "celebrate", "cheerful", "blessed",
        "thrilled", "hilarious", "glad", "enjoy",
    },
    "optimism": {
        "hope", "hopeful", "optimistic", "believe", "positive", "future",
        "better", "bright", "tomorrow", "dream", "inspire", "motivated",
        "faith", "trust", "achieve", "goals", "success", "grateful", "strong",
        "confident", "possible", "progress", "opportunity", "keep",
    },
    "sadness": {
        "sad", "cry", "crying", "tears", "depressed", "depression", "lonely",
        "alone", "miss", "missing", "hurt", "pain", "grief", "heartbroken",
        "sorrow", "unhappy", "down", "hopeless", "lost", "empty", "sorry",
        "tragic", "gloomy", "anxiety", "anxious", "tired",
    },
}

SIX_FEATURES = [
    "x1_pos_words", "x2_neg_words", "x3_negation",
    "x4_pronouns", "x5_exclamation", "x6_log_length",
]
EXTRA_FEATURES = [
    "x7_question", "x8_hashtags", "x9_caps_ratio", "x10_elongated"
] + [f"seed_{e}" for e in LABEL_NAMES]
ALL_FEATURES = SIX_FEATURES + EXTRA_FEATURES


def load_sentiment_lexicons() -> tuple[set[str], set[str]]:
    try:
        nltk.download("opinion_lexicon", quiet=True)
        from nltk.corpus import opinion_lexicon
        return (
            {w.lower() for w in opinion_lexicon.positive()},
            {w.lower() for w in opinion_lexicon.negative()},
        )
    except Exception:
        pos = {
            "good", "great", "love", "happy", "best", "awesome", "amazing",
            "nice", "wonderful", "beautiful", "hope", "win", "fun", "enjoy",
            "glad", "blessed",
        }
        neg = {
            "bad", "hate", "worst", "sad", "angry", "terrible", "awful",
            "ugly", "hurt", "cry", "lonely", "pain", "mad", "annoying",
            "depressed", "fear",
        }
        return pos, neg


POS_WORDS, NEG_WORDS = load_sentiment_lexicons()


def extract_features(text: str) -> list[float]:
    raw = html.unescape(re.sub(r"@\w+|https?://\S+", " ", text))
    punct_tokens = wordpunct_tokenize(raw)
    words = clean_tweet(text, remove_stopwords=False, stem=False, return_tokens=True)
    n_words = max(len(words), 1)
    feats = [
        sum(w in POS_WORDS for w in words),
        sum(w in NEG_WORDS for w in words),
        int(any(w in NEGATIONS for w in words)),
        sum(w in PRONOUNS for w in words),
        int("!" in punct_tokens),
        float(np.log(max(len(punct_tokens), 1))),
        int("?" in punct_tokens),
        len(re.findall(r"#\w+", text)),
        len(re.findall(r"\b[A-Z]{2,}\b", raw)) / n_words,
        len(re.findall(r"\b\w*(\w)\1{2,}\w*\b", raw)),
    ]
    feats += [sum(w in EMOTION_SEEDS[e] for w in words) for e in LABEL_NAMES]
    return feats


def build_feature_frame(texts, index=None) -> pd.DataFrame:
    return pd.DataFrame(
        [extract_features(t) for t in texts], columns=ALL_FEATURES, index=index
    )
