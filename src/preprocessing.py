import html
import re
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

stemmer = PorterStemmer()

NEGATIONS = {
    "not", "no", "nor", "never", "cannot",
    "nobody", "nothing", "none", "neither", "without"
}
STOP_WORDS = set(ENGLISH_STOP_WORDS) - NEGATIONS

CONTRACTIONS = [
    (r"\bwon't\b", "will not"),
    (r"\bcan't\b", "can not"),
    (r"\bcannot\b", "can not"),
    (r"n't\b", " not"),
    (r"'re\b", " are"),
    (r"'m\b", " am"),
    (r"'ll\b", " will"),
    (r"'ve\b", " have"),
    (r"'d\b", " would"),
    (r"'s\b", ""),
]

PREP_VERSIONS = {
    "full preprocessing": dict(remove_stopwords=True, stem=True),
    "no stemming": dict(remove_stopwords=True, stem=False),
    "no stop-word removal": dict(remove_stopwords=False, stem=True),
    "only cleaning": dict(remove_stopwords=False, stem=False),
}

PREP_COL_MAP = {
    "full preprocessing": "clean_full",
    "no stemming": "clean_no_stem",
    "no stop-word removal": "clean_no_stop",
    "only cleaning": "clean_only",
}


def split_hashtag(match: re.Match) -> str:
    """Split camel-case hashtags before lowercasing: '#WorstDayEver' -> ' Worst Day Ever '."""
    return " " + re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", match.group(1)) + " "


def clean_tweet(
    text: str,
    remove_stopwords: bool = True,
    stem: bool = True,
    return_tokens: bool = False,
) -> str | list[str]:
    text = html.unescape(text).replace("\u2019", "'").replace("\u2018", "'")
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"#(\w+)", split_hashtag, text)
    text = text.lower()
    for pattern, repl in CONTRACTIONS:
        text = re.sub(pattern, repl, text)
    text = re.sub(r"(.)\1{2,}", r"\1\1", text)
    tokens = re.findall(r"[a-z]+", text)
    tokens = [t for t in tokens if len(t) > 1 or t in {"i", "a"}]
    if remove_stopwords:
        tokens = [t for t in tokens if t not in STOP_WORDS]
    if stem:
        tokens = [stemmer.stem(t) for t in tokens]
    return tokens if return_tokens else " ".join(tokens)


def preprocess_dataframe(df):
    """Add all fit-free cleaned text variants and surface token lists."""
    out = df.copy()
    for label, kw in PREP_VERSIONS.items():
        col = PREP_COL_MAP[label]
        out[col] = out["text"].apply(lambda t: clean_tweet(t, **kw))
    out["tokens"] = out["text"].apply(
        lambda t: clean_tweet(t, remove_stopwords=False, stem=False, return_tokens=True)
    )
    return out
