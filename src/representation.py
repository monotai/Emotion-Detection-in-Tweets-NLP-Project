import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier


def build_vectorizer(kind: str, kwargs: dict):
    return {"tfidf": TfidfVectorizer, "count": CountVectorizer}[kind](**kwargs)


def make_sparse_model(name: str, random_state: int = 42, **kw):
    menu = {
        "Logistic Regression": lambda **k: LogisticRegression(**{"max_iter": 3000, **k}),
        "Naive Bayes": lambda **k: MultinomialNB(**k),
        "Complement NB": lambda **k: ComplementNB(**k),
        "KNN": lambda **k: KNeighborsClassifier(**{"n_neighbors": 15, "metric": "cosine", **k}),
        "Decision Tree": lambda **k: DecisionTreeClassifier(**{"random_state": random_state, **k}),
        "Linear SVM": lambda **k: LinearSVC(**{"max_iter": 10000, **k}),
        "Random Forest": lambda **k: RandomForestClassifier(
            **{"n_estimators": 300, "random_state": random_state, "n_jobs": -1, **k}
        ),
    }
    return menu[name](**kw)


def make_dense_model(name: str, random_state: int = 42):
    menu = {
        "LR C=0.1": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000)),
        "LR C=1": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=3000)),
        "LR C=0.1 balanced": lambda: make_pipeline(
            StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=3000)
        ),
        "Linear SVM C=0.01": lambda: make_pipeline(StandardScaler(), LinearSVC(C=0.01, max_iter=10000)),
        "MLP (128)": lambda: make_pipeline(
            StandardScaler(),
            MLPClassifier(
                hidden_layer_sizes=(128,),
                alpha=1e-2,
                early_stopping=True,
                max_iter=300,
                random_state=random_state,
            ),
        ),
        "Random Forest": lambda: RandomForestClassifier(
            n_estimators=300, random_state=random_state, n_jobs=-1
        ),
    }
    return menu[name]()


def find_word(kv, word: str) -> str | None:
    for cand in (word, word.capitalize(), word.upper()):
        if cand in kv.key_to_index:
            return cand
    return None


def fit_idf_weights(train_tokens: list[list[str]]) -> tuple[dict[str, float], float]:
    vec = TfidfVectorizer(token_pattern=r"\S+").fit([" ".join(t) for t in train_tokens])
    idf_map = dict(zip(vec.get_feature_names_out(), vec.idf_))
    return idf_map, float(max(idf_map.values()))


def sentence_vector(
    tokens: list[str],
    kv,
    use_idf: bool = False,
    idf_map: dict[str, float] | None = None,
    idf_default: float = 1.0,
) -> np.ndarray:
    vecs, weights = [], []
    for tok in tokens:
        key = find_word(kv, tok)
        if key is not None:
            vecs.append(kv[key])
            if use_idf and idf_map is not None:
                weights.append(idf_map.get(tok, idf_default))
            else:
                weights.append(1.0)
    if not vecs:
        return np.zeros(kv.vector_size, dtype=np.float32)
    return np.average(vecs, axis=0, weights=weights)


def embed_texts(
    token_lists: list[list[str]],
    kv,
    use_idf: bool = False,
    idf_map: dict[str, float] | None = None,
    idf_default: float = 1.0,
) -> np.ndarray:
    return np.array(
        [sentence_vector(t, kv, use_idf=use_idf, idf_map=idf_map, idf_default=idf_default) for t in token_lists]
    )


def build_hybrid_matrix(sparse_mat, dense_emb: np.ndarray, scaler: StandardScaler, alpha: float):
    scaled_dense = csr_matrix(scaler.transform(dense_emb) * alpha)
    return hstack([sparse_mat, scaled_dense]).tocsr()
