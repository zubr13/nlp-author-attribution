"""Every classifier of the experiment, in one registry.

On StyloMetrix features: the Random Forest of ``experiment.py``, and as
baselines ``logreg`` (standardized features, multinomial logistic regression)
and ``hgb`` (histogram gradient boosting). On the chunk text: ``char_svm``
(TF-IDF of character 2-4-grams, case and punctuation kept, sublinear tf,
linear SVM) and ``delta`` (Burrows' Delta on the most frequent words of the
training chunks). On both: ``fusion_mean``, ``fusion_weighted`` and
``fusion_stacking``, the late fusion (:mod:`authorship.fusion`) of the char
SVM (with Platt-scaled probabilities) and the StyloMetrix logistic
regression. The ``hybrid_*`` methods fuse these with a third block, logistic
regression on the neural embeddings (Ukrainian only). The ``readable*``
methods use the same three blocks, but the n-grams and StyloMetrix decide and
the neural block only corrects them, and every decision is a sum over the
features (:mod:`authorship.additive`). ``char_svm_masked`` is the char SVM on texts
without the stems of their content words (:mod:`authorship.preprocessing.masking`,
Ukrainian only). Hyperparameters are fixed, common
defaults; nothing is tuned on test data.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Any, Literal

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from authorship.additive import THRESHOLDS, AdditiveFusion
from authorship.fusion import WEIGHT_STEP, Block, LateFusion
from authorship.preprocessing.masking import mask_topic
from authorship.seed import RANDOM_SEED

log = logging.getLogger(__name__)

DELTA_WORDS = 300
CALIBRATION_FOLDS = 3
# Words with inner apostrophes (Ukrainian п'ять, English don't) stay one token.
WORD_PATTERN = r"(?u)\w+(?:['’ʼ]\w+)*"


class BurrowsDelta(ClassifierMixin, BaseEstimator):
    """Burrows' Delta (2002).

    Relative frequencies of the ``n_words`` most frequent words of the
    training texts are z-scored with the training mean and standard
    deviation; a text is assigned to the author whose mean z-score profile has
    the smallest mean absolute difference from its own.
    """

    def __init__(self, n_words: int = DELTA_WORDS):
        self.n_words = n_words

    def _z(self, texts) -> np.ndarray:
        counts = self.vectorizer_.transform(texts)
        n_tokens = np.asarray(counts.sum(axis=1)).ravel()
        freqs = counts[:, self.words_].toarray() / np.maximum(n_tokens, 1)[:, None]
        return (freqs - self.mean_) / self.std_

    def fit(self, X, y):
        self.vectorizer_ = CountVectorizer(token_pattern=WORD_PATTERN, lowercase=True)
        counts = self.vectorizer_.fit_transform(X)
        totals = np.asarray(counts.sum(axis=0)).ravel()
        self.words_ = np.argsort(-totals, kind="stable")[: self.n_words]
        n_tokens = np.asarray(counts.sum(axis=1)).ravel()
        freqs = counts[:, self.words_].toarray() / np.maximum(n_tokens, 1)[:, None]
        self.mean_ = freqs.mean(axis=0)
        std = freqs.std(axis=0)
        self.std_ = np.where(std > 0, std, 1.0)
        z = (freqs - self.mean_) / self.std_
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        self.centroids_ = np.stack([z[y == c].mean(axis=0) for c in self.classes_])
        return self

    def predict(self, X):
        z = self._z(X)
        delta = np.abs(z[:, None, :] - self.centroids_[None, :, :]).mean(axis=2)
        return self.classes_[delta.argmin(axis=1)]


def random_forest():
    return RandomForestClassifier(n_estimators=300, random_state=RANDOM_SEED, n_jobs=-1)


def _logreg():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))


def _hgb():
    return HistGradientBoostingClassifier(random_state=RANDOM_SEED)


def _char_vectorizer():
    return TfidfVectorizer(analyzer="char", ngram_range=(2, 4), lowercase=False, sublinear_tf=True, min_df=2)


def _svm():
    return LinearSVC(C=1.0, dual="auto", random_state=RANDOM_SEED)


def _char_svm():
    return make_pipeline(_char_vectorizer(), _svm())


def _masked_char_svm():
    return make_pipeline(_char_vectorizer().set_params(preprocessor=mask_topic), _svm())


class PlattSVM(ClassifierMixin, BaseEstimator):
    """``char_svm``'s SVM with Platt-scaled probabilities, for fusion.

    ``CalibratedClassifierCV`` (sigmoid) fits the sigmoid on held-out
    decision values of ``folds`` folds, then the final SVM on all rows. The
    folds shrink to the chunk count of the smallest author; with one chunk
    (possible in fusion's inner folds at long lengths) there is nothing to
    hold out, and the sigmoid is fit on the training rows themselves.
    """

    def __init__(self, folds: int = CALIBRATION_FOLDS):
        self.folds = folds

    def fit(self, X, y):
        k = min(self.folds, int(np.unique(y, return_counts=True)[1].min()))
        if k >= 2:
            self.model_ = CalibratedClassifierCV(_svm(), method="sigmoid", cv=k, ensemble=False).fit(X, y)
        else:
            log.warning("an author has one training chunk: the SVM's sigmoid is fit on the training chunks")
            self.model_ = CalibratedClassifierCV(_svm().fit(X, y), method="sigmoid", cv="prefit").fit(X, y)
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(X)

    def predict(self, X):
        return self.model_.predict(X)


def _char_svm_proba():
    return make_pipeline(_char_vectorizer(), PlattSVM())


# The two blocks of the fusion methods: does StyloMetrix add anything beyond character n-grams?
FUSION_BLOCKS: tuple[Block, ...] = (("char_svm", "text", _char_svm_proba), ("logreg", "features", _logreg))
# The hybrid: what the pretrained encoder adds to them. The input of this block is named after its extractor.
NEURAL_BLOCK: Block = ("neural_logreg", "neural", _logreg)
HYBRID_BLOCKS: tuple[Block, ...] = (*FUSION_BLOCKS, NEURAL_BLOCK)
# What a person can read, for the additive fusion: the same two models, with their scores instead of probabilities.
READABLE_BLOCKS: tuple[Block, ...] = (("char_svm", "text", _char_svm), ("logreg", "features", _logreg))


@dataclass(frozen=True)
class Method:
    make: Callable[[], Any]  # a new, unfitted model
    # cached StyloMetrix features, the chunk text, or both (fusion.Blocks)
    input: Literal["features", "text", "blocks"]
    label: str  # in plots
    # which command runs it: experiment.py, baselines.py by default, or baselines.py when asked for
    group: Literal["main", "baseline", "fusion", "hybrid", "readable", "masked"] = "baseline"
    # extractors it reads besides the one of the run; each is an input of the same name in Blocks
    extractors: tuple[str, ...] = ()
    languages: tuple[str, ...] = ("en", "uk")


def _hybrid(strategy: str, label: str, blocks: tuple[Block, ...] = HYBRID_BLOCKS) -> Method:
    return Method(partial(LateFusion, blocks, strategy), "blocks", label, "hybrid", ("neural",))


def _readable(label: str, gated: bool) -> Method:
    make = partial(AdditiveFusion, READABLE_BLOCKS, NEURAL_BLOCK, gated)
    return Method(make, "blocks", label, "readable", ("neural",))


METHODS: dict[str, Method] = {
    "random_forest": Method(random_forest, "features", "Random Forest (StyloMetrix)", "main"),
    "logreg": Method(_logreg, "features", "Логістична регресія (StyloMetrix)"),
    "hgb": Method(_hgb, "features", "Градієнтний бустинг (StyloMetrix)"),
    "char_svm": Method(_char_svm, "text", "Символьні 2–4-грами + SVM"),
    "delta": Method(BurrowsDelta, "text", "Дельта Берроуза"),
    "fusion_mean": Method(partial(LateFusion, FUSION_BLOCKS, "mean"), "blocks", "Злиття: середнє", "fusion"),
    "fusion_weighted": Method(partial(LateFusion, FUSION_BLOCKS, "weighted"), "blocks", "Злиття: зважене середнє", "fusion"),
    "fusion_stacking": Method(partial(LateFusion, FUSION_BLOCKS, "stacking"), "blocks", "Злиття: стекінг", "fusion"),
    "hybrid_mean": _hybrid("mean", "Гібрид: середнє"),
    "hybrid_weighted": _hybrid("weighted", "Гібрид: зважене середнє"),
    "hybrid_stacking": _hybrid("stacking", "Гібрид: стекінг"),
    # two blocks each: what the third adds to them
    "hybrid_char_neural": _hybrid("weighted", "Гібрид без StyloMetrix", (FUSION_BLOCKS[0], NEURAL_BLOCK)),
    "hybrid_style_neural": _hybrid("weighted", "Гібрид без n-грам", (FUSION_BLOCKS[1], NEURAL_BLOCK)),
    "readable": Method(partial(AdditiveFusion, READABLE_BLOCKS), "blocks", "Пояснювана основа", "readable"),
    # the neural model corrects every decision of the base, or only the unsure ones
    "readable_neural": _readable("Основа + нейронна поправка", gated=False),
    "readable_gated": _readable("Основа + поправка за потреби", gated=True),
    "char_svm_masked": Method(_masked_char_svm, "text", "n-грами без основ слів + SVM", "masked", languages=("uk",)),
}
# Run by baselines.py, next to the Random Forest of experiment.py; the
# other groups only when asked for (--methods, or fusion.yaml, hybrid.yaml, readable.yaml and masked.yaml in configs/baselines/).
BASELINES = tuple(name for name, m in METHODS.items() if m.group == "baseline")
FUSIONS = tuple(name for name, m in METHODS.items() if m.group == "fusion")
HYBRIDS = tuple(name for name, m in METHODS.items() if m.group == "hybrid")
READABLES = tuple(name for name, m in METHODS.items() if m.group == "readable")
MASKED = tuple(name for name, m in METHODS.items() if m.group == "masked")


def reads_features(method: Method) -> bool:
    """Whether the vectors of the run's extractor (``--extractor``) reach the method's model."""
    if method.input == "blocks":
        return any(key == "features" for _, key, _ in method.make().blocks)
    return method.input == "features"


def classifier_settings() -> dict:
    """The Random Forest's class and parameters, for run records."""
    clf = random_forest()
    return {"class": type(clf).__name__} | clf.get_params()


def model_settings(model) -> dict:
    """Class and parameters of every step of ``model`` (of every block for fusion), for run records."""
    if isinstance(model, LateFusion):
        return {
            "class": "LateFusion",
            "strategy": model.strategy,
            "inner_folds": model.inner_folds,
            "weight_step": WEIGHT_STEP,
            "blocks": [{"name": name, "input": key} | model_settings(make()) for name, key, make in model.blocks],
        }
    if isinstance(model, AdditiveFusion):
        return {
            "class": "AdditiveFusion",
            "inner_folds": model.folds,
            "gated": model.gated,
            "thresholds": list(THRESHOLDS),
            "blocks": [
                {"name": name, "input": key, "role": "base" if i < len(model.base) else "correction"}
                | model_settings(make())
                for i, (name, key, make) in enumerate(model.blocks)
            ],
        }
    steps = model.steps if isinstance(model, Pipeline) else [(None, model)]
    return {"steps": [{"class": type(m).__name__} | _params(m) for _, m in steps]}


def _params(model) -> dict:
    params = model.get_params(deep=False)
    if isinstance(model, PlattSVM):
        params |= {"calibration": "sigmoid", "estimator": {"class": "LinearSVC"} | _svm().get_params()}
    return params
