"""A few explained decisions, written for a reader (``results/explain/examples.md``, in Ukrainian)."""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from authorship.explanation import fold_overlaps, pair_weights, style_evidence

if TYPE_CHECKING:
    from authorship.runs.explain import Round

AUTHORS = {
    "franko": "Іван Франко",
    "kotsyubynsky": "Михайло Коцюбинський",
    "nechui": "Іван Нечуй-Левицький",
    "ukrainka": "Леся Українка",
    "vynnychenko": "Володимир Винниченко",
}
KIND_NAMES = {
    "punctuation": "розділовий знак",
    "across": "на межі слів",
    "name": "власна назва",
    "function": "службове слово або займенник",
    "ending": "закінчення слова",
    "stem": "початок або середина слова",
}
FOR, AGAINST = 6, 3
CONTEXT = 30  # characters on each side of an n-gram in a passage

INTRO = """# Приклади пояснених рішень

Тексти по {length} слів із книжок, яких модель не бачила під час навчання. Для
кожного автора взято перший текст першого раунду, а наприкінці додано тексти,
де нейронна модель змінила відповідь.

Внесок показує, у скільки разів ознака змінює шанси обраного автора проти
другого кандидата: ×1,10 збільшує їх на 10%, ×0,90 зменшує на 10%. Внески
перемножуються і разом із початковою константою дають точно ті шанси, за якими
модель прийняла рішення. n-грами, що накладаються, об'єднано в один рядок.
Частота на 10 000 знаків у відомих текстах обох авторів і приклад стосуються
найсильнішої n-грами рядка. Символ ␣ означає пробіл.

Файл створює `authorship explain run`.
"""


def _times(share: float) -> str:
    return f"×{math.exp(share):.2f}".replace(".", ",")


def _number(value: float) -> str:
    return f"{value:.1f}".replace(".", ",")


def _cell(ngram: str) -> str:
    return "`" + ngram.replace(" ", "␣").replace("|", "¦") + "`"


def _rate(ngram: str, texts: Iterable[str]) -> float:
    texts = list(texts)
    return 10_000 * sum(t.count(ngram) for t in texts) / sum(map(len, texts))


def _passage(ngram: str, texts: Iterable[str]) -> str:
    for text in texts:
        at = text.find(ngram, CONTEXT)
        if at >= 0:
            left, right = text[at - CONTEXT : at], text[at + len(ngram) : at + len(ngram) + CONTEXT]
            left, right = left.partition(" ")[2], right.rpartition(" ")[0]
            core = ngram.strip()
            pad = ngram.partition(core) if core else ("", ngram, "")
            return f"…{left}{pad[0]}**{pad[1]}**{pad[2]}{right}…".replace("|", "¦")
    return ""


def _strongest(table: pd.DataFrame) -> pd.DataFrame:
    return pd.concat([table[table["share"] > 0].head(FOR), table[table["share"] < 0].head(AGAINST)])


def _role_of_neural(r: Round, row: int, share: float) -> str:
    d = r.decisions[row]
    if not d.scales["neural_logreg"]:
        return "не використано, бо основа впевнена"
    percent = f"частка в доказах {100 * share:.0f}%"
    if d.readable != d.first:
        return f"**змінила відповідь** (основа обрала: {AUTHORS[d.readable]}), {percent}"
    return f"використано, відповідь та сама, {percent}"


def example(r: Round, row: int) -> str:
    """One decision: the parts, the strongest n-grams and features, and passages from the author's known texts."""
    d = r.decisions[row]
    first, second = AUTHORS[d.first], AUTHORS[d.second]
    known = [r.train.inputs["text"][r.y_train == a] for a in (d.first, d.second)]
    lines = [
        f"## {AUTHORS[r.y_test[row]]}, «{r.books[row]}»",
        "",
        f"- **Рішення:** {first}, {'правильно' if d.first == r.y_test[row] else '**неправильно**'}. "
        f"Другий кандидат: {second}, шанси {_number(math.exp(d.lead))} : 1.",
        f"- **Нейронна модель:** {_role_of_neural(r, row, d.share('neural_logreg'))}.",
        f"- **Внесок частин:** n-грами {_times(d.parts['char_svm'])}, StyloMetrix {_times(d.parts['logreg'])}, "
        f"нейронна модель {_times(d.parts['neural_logreg'])}.",
        "",
        f"| n-грама | Де стоїть | У тексті | Внесок | {first} | {second} | Приклад з відомих текстів |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    evidence = r.ngrams(row)
    for e in _strongest(fold_overlaps(evidence.by_ngram(), evidence.text)).to_dict("records"):
        source = known[0] if e["share"] > 0 else known[1]
        lines.append(
            f"| {_cell(e['ngram'])} | {KIND_NAMES[e['kind']]} | {e['count']} | {_times(e['share'])} | "
            f"{_number(_rate(e['core'], known[0]))} | {_number(_rate(e['core'], known[1]))} | "
            f"{_passage(e['core'], source)} |"
        )
    lines += ["", "| Ознака StyloMetrix | Відхилення від середнього | Внесок |", "|---|---:|---:|"]
    weights = pair_weights(r.model, r.terms[1], d, "logreg")
    for e in _strongest(style_evidence(r.terms[1].values[row], weights, r.spec.schema)).to_dict("records"):
        lines.append(f"| {e['name']} | {_number(e['z'])} σ | {_times(e['share'])} |")
    return "\n".join(lines) + "\n"


def examples(fitted: list[Round], n_changed: int = 2) -> str:
    """The first held-out text of every author, then texts whose answer the neural model changed."""
    first = fitted[0]
    chosen = [(first, int(np.flatnonzero(first.y_test == a)[0])) for a in np.unique(first.y_test)]
    changed = [(r, i) for r in fitted for i, d in enumerate(r.decisions) if d.first != d.readable]
    parts = [INTRO.format(length=first.length), *(example(r, i) for r, i in chosen)]
    return "\n".join([*parts, *(example(r, i) for r, i in changed[:n_changed] if (r, i) not in chosen)])
