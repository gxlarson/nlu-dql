import math
import random

import pytest

from nlu_dql import Corpus
from test_paper import FIGURE_5


def test_frequencies():
    c = Corpus(FIGURE_5)
    assert c.slot_frequencies() == {"ACCOUNT": 5, "AMOUNT": 2, "SRC": 2, "DST": 1}
    assert c.intent_frequencies() == {"balance": 5, "transfer": 3, "greeting": 2, "routing": 1}
    assert c.token_frequencies("greeting")["hello"] == 2
    assert c.token_frequencies()["transfer"] == 3
    assert c.slot_value_distribution("account")["savings"] == 2
    assert Corpus(["a b", "c d e f"]).average_length() == 3


def test_ttr_averages_classes_and_counts_multilabel_in_each():
    # x: a b a c -> 3/4; y: a c -> 2/2
    assert Corpus(["a b -> x", "a c -> x, y"]).ttr() == pytest.approx((3 / 4 + 1) / 2)


def test_diversity_by_hand():
    # 1-grams: 1/3 overlap, 2-grams and 3-grams: none
    c = Corpus(["a b", "a c"])
    d = 1 - (1 / 3) / 3
    assert c.diversity(include_self=False) == pytest.approx(d)
    # Self-pairs: two-token samples have no 3-grams, so D(a, a) = 1 - 2/3
    assert c.diversity() == pytest.approx((2 * d + 2 * (1 / 3)) / 4)
    assert c.diversity(n=1) == pytest.approx((2 * (2 / 3)) / 4)


def test_diversity_singletons():
    c = Corpus(["a b c -> x", "a b c -> y", "d e f -> y"])
    assert c.diversity(include_self=False) == 1
    assert c.diversity() == pytest.approx((0 + 0.5) / 2)


def test_coverage_is_directional_and_per_class():
    train = Corpus(["a b c -> x", "d e f -> y", "g -> z"])
    test = Corpus(["a b c -> x", "a b c -> y"])
    assert train.coverage(test) == pytest.approx(0.5)  # x: 1, y: 0, z: not in test
    big, small = Corpus(["a b c", "d e f"]), Corpus(["a b c"])
    assert big.coverage(small) == 1
    assert small.coverage(big) == 0.5


def test_metrics_agree_with_the_printed_formulas():
    rng = random.Random(1)

    def corpus(size):
        return Corpus([" ".join(rng.choices("abcd", k=rng.randint(1, 6))) for _ in range(size)])

    def grams(t, k):
        return {t[i:i + k] for i in range(len(t) - k + 1)}

    def distance(a, b):
        total = 0
        for k in (1, 2, 3):
            union = grams(a, k) | grams(b, k)
            total += len(grams(a, k) & grams(b, k)) / len(union) if union else 0
        return 1 - total / 3

    x, y = corpus(40), corpus(25)
    X, Y = [s.tokens for s in x], [s.tokens for s in y]
    assert x.diversity() == pytest.approx(sum(distance(a, b) for a in X for b in X) / 40 ** 2)
    off = sum(distance(a, b) for i, a in enumerate(X) for j, b in enumerate(X) if i != j)
    assert x.diversity(include_self=False) == pytest.approx(off / (40 * 39))
    assert x.coverage(y) == pytest.approx(
        sum(max(1 - distance(a, b) for a in X) for b in Y) / 25)


def test_tfidf():
    c = Corpus(["forecast forecast now -> Weather", "now play -> music"])
    w = c.tfidf("weather")
    assert w["forecast"] == pytest.approx(2 * math.log(2))
    assert w["now"] == 0
    with pytest.raises(ValueError):
        c.tfidf("nope")


def test_context_paper_example():
    c = Corpus(["book me flights from { ORIGIN Paris } to { TARGET New York } ."])
    assert c.context("TARGET") == {"to": 1}
    assert c.context("ORIGIN", n=2) == {"flights from": 1}
    assert c.context("ORIGIN", side="right") == {"to": 1}
    assert c.context("origin", side="both") == {("from", "to"): 1}
    assert c.context("TARGET", n=2) == {"ORIGIN to": 1}


def test_context_boundaries_and_adjacent_slots():
    c = Corpus(["{ A x } { B y z }"])
    assert c.context("A") == {"_BOS_": 1}
    assert c.context("B") == {"A": 1}
    assert c.context("B", side="right") == {"_EOS_": 1}
    assert c.context("B", n=5) == {"_BOS_ A": 1}


def test_bad_arguments():
    c = Corpus(["a"])
    for call in (lambda: c.diversity(0), lambda: c.coverage(c, 0), lambda: c.context("A", 0),
                 lambda: c.context("A", side="up")):
        with pytest.raises(ValueError):
            call()


def test_empty_corpus():
    c = Corpus([])
    assert (c.ttr(), c.diversity(), c.coverage(c), c.average_length()) == (0, 0, 0, 0)


def test_case():
    assert Corpus(["A a"]).ttr() == 0.5
    assert Corpus(["A a"], case_sensitive=True).ttr() == 1


def test_tools_work_on_query_results():
    c = Corpus(FIGURE_5)
    assert c.query("* -> transfer").slot_value_distribution("SRC") == {"checking": 1, "savings": 1}
    assert c.summary()["intents"] == 4
