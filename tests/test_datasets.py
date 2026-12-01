"""Results on public datasets. Run with ``pytest --datasets``.

Tests named ``test_paper_*`` assert numbers printed in the paper. Tests named
``test_pinned_*`` assert what this implementation produces where that differs
from the paper (the published value is noted), and only guard against change.
"""

import pytest

import datasets as d

pytestmark = pytest.mark.datasets

ALL = ("train", "dev", "test")
FROM, TO = "FROMLOC.CITY_NAME", "TOLOC.CITY_NAME"


# ------------------------------------------------------- section 5 queries

@pytest.mark.parametrize("query, count", [
    ("{ FROMLOC.CITY_NAME * } and { TOLOC.CITY_NAME * }", 3621),
    ('"from { FROMLOC.CITY_NAME * } to { TOLOC.CITY_NAME * }"', 2922),
])
def test_paper_atis_queries(query, count):
    assert len(d.atis("train").query(query)) == count


def test_paper_mit_movie_query():
    assert len(d.mit("movie_train").query('"{ GENRE * } movie"')) == 1159


def test_pinned_mit_movie_query():
    assert len(d.mit("movie_train").query('{ GENRE "* movie" }')) == 25  # paper: 22


def test_paper_askubuntu_query():
    assert len(d.askubuntu().query('~"ubuntu { UBUNTUVERSION * }"')) == 20


def test_pinned_askubuntu_query():
    assert len(d.askubuntu().query('{ UBUNTUVERSION ~"ubuntu *" }')) == 3  # paper: 5


# ------------------------------------------------------------- figures 7-9

@pytest.mark.parametrize("slot, bars, other", [
    (FROM, {"from": 3228, "between": 263, "leaving": 116, "leave": 55, "_BOS_": 46, "in": 34,
            "and": 16, "of": 15, "OR": 15, FROM: 14}, 90),
    (TO, {"to": 3328, "and": 273, "in": 174, "for": 29, "into": 23, "downtown": 22, "at": 13,
          TO: 11, "OR": 8, "arriving": 6}, 32),
])
def test_paper_figure_7(slot, bars, other):
    context = d.atis("train").context(slot)
    assert {k: context[k] for k in bars} == bars
    assert sum(context.values()) - sum(bars.values()) == other


FIGURE_8 = {
    "boston": 654, "denver": 438, "pittsburgh": 334, "atlanta": 328, "baltimore": 232,
    "philadelphia": 225, "san francisco": 222, "dallas": 220, "washington": 120, "new york": 74,
    "oakland": 67, "milwaukee": 58, "indianapolis": 54, "chicago": 50, "toronto": 49,
    "newark": 48, "phoenix": 46, "charlotte": 43, "kansas city": 41}


def test_paper_figure_8_bars():
    assert dict(d.atis("train").slot_value_distribution(FROM).most_common(19)) == FIGURE_8


def test_pinned_figure_8_other():
    values = d.atis("train").slot_value_distribution(FROM)
    assert sum(values.values()) - sum(FIGURE_8.values()) == 589  # paper: 335


def test_paper_figure_9():
    weights = d.snips("train", "valid", "test").tfidf("getweather")
    # Compared as a set because "warmer" and "chillier" are tied.
    assert {t for t, _ in weights.most_common(15)} == {
        "forecast", "weather", "colder", "chilly", "tell", "freezing", "chillier", "warmer",
        "wildlife", "temperate", "blizzard", "pm", "hotter", "here", "weeks"}
    assert [t for t, _ in weights.most_common(2)] == ["forecast", "weather"]


def test_paper_forecast_is_exclusive_to_getweather():
    assert len(d.snips("train", "valid", "test").query('"forecast" -> not getweather')) == 0


# ----------------------------------------------------------------- table 2

def clinc_all():
    return d.clinc("train", "val", "test", "oos_train", "oos_val", "oos_test")


def snips_all():
    return d.snips("train", "valid", "test")


CORPORA = {
    "atis": lambda: d.atis(*ALL),
    "movie": lambda: d.mit("movie_train", "movie_test"),
    "restaurant": lambda: d.mit("restaurant_train", "restaurant_test"),
    "snips": snips_all,
    "clinc": clinc_all,
}


@pytest.mark.parametrize("name, samples, slots, vocab, ttr", [
    ("atis", 5871, 83, 950, 0.297),
    ("movie", 12218, 12, 7481, 0.060),
    ("restaurant", 9181, 8, 4166, 0.049),
    ("clinc", 23700, 0, 8376, 0.149),
])
def test_paper_table_2_counts(name, samples, slots, vocab, ttr):
    c = CORPORA[name]()
    assert (len(c), len(c.slot_frequencies()), len(c.token_frequencies())) == (
        samples, slots, vocab)
    assert round(c.ttr(), 3) == ttr


def test_paper_table_2_snips_counts():
    c = snips_all()
    assert (len(c), len(c.intent_frequencies()), len(c.slot_frequencies())) == (14484, 7, 39)


def test_paper_table_2_atis_intents():
    assert len(d.atis(*ALL).intent_frequencies()) == 18


def test_pinned_clinc_intents():
    assert len(clinc_all().intent_frequencies()) == 151  # paper: 150, not counting oos


def test_pinned_snips_vocab_and_ttr():
    c = snips_all()
    assert len(c.token_frequencies()) == 12134  # paper: 12027
    assert round(c.ttr(), 3) == 0.142  # paper: 0.136


@pytest.mark.parametrize("train, test, expected", [
    (lambda: d.mit("movie_train"), lambda: d.mit("movie_test"), 0.325),
    (lambda: d.mit("restaurant_train"), lambda: d.mit("restaurant_test"), 0.350),
    (lambda: d.clinc("train", "oos_train"), lambda: d.clinc("test", "oos_test"), 0.361),
    # Reproduced only with labels like flight#airfare as classes of their own.
    (lambda: d.atis("train", "dev", split_intents=False),
     lambda: d.atis("test", split_intents=False), 0.276),
], ids=["movie", "restaurant", "clinc", "atis-unsplit"])
def test_paper_table_2_coverage(train, test, expected):
    assert round(train().coverage(test()), 3) == expected


@pytest.mark.parametrize("train, test, expected", [
    (lambda: d.atis("train", "dev"), lambda: d.atis("test"), 0.282),  # paper: 0.276
    (lambda: d.snips("train"), lambda: d.snips("test"), 0.372),  # paper: 0.373
], ids=["atis-split", "snips"])
def test_pinned_coverage(train, test, expected):
    assert round(train().coverage(test()), 3) == expected


def test_paper_table_2_diversity_restaurant():
    assert round(CORPORA["restaurant"]().diversity(), 3) == 0.979


@pytest.mark.parametrize("name, formula, without_self", [
    ("atis", 0.797, 0.889),   # paper: 0.880
    ("clinc", 0.907, 0.913),  # paper: 0.914
    ("snips", 0.947, 0.948),  # paper: 0.939
    ("movie", 0.979, 0.979),  # paper: 0.976
])
def test_pinned_diversity(name, formula, without_self):
    c = CORPORA[name]()
    assert round(c.diversity(), 3) == formula
    assert round(c.diversity(include_self=False), 3) == without_self
