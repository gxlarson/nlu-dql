import itertools
import random

import pytest

from nlu_dql import Corpus, DataFormatError, QuerySyntaxError, Sample, parse
from nlu_dql.nodes import And, Not, Or


def ids(query, lines, **kw):
    return Corpus(lines, **kw).query_ids(query)


def test_precedence_and_grouping():
    assert isinstance(parse('"a" or "b" and "c"').filter, Or)
    assert isinstance(parse('"a" and "b" or "c"').filter, Or)
    assert isinstance(parse('("a" or "b") and "c"').filter, And)
    assert isinstance(parse('not "a" and "b"').filter, And)
    assert isinstance(parse('not ("a" and "b")').filter, Not)
    assert isinstance(parse('not "a" = 2').filter, Not)
    assert isinstance(parse('not not "a"').filter.child, Not)


@pytest.mark.parametrize("query", [
    '', '   ', '->', '-> x', '"a', '""', '"a" "b"', '"a" and', 'and "a"', 'not', '("a"', '"a")',
    '()', 'hello', '{ }', '{ A }', '{ A 40 }', '{ A *', '{ A * } >', '{ A * } > x', '* > 1',
    '"*" > 1', '("a" and "b") > 1', '"a" > 1 > 2', "~r'a'", "r'('", "r'a", '"a}"', '"a*"',
    '{ A "{ B * }" }', '* ->', '* -> a b', '* -> a and', '* sortby:x y', '* sortby:',
    '"forecast" -> not getweather"', '{ A "x" > 1 }', '* -> a -> b',
])
def test_syntax_errors(query):
    with pytest.raises(QuerySyntaxError):
        parse(query)


@pytest.mark.parametrize("line", ["{ A x", "x }", "{ A }", "{ }", "{ A { B x } }", "a -> b -> c",
                                  "a ->", "a -> b,"])
def test_format_errors(line):
    with pytest.raises(DataFormatError):
        Sample.from_line(line)


@pytest.mark.parametrize("token", ["{", "}", "->", "\\", "\\->", "a\\", "{x}", "\\{", "a->b"])
def test_escaping_round_trip(token):
    s = Sample((token, "b", token), (), ("i",))
    assert Sample.from_line(s.to_line()) == s


def test_spacing_is_optional():
    assert Sample.from_line("a {B c}-> d") == Sample.from_line("a { B c } -> d")
    assert parse('{A "x"}>1->y') == parse('{ A "x" } > 1 -> y')
    assert parse("*->y") == parse("* -> y")


def test_query_escapes():
    s = [Sample(("{", "*", '"', "\\"))]
    assert ids(r'"\{ \* \" \\"', s) == [0]


def test_case():
    lines = ["go to { City Paris } -> GetWeather"]
    assert ids('{ CITY "paris" } -> getweather', lines) == [0]
    assert ids('{ CITY "paris" }', lines, case_sensitive=True) == []
    assert ids("{ CITY r'paris' }", lines) == [0]
    assert ids("{ CITY r'paris' }", lines, case_sensitive=True) == []


def test_wildcards_stay_inside_slot():
    lines = ["{ A x y } z"]
    assert ids('{ A "x *" }', lines) == [0]
    assert ids('{ A "* z" }', lines) == []
    assert ids('{ A "x * y" }', lines) == []


def test_pattern_slot_must_match_whole_span():
    assert ids('"{ A * } y"', ["{ A x y }"]) == []
    assert ids('"{ A * } { A * }"', ["{ A x } { A y }"]) == [0]


def test_not_inside_slot_differs_from_outside():
    lines = ["{ A x }", "{ A y }", "z"]
    assert ids('{ A not "x" }', lines) == [1]
    assert ids('not { A "x" }', lines) == [1, 2]


def test_counts_do_not_overlap():
    assert ids('"a a" = 2', ["a a a", "a a a a"]) == [1]
    assert ids('"a" < 1', ["a", "b"]) == [1]


def test_intent_names():
    lines = ["a -> flight+airfare", "b -> and", "c", "d -> two words"]
    assert ids("* -> flight+airfare", lines) == [0]
    assert ids('* -> "and"', lines) == [1]
    assert ids('* -> "two words"', lines) == [3]
    assert ids("* -> not *", lines) == [2]
    assert ids("* -> (and_x or flight+airfare)", lines) == [0]


def test_sorting():
    c = Corpus(["b { A x }", "a b c", "C { A x } { A y }"])
    assert c.query_ids("* sortby:alphabetical") == [1, 0, 2]
    assert c.query_ids("* sortby:slots") == [2, 0, 1]
    c.add_sort("last", lambda s: s.tokens[-1], reverse=True)
    assert c.query_ids("* sortby:last") == [2, 0, 1]
    assert c.query("*").query_ids("* sortby:last") == [2, 0, 1]  # inherited
    with pytest.raises(ValueError):
        c.query("* sortby:nope")


def test_file_round_trip(tmp_path):
    path = tmp_path / "c.txt"
    c = Corpus(["a { B c } -> d, e", "café"])
    c.save(path)
    assert Corpus(path).samples == c.samples
    path.write_text("ok\n\n{ A\n")
    with pytest.raises(DataFormatError, match=":3:"):
        Corpus(path)


def test_index_agrees_with_brute_force():
    """Every short pattern, against an independent, index-free matcher."""
    rng = random.Random(0)

    def matches(elements, s, i):
        if not elements:
            return True
        e, rest = elements[0], elements[1:]
        if e == "*":
            return any(matches(rest, s, j) for j in range(i, len(s.tokens) + 1))
        if e.startswith("{"):
            return any(x.start == i and x.name == e.split()[1] and matches(rest, s, x.end)
                       for x in s.slots)
        return i < len(s.tokens) and s.tokens[i] == e and matches(rest, s, i + 1)

    samples = []
    for _ in range(200):
        parts = [rng.choice(["a", "b", "c", "{ X a }", "{ Y b c }"])
                 for _ in range(rng.randint(1, 6))]
        samples.append(Sample.from_line(" ".join(parts)))
    corpus = Corpus(samples)
    for n in (1, 2, 3):
        for p in itertools.product(["a", "b", "*", "{ X * }", "{ Y * }"], repeat=n):
            expected = [k for k, s in enumerate(samples)
                        if any(matches(p, s, i) for i in range(len(s.tokens) + 1))]
            assert corpus.query_ids('"%s"' % " ".join(p)) == expected, p
