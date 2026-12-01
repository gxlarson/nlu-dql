"""The query language examples in the paper: Table 1 and sections 2.1-2.2."""

import pytest

from nlu_dql import Corpus, Sample, Slot, parse

FIGURE_5 = """\
show balance of both { ACCOUNT checking } and { ACCOUNT savings } -> balance
how much money do i have in my { ACCOUNT premier account } -> balance
transfer { AMOUNT $80 } from { SRC checking } to { DST savings } -> transfer
hello there -> greeting
i want to do a money transfer -> transfer
what's the routing number for my { ACCOUNT savings } -> routing
what is the balance of my { ACCOUNT checkings } please -> balance
move money between two accounts please -> balance
hello please tell me my balance -> greeting, balance
transfer { AMOUNT 500 euros } out of { SRC savings } -> transfer""".splitlines()

FIGURE_2 = """\
hi there what is my balance -> greeting, balance
please book me a spot for { PARTY_SIZE two } at { RESTAURANT City Tavern } -> book_restaurant
are there any { RESTAURANT arbys } { LOCATION with in ten miles of here } -> find_restaurant\
""".splitlines()


def ids(query, lines=FIGURE_5, **kw):
    """1-based positions, as in the paper's Retrieved column."""
    return [i + 1 for i in Corpus(lines, **kw).query_ids(query)]


@pytest.mark.parametrize("query, retrieved", [
    ('{ ACCOUNT "savings" }', [1, 6]),
    ('{ ACCOUNT * } > 1', [1]),
    ('{ * * } = 0', [4, 5, 8, 9]),
    ('"from { SRC * } to { DST * }" -> transfer', [3]),
    ('"* { DST * } * { SRC * } * " -> transfer', []),
    ('{ AMOUNT "500 euros" or "$80" }', [3, 10]),
    ('"*" -> balance and greeting', [9]),
    ('{ AMOUNT * } and not "transfer" -> transfer', []),
    ('"hello" -> greeting sortby:length', [9, 4]),
])
def test_table_1(query, retrieved):
    assert ids(query) == retrieved


def test_data_format():
    s = Sample.from_line("please transfer { AMOUNT 40 bucks } -> transfer")
    assert s.tokens == ("please", "transfer", "40", "bucks")
    assert s.slots == (Slot("AMOUNT", 2, 4),)
    assert s.iob == ["O", "O", "B-AMOUNT", "I-AMOUNT"]
    # Figure 2 also writes the separator as " , ".
    s = Sample.from_line("hello what is my balance -> greeting , balance")
    assert s.intents == ("greeting", "balance")


@pytest.mark.parametrize("line", FIGURE_2 + FIGURE_5)
def test_round_trip(line):
    s = Sample.from_line(line)
    assert s.to_line() == line
    assert Sample.from_iob(s.tokens, s.iob, s.intents) == s


AMOUNTS = ["pay { AMOUNT 40 dollars }",
           "transfer { AMOUNT 40 dollars } now",
           "transfer 40 dollars now",
           "pay { AMOUNT forty five dollars }",
           "pay { AMOUNT dollars }"]


@pytest.mark.parametrize("query, retrieved", [
    ('{ AMOUNT "40 dollars" }', [1, 2]),
    ('{ AMOUNT "* dollars" }', [1, 2, 4]),
    ('{ AMOUNT * }', [1, 2, 4, 5]),
    ('"transfer { AMOUNT "40 dollars" } now"', [2]),
    ('"40 dollars"', [1, 2, 3]),
])
def test_slot_and_string_queries(query, retrieved):
    assert ids(query, AMOUNTS) == retrieved


def test_regex():
    values = ("checking", "checkings", "saving", "savings", "my savings", "check")
    lines = ["{ AMOUNT %s }" % v for v in values]
    assert ids("{ AMOUNT r'checkings?|savings?' }", lines) == [1, 2, 3, 4]


def test_slot_boolean():
    lines = ["{ TARGET checking }", "{ TARGET savings }", "{ TARGET other }", "checking"]
    assert ids('{ TARGET "checking" or "savings" }', lines) == [1, 2]


def test_boolean_and_combination():
    assert ids('not "balance" and "money"') == [2, 5, 8]
    lines = ["transfer to { AMOUNT 1 }", "transfer { AMOUNT 1 }", "transfer"]
    assert ids('not "transfer to" and { AMOUNT * }', lines) == [2]


def test_sequence():
    lines = ["move { AMOUNT 1 } into { TARGET a } out of { SOURCE b } now",
             "{ AMOUNT 1 } { TARGET a } { SOURCE b }",
             "move { TARGET a } with { AMOUNT 1 } from { SOURCE b }",
             "move { AMOUNT 1 } to { TARGET a }"]
    assert ids('"* { AMOUNT * } * { TARGET * } * { SOURCE * } *"', lines) == [1, 2]


def test_number():
    lines = ["none", "{ AMOUNT 1 }", "{ AMOUNT 1 } { X y }", "{ AMOUNT 1 } and { AMOUNT 2 }"]
    assert ids("{ AMOUNT * } > 1", lines) == [4]
    assert ids("{ * * } < 2", lines) == [1, 2]
    assert ids("{ * * } and { * * } < 2", lines) == [2]
    assert ids('"this" = 2', ["this", "this is this", "this this this", "no"]) == [2]


def test_similarity_is_user_defined():
    def currency(a, b):
        return a.replace("$40", "40 dollars") == b
    lines = ["pay { AMOUNT $40 }", "pay { AMOUNT 40 dollars }", "pay { AMOUNT $50 }"]
    assert ids('{ AMOUNT ~"40 dollars" }', lines, similarity=currency) == [1, 2]


def test_similarity_section_5_3():
    lines = ["use ubuntu { UBUNTUVERSION 12.04 }", "use lubuntu { UBUNTUVERSION 12.04 }",
             "use { UBUNTUVERSION Xubuntu 12.04 }", "use debian { UBUNTUVERSION 7 }"]
    assert ids('~"ubuntu { UBUNTUVERSION * }"', lines) == [1, 2]
    assert ids('{ UBUNTUVERSION ~"ubuntu *" }', lines) == [3]


def test_intents():
    assert ids("* -> transfer") == [3, 5, 10]
    assert ids("* -> balance and greeting") == [9]
    assert ids("* -> greeting sortby:length") == [9, 4]
    assert ids('"money" -> not transfer') == [2, 8]


def test_parse_tree_is_exposed():
    q = parse("{ A * } > 1 -> x sortby:slots")
    assert (q.filter.operand.name, q.filter.op, q.filter.number) == ("A", ">", 1)
    assert (q.intent.name, q.sortby) == ("x", "slots")
