"""Parse tree nodes.

Boolean nodes are shared by the three places the language allows boolean
expressions: whole queries, slot values, and intents. Leaves differ:

* query leaves:      All, Pattern, SlotQuery, Regex, Compare
* slot-value leaves: AnyValue, Pattern, Regex
* intent leaves:     AnyIntent, Intent

Query and intent nodes have ``evaluate(index)``, returning a set of sample ids.
Slot-value nodes have ``matches_value(index, sid, slot)``. ``terms(index)``
gives index terms that any match must contain, used to narrow the candidates.
"""

from dataclasses import dataclass
from typing import Any, Optional, Tuple


# ---------------------------------------------------------------- booleans

@dataclass(frozen=True)
class Not:
    child: Any

    def evaluate(self, index):
        return index.all - self.child.evaluate(index)

    def matches_value(self, index, sid, slot):
        return not self.child.matches_value(index, sid, slot)

    def terms(self, index):
        return set()


@dataclass(frozen=True)
class And:
    left: Any
    right: Any

    def evaluate(self, index):
        left = self.left.evaluate(index)
        return left & self.right.evaluate(index) if left else left

    def matches_value(self, index, sid, slot):
        return (self.left.matches_value(index, sid, slot)
                and self.right.matches_value(index, sid, slot))

    def terms(self, index):
        return self.left.terms(index) | self.right.terms(index)


@dataclass(frozen=True)
class Or:
    left: Any
    right: Any

    def evaluate(self, index):
        return self.left.evaluate(index) | self.right.evaluate(index)

    def matches_value(self, index, sid, slot):
        return (self.left.matches_value(index, sid, slot)
                or self.right.matches_value(index, sid, slot))

    def terms(self, index):
        return self.left.terms(index) & self.right.terms(index)


# --------------------------------------------------------- pattern elements
# ends(index, sid, starts) yields every position where a match beginning at
# one of `starts` can end.

@dataclass(frozen=True)
class Run:
    """Consecutive literal tokens, matched exactly or by similarity (`~`)."""
    tokens: Tuple[str, ...]
    similar: bool = False

    def matches(self, index, value):
        want = tuple(index.norm(t) for t in self.tokens)
        if self.similar:
            return index.similar(" ".join(value), " ".join(want))
        return value == want

    def ends(self, index, sid, starts):
        tokens, n = index.tokens[sid], len(self.tokens)
        for start in starts:
            if start + n <= len(tokens) and self.matches(index, tokens[start:start + n]):
                yield start + n

    def terms(self, index):
        return set() if self.similar else {("token", index.norm(t)) for t in self.tokens}


@dataclass(frozen=True)
class Wildcard:
    min_tokens: int

    def ends(self, index, sid, starts):
        return range(min(starts) + self.min_tokens, len(index.tokens[sid]) + 1)

    def terms(self, index):
        return set()


# ------------------------------------------------------------------ leaves

class _Countable:
    """A leaf that can be counted within a sample, and so used with < > =."""

    def candidates(self, index):
        """Superset of the matching samples, from the inverted indices."""
        return index.lookup(self.terms(index))

    def evaluate(self, index):
        return {sid for sid in self.candidates(index) if self.count(index, sid)}


@dataclass(frozen=True)
class All:
    def evaluate(self, index):
        return set(index.all)


@dataclass(frozen=True)
class AnyValue:
    def matches_value(self, index, sid, slot):
        return True

    def terms(self, index):
        return set()


@dataclass(frozen=True)
class Pattern(_Countable):
    """A quoted string: literal runs, wildcards and (in queries) slots."""
    elements: Tuple[Any, ...]

    def _ends(self, index, sid, starts, limit):
        for element in self.elements:
            starts = {e for e in element.ends(index, sid, starts) if e <= limit}
            if not starts:
                break
        return starts

    def count(self, index, sid):
        """Number of non-overlapping occurrences, scanning left to right."""
        count, pos, n = 0, 0, len(index.tokens[sid])
        while pos < n:
            ends = self._ends(index, sid, {pos}, n)
            count += bool(ends)
            pos = min(ends) if ends else pos + 1
        return count

    def evaluate(self, index):
        def found(sid):
            n = len(index.tokens[sid])
            return bool(self._ends(index, sid, set(range(n)), n)) if n else False
        return {sid for sid in self.candidates(index) if found(sid)}

    def matches_value(self, index, sid, slot):
        # An operand without wildcards is compared with the whole value, so a
        # similarity function may equate values of different lengths.
        if len(self.elements) == 1 and isinstance(self.elements[0], Run):
            return self.elements[0].matches(index, index.tokens[sid][slot.start:slot.end])
        return slot.end in self._ends(index, sid, {slot.start}, slot.end)

    def terms(self, index):
        return set().union(*(e.terms(index) for e in self.elements))


@dataclass(frozen=True)
class Regex(_Countable):
    """r'...': must match all of a slot value, or any part of a sample's text."""
    source: str

    def count(self, index, sid):
        return sum(1 for _ in index.regex(self.source).finditer(index.corpus[sid].text))

    def matches_value(self, index, sid, slot):
        value = index.corpus[sid].value(slot)
        return index.regex(self.source).fullmatch(value) is not None

    def terms(self, index):
        return set()


@dataclass(frozen=True)
class SlotQuery(_Countable):
    """{ NAME value }. A name of None is the `*` wildcard."""
    name: Optional[str]
    value: Any

    def _matches(self, index, sid, slot):
        return ((self.name is None or index.norm_name(slot.name) == index.norm_name(self.name))
                and self.value.matches_value(index, sid, slot))

    def count(self, index, sid):
        return sum(self._matches(index, sid, s) for s in index.corpus[sid].slots)

    def ends(self, index, sid, starts):
        for slot in index.corpus[sid].slots:
            if slot.start in starts and self._matches(index, sid, slot):
                yield slot.end

    def terms(self, index):
        name = None if self.name is None else index.norm_name(self.name)
        return {("slot", name)} | self.value.terms(index)


@dataclass(frozen=True)
class Compare:
    """operand < n, operand > n, or operand = n."""
    operand: Any
    op: str
    number: int

    def _holds(self, count):
        return {"<": count < self.number, ">": count > self.number,
                "=": count == self.number}[self.op]

    def evaluate(self, index):
        candidates = self.operand.candidates(index)
        result = {sid for sid in candidates if self._holds(self.operand.count(index, sid))}
        if self._holds(0):  # samples the index rules out have a count of zero
            result |= index.all - candidates
        return result


@dataclass(frozen=True)
class AnyIntent:
    def evaluate(self, index):
        return index.lookup({("intent", None)})


@dataclass(frozen=True)
class Intent:
    name: str

    def evaluate(self, index):
        return index.lookup({("intent", index.norm_name(self.name))})


@dataclass(frozen=True)
class Query:
    filter: Any
    intent: Any = None
    sortby: Optional[str] = None

    def evaluate(self, index):
        ids = self.filter.evaluate(index)
        return ids if self.intent is None else ids & self.intent.evaluate(index)
