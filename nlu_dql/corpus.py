"""Corpus: a queryable list of samples backed by inverted indices."""

import os
import re
from collections import defaultdict
from difflib import SequenceMatcher

from .parser import parse
from .sample import DataFormatError, Sample
from .tools import CorpusTools


def default_similarity(a, b):
    return SequenceMatcher(None, a, b, autojunk=False).ratio()


# name -> (key function, descending?)
DEFAULT_SORTS = {
    "alphabetical": (lambda s: s.text.lower(), False),
    "length": (lambda s: len(s.tokens), True),  # longest first, as in Table 1
    "slots": (lambda s: len(s.slots), True),
}


class _Index:
    """Inverted indices from tokens, slot names and intents to sample ids."""

    def __init__(self, corpus):
        self.corpus = corpus
        self.all = frozenset(range(len(corpus)))
        self.tokens = []
        self._postings = defaultdict(set)
        for sid, sample in enumerate(corpus):
            tokens = tuple(self.norm(t) for t in sample.tokens)
            self.tokens.append(tokens)
            terms = [("token", t) for t in tokens]
            terms += [("slot", self.norm_name(s.name)) for s in sample.slots]
            terms += [("intent", self.norm_name(i)) for i in sample.intents]
            # A name of None stands for "any slot" / "any intent".
            terms += [("slot", None)] if sample.slots else []
            terms += [("intent", None)] if sample.intents else []
            for term in terms:
                self._postings[term].add(sid)

    def norm(self, token):
        return token if self.corpus.case_sensitive else token.lower()

    @staticmethod
    def norm_name(name):
        """Slot and intent names are always case-insensitive."""
        return name.lower()

    def lookup(self, terms):
        """Samples containing every term."""
        postings = sorted((self._postings.get(t, set()) for t in terms), key=len)
        return set.intersection(*postings) if postings else set(self.all)

    def similar(self, a, b):
        return self.corpus.similarity(a, b) >= self.corpus.threshold

    def regex(self, source):
        return re.compile(source, 0 if self.corpus.case_sensitive else re.IGNORECASE)


class Corpus(CorpusTools):
    """An ordered, read-only collection of samples.

    ``source`` is the path of a file in the one-line-per-sample format, or an
    iterable of samples and/or lines. ``similarity(a, b)`` defines the `~`
    operator: it receives the corpus text and the query text (lowercased unless
    ``case_sensitive``), and may return a bool or a number, which must be at
    least ``threshold``.
    """

    def __init__(self, source, similarity=default_similarity, threshold=0.8,
                 case_sensitive=False):
        self.similarity = similarity
        self.threshold = threshold
        self.case_sensitive = case_sensitive
        self._sorts = dict(DEFAULT_SORTS)
        self._index = None
        if isinstance(source, (str, os.PathLike)):
            with open(source, encoding="utf-8-sig") as f:
                self.samples = tuple(_parse_lines(f, str(source)))
        else:
            self.samples = tuple(s if isinstance(s, Sample) else Sample.from_line(s)
                                 for s in source)

    def add_sort(self, name, key, reverse=False):
        """Make ``sortby:name`` order samples by ``key(sample)``."""
        self._sorts[name] = (key, reverse)

    def query(self, text):
        """Return the sub-corpus of samples matching a query."""
        sub = Corpus((self.samples[i] for i in self.query_ids(text)),
                     self.similarity, self.threshold, self.case_sensitive)
        sub._sorts = dict(self._sorts)
        return sub

    def query_ids(self, text):
        """Like :meth:`query`, but return positions in this corpus."""
        query = parse(text)
        if query.sortby is not None and query.sortby not in self._sorts:
            raise ValueError("unknown sort %r (available: %s)"
                             % (query.sortby, ", ".join(sorted(self._sorts))))
        if self._index is None:
            self._index = _Index(self)
        ids = sorted(query.evaluate(self._index))
        if query.sortby is not None:
            key, reverse = self._sorts[query.sortby]
            ids.sort(key=lambda i: key(self.samples[i]), reverse=reverse)
        return ids

    def save(self, path):
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.writelines(s.to_line() + "\n" for s in self.samples)

    def __len__(self):
        return len(self.samples)

    def __iter__(self):
        return iter(self.samples)

    def __getitem__(self, i):
        return self.samples[i]

    def __str__(self):
        return "\n".join(map(str, self.samples))

    def __repr__(self):
        return "<Corpus of %d samples>" % len(self)


def _parse_lines(lines, name):
    for number, line in enumerate(lines, 1):
        if line.strip():
            try:
                yield Sample.from_line(line)
            except DataFormatError as e:
                raise DataFormatError("%s:%d: %s" % (name, number, e)) from None
