"""Corpus tools: summary statistics and pattern mining (paper section 3).

Mixed into :class:`nlu_dql.Corpus`. Tokens are lowercased unless the corpus is
case-sensitive. A multi-label sample belongs to each of its intent classes, and
samples without an intent form a class of their own (named None).
"""

import math
from collections import Counter, defaultdict

BOS, EOS = "_BOS_", "_EOS_"


class CorpusTools:

    # ------------------------------------------------ summary statistics

    def summary(self, n=3):
        """The columns of Table 2, other than coverage, as a dict."""
        return {"samples": len(self),
                "intents": len(self.intent_frequencies()),
                "slots": len(self.slot_frequencies()),
                "vocab": len(self.token_frequencies()),
                "ttr": self.ttr(),
                "diversity": self.diversity(n)}

    def average_length(self):
        """Mean number of tokens per sample."""
        return _mean([len(s.tokens) for s in self])

    def intent_frequencies(self):
        """Number of samples in each intent class."""
        return Counter(i for s in self for i in s.intents)

    def slot_frequencies(self):
        """Number of occurrences of each slot."""
        return Counter(slot.name for s in self for slot in s.slots)

    def token_frequencies(self, intent=None):
        """Token counts, over the whole corpus or one intent class."""
        if intent is None:
            return Counter(t for s in self for t in self._tokens(s))
        return Counter(t for tokens in self._intent_class(intent) for t in tokens)

    def ttr(self):
        """Type-token ratio, averaged over intent classes."""
        ratios = []
        for samples in self._classes().values():
            tokens = [t for sample in samples for t in sample]
            if tokens:
                ratios.append(len(set(tokens)) / len(tokens))
        return _mean(ratios)

    def diversity(self, n=3, include_self=True):
        """Mean distance between samples of a class, averaged over classes.

        Distance is one minus the mean Jaccard overlap of 1..n-grams. As in the
        paper's formula, pairs of a sample with itself are included; otherwise
        they are left out, as are classes with just one sample.
        """
        _check_n(n)
        means = []
        for samples in self._classes().values():
            size = len(samples)
            similarity = _pair_similarity(samples, n)
            pairs = size * (size - 1)
            if include_self:
                similarity += sum(min(len(s), n) for s in samples) / n
                pairs += size
            if pairs:
                means.append(1 - similarity / pairs)
        return _mean(means)

    def coverage(self, other, n=3):
        """How well this corpus (X, e.g. train) covers another (Y, e.g. test).

        The similarity of each sample in ``other`` to its nearest neighbor here
        in the same class, averaged by class. Only classes in both corpora count.
        """
        _check_n(n)
        ours, theirs = self._classes(), other._classes()
        return _mean([_class_coverage(ours[c], theirs[c], n) for c in theirs if c in ours])

    # ------------------------------------------------------ pattern mining

    def tfidf(self, intent):
        """tf-idf weight of each token in an intent class.

        Each class is one document: raw term count * ln(classes / classes
        containing the token).
        """
        counts = self.token_frequencies(intent)
        classes = self._classes()
        df = Counter(t for samples in classes.values() for t in {t for s in samples for t in s})
        return Counter({t: tf * math.log(len(classes) / df[t]) for t, tf in counts.items()})

    def context(self, slot, n=1, side="left"):
        """Distribution of the n-grams next to a slot.

        ``side`` is "left", "right", or "both" for (left, right) pairs. A
        neighboring slot counts as one token, shown as its uppercased name.
        """
        _check_n(n)
        if side not in ("left", "right", "both"):
            raise ValueError("side must be 'left', 'right' or 'both', not %r" % (side,))
        contexts = Counter()
        for sample in self:
            units, positions = self._masked(sample)
            for i in (i for i, name in positions if name.lower() == slot.lower()):
                left = " ".join(units[max(0, i - n):i])
                right = " ".join(units[i + 1:i + 1 + n])
                contexts[{"left": left, "right": right, "both": (left, right)}[side]] += 1
        return contexts

    def slot_value_distribution(self, slot):
        """Number of occurrences of each value of a slot."""
        return Counter(" ".join(self._tokens(s)[x.start:x.end])
                       for s in self for x in s.slots if x.name.lower() == slot.lower())

    # -------------------------------------------------------------- helpers

    def _tokens(self, sample):
        if self.case_sensitive:
            return sample.tokens
        return tuple(t.lower() for t in sample.tokens)

    def _classes(self):
        classes = defaultdict(list)
        for sample in self:
            for intent in {i.lower() for i in sample.intents} or (None,):
                classes[intent].append(self._tokens(sample))
        return dict(classes)

    def _intent_class(self, intent):
        classes = self._classes()
        if intent.lower() not in classes:
            raise ValueError("no samples with intent %r" % intent)
        return classes[intent.lower()]

    def _masked(self, sample):
        """Tokens with each slot collapsed, and the (position, name) of each."""
        units, positions, pos = [BOS], [], 0
        tokens = self._tokens(sample)
        for slot in sample.slots:
            units.extend(tokens[pos:slot.start])
            positions.append((len(units), slot.name))
            units.append(slot.name.upper())
            pos = slot.end
        units.extend(tokens[pos:])
        units.append(EOS)
        return units, positions


def _mean(values):
    return sum(values) / len(values) if values else 0.0


def _check_n(n):
    if n < 1:
        raise ValueError("n must be at least 1")


def _ngrams(tokens, k):
    return {tokens[i:i + k] for i in range(len(tokens) - k + 1)}


def _overlaps(grams, postings):
    """How many n-grams each earlier sample shares with ``grams``."""
    counts = Counter()
    for gram in grams:
        if gram in postings:
            counts.update(postings[gram])
    return counts


def _pair_similarity(samples, n):
    """Total 1 - D(a, b) over all ordered pairs of distinct positions."""
    total = 0.0
    for k in range(1, n + 1):
        postings, sizes = defaultdict(list), []
        for i, sample in enumerate(samples):
            grams = _ngrams(sample, k)
            shared = _overlaps(grams, postings)
            # Pairs alike in overlap and size have equal similarity; grouping
            # them keeps this quadratic loop out of the interpreter.
            groups = Counter(zip(shared.values(), map(sizes.__getitem__, shared)))
            for (common, size), pairs in groups.items():
                total += 2 * pairs * common / (size + len(grams) - common)
            for gram in grams:
                postings[gram].append(i)
            sizes.append(len(grams))
    return total / n


def _class_coverage(xs, ys, n):
    indices = []
    for k in range(1, n + 1):
        postings, sizes = defaultdict(list), []
        for i, x in enumerate(xs):
            grams = _ngrams(x, k)
            sizes.append(len(grams))
            for gram in grams:
                postings[gram].append(i)
        indices.append((k, postings, sizes))
    nearest = []
    for y in ys:
        similarity = defaultdict(float)
        for k, postings, sizes in indices:
            grams = _ngrams(y, k)
            for i, common in _overlaps(grams, postings).items():
                similarity[i] += common / (sizes[i] + len(grams) - common)
        nearest.append(max(similarity.values(), default=0.0) / n)
    return _mean(nearest)
