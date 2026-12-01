"""Annotated samples and the one-line data format (paper section 2.1)."""

import re
from dataclasses import dataclass
from typing import Tuple


class DataFormatError(ValueError):
    pass


@dataclass(frozen=True)
class Slot:
    """Tokens ``start:end`` of a sample, labeled ``name``."""
    name: str
    start: int
    end: int


# Unescaped braces are delimiters even when not surrounded by spaces. A
# backslash escapes a brace or another backslash, and `\->` is a literal arrow.
_LEXEME = re.compile(r"[{}]|(?:\\[{}\\]|[^\s{}])+")


def _unescape(lexeme):
    if lexeme == "\\->":
        return "->"
    return re.sub(r"\\([{}\\])", r"\1", lexeme)


def _escape(token):
    if token == "->":
        return "\\->"
    return re.sub(r"([{}\\])", r"\\\1", token)


@dataclass(frozen=True)
class Sample:
    tokens: Tuple[str, ...]
    slots: Tuple[Slot, ...] = ()
    intents: Tuple[str, ...] = ()

    @classmethod
    def from_line(cls, line):
        """Parse e.g. ``transfer { AMOUNT 40 bucks } -> transfer``."""
        # A standalone, unescaped arrow separates the text from the intents.
        parts = re.split(r"(?:^|(?<=[\s}]))->(?=\s|$)", line.strip())
        if len(parts) > 2:
            raise DataFormatError("more than one '->' in: %r" % line)
        intents = ()
        if len(parts) == 2:
            intents = tuple(i.strip() for i in parts[1].split(","))
            if not all(intents):
                raise DataFormatError("empty intent label in: %r" % line)

        tokens, slots = [], []
        name, start, in_slot = None, 0, False
        for lexeme in _LEXEME.findall(parts[0]):
            if lexeme == "{":
                if in_slot:
                    raise DataFormatError("nested slot in: %r" % line)
                in_slot, name, start = True, None, len(tokens)
            elif lexeme == "}":
                if not in_slot:
                    raise DataFormatError("unmatched '}' in: %r" % line)
                if name is None or start == len(tokens):
                    raise DataFormatError("slot needs a name and a value in: %r" % line)
                slots.append(Slot(name, start, len(tokens)))
                in_slot = False
            elif in_slot and name is None:
                name = _unescape(lexeme)
            else:
                tokens.append(_unescape(lexeme))
        if in_slot:
            raise DataFormatError("unclosed '{' in: %r" % line)
        return cls(tuple(tokens), tuple(slots), intents)

    @classmethod
    def from_iob(cls, tokens, labels, intents=()):
        """Build a sample from parallel lists of tokens and IOB labels."""
        if len(tokens) != len(labels):
            raise DataFormatError("got %d tokens but %d labels" % (len(tokens), len(labels)))
        slots, name, start = [], None, 0
        for i, label in enumerate(list(labels) + ["O"]):
            prefix, _, label_name = label.partition("-")
            if prefix.upper() not in ("B", "I", "O"):
                raise DataFormatError("not an IOB label: %r" % label)
            if prefix.upper() == "I" and label_name == name:
                continue
            if name is not None:
                slots.append(Slot(name, start, i))
            # An I- label that continues nothing begins a new slot.
            name, start = (None if prefix.upper() == "O" else label_name), i
        return cls(tuple(tokens), tuple(slots), tuple(intents))

    @property
    def text(self):
        return " ".join(self.tokens)

    @property
    def iob(self):
        labels = ["O"] * len(self.tokens)
        for slot in self.slots:
            labels[slot.start] = "B-" + slot.name
            for i in range(slot.start + 1, slot.end):
                labels[i] = "I-" + slot.name
        return labels

    def value(self, slot):
        return " ".join(self.tokens[slot.start:slot.end])

    def to_line(self):
        out = [_escape(t) for t in self.tokens]
        for slot in self.slots:
            out[slot.start] = "{ %s %s" % (_escape(slot.name), out[slot.start])
            out[slot.end - 1] += " }"
        if self.intents:
            out += ["->", ", ".join(self.intents)]
        return " ".join(out)

    __str__ = to_line
