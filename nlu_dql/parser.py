r"""Query parser: a hand-written lexer and a bottom-up shift-reduce parser.

    query   : expr [ '->' intent ] [ 'sortby:' NAME ]
    expr    : expr 'or' expr | expr 'and' expr | 'not' expr | '(' expr ')'
            | operand ( '<' | '>' | '=' ) NUMBER | operand | '*' | '"*"'
    operand : string | slot | regex
    string  : [ '~' ] '"' ( TOKEN | '*' | slot )+ '"'
    slot    : '{' ( NAME | '*' ) value '}'
    value   : value 'or' value | value 'and' value | 'not' value | '(' value ')'
            | '*' | regex | [ '~' ] '"' ( TOKEN | '*' )+ '"'
    regex   : "r'" ... "'"
    intent  : intent 'or' intent | intent 'and' intent | 'not' intent
            | '(' intent ')' | '*' | NAME | '"' NAME '"'

`not` binds tightest, then `and`, then `or`. Inside quotes a backslash escapes
any of " * { } \.
"""

import re
from collections import namedtuple

from .nodes import (All, And, AnyIntent, AnyValue, Compare, Intent, Not, Or, Pattern, Query,
                    Regex, Run, SlotQuery, Wildcard)


class QuerySyntaxError(ValueError):
    def __init__(self, message, text, pos):
        super().__init__("%s at position %d\n  %s\n  %s^" % (message, pos, text, " " * pos))
        self.pos = pos


# kind is one of: atom not and or ( ) cmp -> sortby } end
_Token = namedtuple("_Token", "kind value pos")

_QUERY, _VALUE, _INTENT = "query", "slot value", "intent"
_COUNTABLE = (Pattern, SlotQuery, Regex)
_PRECEDENCE = {"or": 1, "and": 2, "not": 3}


class _Lexer:
    def __init__(self, text):
        self.text = text
        self.pos = 0

    def error(self, message, pos=None):
        return QuerySyntaxError(message, self.text, self.pos if pos is None else pos)

    def skip_space(self):
        self.take(r"\s*")

    def take(self, pattern):
        """Consume a regex at the current position, or return None."""
        match = re.compile(pattern).match(self.text, self.pos)
        if match:
            self.pos = match.end()
        return match

    def next(self, mode):
        """The next token of an expression of the given mode."""
        self.skip_space()
        pos = self.pos
        if pos == len(self.text):
            return _Token("end", None, pos)

        def token(kind, value=None):
            return _Token(kind, value, pos)

        if self.take(r"[()]"):
            return token(self.text[pos])
        if self.take(r"\*(?![^\s(){}<>=\-])"):
            return token("atom", {_QUERY: All, _VALUE: AnyValue, _INTENT: AnyIntent}[mode]())
        if mode != _VALUE:
            match = self.take(r"sortby\s*:\s*([^\s:]+)")
            if match:
                return token("sortby", match.group(1))
        match = self.take(r"(not|and|or)(?![^\s(){}\"~])")
        if match:
            return token(match.group(1))

        if mode == _INTENT:
            match = self.take(r'"\s*([^"]*[^"\s])\s*"') or self.take(r'([^\s()"]+)')
            if not match:
                raise self.error("expected an intent")
            return token("atom", Intent(match.group(1)))

        if self.take("r(?=['\"])"):
            return token("atom", self.regex(pos))
        if self.take(r"~\s*(?=\")"):
            return token("atom", self.string(mode, similar=True))
        if self.text[pos] == '"':
            return token("atom", self.string(mode, similar=False))

        if mode == _VALUE:
            if self.take("}"):
                return token("}")
            raise self.error("expected *, a quoted string or a regex as the slot value")

        if self.text[pos] == "{":
            return token("atom", self.slot())
        if self.take("->"):
            return token("->")
        match = self.take(r"([<>=])\s*([0-9]+)(?![^\s()\-])")
        if match:
            return token("cmp", (match.group(1), int(match.group(2))))
        if self.text[pos] in "<>=":
            raise self.error("expected a whole number after '%s'" % self.text[pos])
        if self.text[pos] == "~":
            raise self.error("'~' must be followed by a quoted string")
        raise self.error("unexpected input (search strings need quote marks)")

    def regex(self, pos):
        quote = self.text[self.pos]
        match = self.take(r"%s((?:\\.|[^\\%s])*)%s" % (quote, quote, quote))
        if not match:
            raise self.error("unterminated regular expression", pos)
        try:
            re.compile(match.group(1))
        except re.error as e:
            raise self.error("invalid regular expression (%s)" % e, pos)
        return Regex(match.group(1))

    def slot(self):
        start = self.pos
        self.take(r"\{\s*")
        match = self.take(r"[^\s{}\"]+")
        if not match:
            raise self.error("expected a slot name")
        name = None if match.group() == "*" else match.group()
        value, _ = _parse_expression(self, _VALUE, ("}",), start)
        return SlotQuery(name, value)

    def string(self, mode, similar):
        """A quoted string. Slots, with their own quotes, may nest in queries."""
        start = self.pos
        self.pos += 1
        elements, literals = [], []
        # "* dollars" in a slot value means one or more tokens before "dollars"
        # (2.2.1); in a sequence (2.2.4) a wildcard may also match nothing.
        wildcard = Wildcard(1 if mode == _VALUE else 0)

        def flush():
            if literals:
                elements.append(Run(tuple(literals), similar))
                del literals[:]

        while True:
            self.skip_space()
            if self.pos == len(self.text):
                raise self.error("unterminated string", start)
            if self.take('"'):
                break
            if self.text[self.pos] == "{":
                if mode == _VALUE:
                    raise self.error("slots cannot be nested inside a slot value")
                flush()
                elements.append(self.slot())
                continue
            pos = self.pos
            match = self.take(r"(?:\\[\"*{}\\]|[^\s\"{}])+")
            if not match:
                raise self.error("unmatched '}' (write \\} for a literal brace)")
            if match.group() == "*":
                flush()
                elements.append(wildcard)
            elif "*" in re.sub(r"\\[\"*{}\\]", "", match.group()):
                raise self.error("'*' stands for whole tokens; write \\* for a literal "
                                 "asterisk, or use a regular expression", pos)
            else:
                literals.append(re.sub(r"\\([\"*{}\\])", r"\1", match.group()))
        flush()

        if not elements:
            raise self.error("empty string", start)
        if mode == _QUERY:
            # Strings match anywhere, so outer wildcards add no constraint.
            while elements and isinstance(elements[0], Wildcard):
                elements.pop(0)
            while elements and isinstance(elements[-1], Wildcard):
                elements.pop()
            if not elements:
                return All()
        return Pattern(tuple(elements))


def _parse_expression(lexer, mode, terminators, start=None):
    """Shift-reduce parse up to a terminator; returns (tree, terminator token).

    The stack holds operator tokens and reduced 'expr' tokens.
    """
    stack = []

    def top(i=1):
        return stack[-i].kind if len(stack) >= i else None

    def reduce_while(min_precedence):
        while _PRECEDENCE.get(top(2), 0) >= min_precedence:
            right = stack.pop()
            op = stack.pop()
            if op.kind == "not":
                stack.append(_Token("expr", Not(right.value), op.pos))
            else:
                left = stack.pop()
                node = And if op.kind == "and" else Or
                stack.append(_Token("expr", node(left.value, right.value), left.pos))

    while True:
        token = lexer.next(mode)
        have_operand = top() == "expr"

        if token.kind in ("atom", "not", "("):
            if have_operand:
                raise lexer.error("expected 'and' or 'or' before this", token.pos)
            stack.append(token._replace(kind="expr") if token.kind == "atom" else token)
            continue

        if token.kind not in ("and", "or", ")", "cmp") + terminators:
            if token.kind == "end" and start is not None:
                raise lexer.error("unclosed '{'", start)
            what = "end of query" if token.kind == "end" else "'%s'" % token.kind
            raise lexer.error("unexpected %s in %s" % (what, mode), token.pos)
        if not have_operand:
            raise lexer.error("expected a search term", token.pos)

        if token.kind == "cmp":
            # Binds tighter than any boolean operator, so reduce right away.
            operand = stack.pop()
            if not isinstance(operand.value, _COUNTABLE):
                raise lexer.error("only a string, slot or regex can be counted", token.pos)
            stack.append(operand._replace(value=Compare(operand.value, *token.value)))
        elif token.kind in ("and", "or"):
            reduce_while(_PRECEDENCE[token.kind])
            stack.append(token)
        else:
            reduce_while(1)
            if token.kind == ")":
                if top(2) != "(":
                    raise lexer.error("unmatched ')'", token.pos)
                expr = stack.pop()
                stack[-1] = expr
            elif len(stack) > 1:
                raise lexer.error("unclosed '('", stack[-2].pos)
            else:
                return stack[0].value, token


def parse(text):
    """Parse a query string into a :class:`nlu_dql.nodes.Query` tree."""
    lexer = _Lexer(text)
    intent = sortby = None
    tree, token = _parse_expression(lexer, _QUERY, ("->", "sortby", "end"))
    if token.kind == "->":
        intent, token = _parse_expression(lexer, _INTENT, ("sortby", "end"))
    if token.kind == "sortby":
        sortby = token.value
        lexer.skip_space()
        if lexer.pos < len(text):
            raise lexer.error("unexpected input after sortby")
    return Query(tree, intent, sortby)
