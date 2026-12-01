# nlu-dql

An implementation of the Data Query Language and Corpus Tools from
[Data Query Language and Corpus Tools for Slot-Filling and Intent Classification Data](https://aclanthology.org/2020.lrec-1.873/)
(Larson, Guldan & Leach, LREC 2020). Python 3.8+, no dependencies.

```python
from nlu_dql import Corpus

corpus = Corpus([                       # or Corpus("path/to/corpus.txt")
    "transfer { AMOUNT $80 } from { SRC checking } to { DST savings } -> transfer",
    "hello please tell me my balance -> greeting, balance",
])
print(corpus.query('"from { SRC * } to { DST * }" -> transfer'))
```

`query` returns a sub-corpus; `query_ids` returns positions; `nlu_dql.parse`
returns the parse tree. IOB data can be loaded with `Sample.from_iob`.

## Queries

| Query | Retrieves samples |
|---|---|
| `"make a transfer"` | containing that token sequence |
| `{ AMOUNT "40 dollars" }` | with an AMOUNT slot of exactly that value |
| `{ AMOUNT "* dollars" }` | with an AMOUNT slot ending in "dollars" |
| `{ AMOUNT r'\d+ dollars' }` | with an AMOUNT slot matching a regex |
| `{ TARGET "checking" or "savings" }` | with a TARGET slot of either value |
| `"transfer { AMOUNT "40 dollars" } now"` | with a slot in the given context |
| `"* { AMOUNT * } * { TARGET * } *"` | with slots in that order |
| `{ AMOUNT * } > 1`, `{ * * } = 0`, `"this" = 2` | by number of occurrences (`<`, `>`, `=`) |
| `{ AMOUNT ~"40 dollars" }` | by similarity: `Corpus(..., similarity=f, threshold=t)` |
| `not "transfer to" and { AMOUNT * }` | by boolean combination |
| `* -> balance and not transfer` | by intent |
| `* sortby:length` | sorted by `length`, `slots`, `alphabetical`, or `corpus.add_sort(...)` |

The full grammar is at the top of `nlu_dql/parser.py`.

## Corpus tools

Methods of `Corpus`, and so also of query results:

| Method | Returns |
|---|---|
| `summary()` | sample, intent, slot and vocabulary counts, TTR, diversity |
| `average_length()` | mean tokens per sample |
| `intent_frequencies()`, `slot_frequencies()`, `token_frequencies(intent=None)` | counts |
| `ttr()` | type-token ratio |
| `diversity(n=3, include_self=True)` | mean n-gram distance within each class |
| `train.coverage(test, n=3)` | how well `train` covers `test` |
| `tfidf(intent)` | token weights for an intent |
| `context(slot, n=1, side="left")` | n-grams beside a slot (`left`, `right`, `both`) |
| `slot_value_distribution(slot)` | counts of a slot's values |

Distributions are `Counter`s, so `.most_common(10)` works. Diversity takes time
quadratic in class size: about 20 seconds for a single class of 12,000 samples.

## Where the paper leaves room for interpretation

* **Wildcards** match one or more tokens in a slot value ("any token(s)
  followed by"), but zero or more in a string, so slot sequences also match
  adjacent slots.
* **`{ * * } < 2`** includes samples with no slots, consistent with
  `{ * * } = 0`. The paper's prose suggests "at least one"; for that, write
  `{ * * } and { * * } < 2`.
* **Matching is case-insensitive**, as the paper's `GetWeather` / `getweather`
  and `UBUNTUVERSION` examples imply. `Corpus(..., case_sensitive=True)` makes
  tokens and regexes (not slot or intent names) case-sensitive.
* **`sortby:length`** is longest first, as in Table 1; `sortby:slots` is likewise
  descending.
* **Precedence** is `not`, `and`, `or`. Parentheses are an addition.
* **Regexes** must match a whole slot value. They may also be used as a query on
  their own, matching anywhere in the text (an addition).
* **Similarity** compares a whole slot value, or within a longer string, spans
  with the same number of tokens. The paper leaves the function to the user; the
  default is `difflib` ratio >= 0.8.
* **Backslash escapes** for literal braces, quotes, etc. are an addition.
* Section 5.5's `'"forecast" -> not getweather"'` has a stray final quote, and is
  rejected as a syntax error.

Corpus tools:

* **Diversity** follows the printed formula, which counts pairs of a sample with
  itself. Table 2 is mostly closer to `include_self=False`.
* **Multi-label samples** belong to each of their classes. On ATIS this gives
  Table 2's 18 intents and 0.297 TTR.
* **Coverage** averages over the classes present in both corpora, since the
  maximum is undefined for the rest. A test-only class does not lower it.
* **n-gram orders longer than both samples** contribute zero similarity, so
  samples shorter than `n` are at nonzero distance even from themselves.
* **tf-idf** is raw count * ln(classes / classes with the token), which
  reproduces Figure 9. Adjacent slots in contexts are shown as slot names, and
  sentence boundaries as `_BOS_`/`_EOS_`, as in Figure 7.

## Tests

`python -m pytest` covers all of Table 1 and the section 2 examples.

`python -m pytest --datasets` also checks results on ATIS, MIT Movie, MIT
Restaurant, Snips, AskUbuntu and Larson et al. (2019) against the paper. The
first run downloads them (about 8 MB) to `tests/.dataset_cache`.

## Citation

If you use this toolkit, please cite the paper:

```bibtex
@inproceedings{larson-etal-2020-data,
    title = "Data Query Language and Corpus Tools for Slot-Filling and Intent Classification Data",
    author = "Larson, Stefan  and
      Guldan, Eric  and
      Leach, Kevin",
    editor = "Calzolari, Nicoletta  and
      B{\'e}chet, Fr{\'e}d{\'e}ric  and
      Blache, Philippe  and
      Choukri, Khalid  and
      Cieri, Christopher  and
      Declerck, Thierry  and
      Goggi, Sara  and
      Isahara, Hitoshi  and
      Maegaard, Bente  and
      Mariani, Joseph  and
      Mazo, H{\'e}l{\`e}ne  and
      Moreno, Asuncion  and
      Odijk, Jan  and
      Piperidis, Stelios",
    booktitle = "Proceedings of the Twelfth Language Resources and Evaluation Conference",
    month = may,
    year = "2020",
    address = "Marseille, France",
    publisher = "European Language Resources Association",
    url = "https://aclanthology.org/2020.lrec-1.873/",
    pages = "7060--7068",
    language = "eng",
    ISBN = "979-10-95546-34-4"
}
```

## License

MIT. See `LICENSE`.
