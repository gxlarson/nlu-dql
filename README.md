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
    booktitle = "Proceedings of the Twelfth Language Resources and Evaluation Conference",
    year = "2020",
    url = "https://aclanthology.org/2020.lrec-1.873/",
    pages = "7060--7068",
    ISBN = "979-10-95546-34-4"
}
```

## License

MIT. See `LICENSE`.
