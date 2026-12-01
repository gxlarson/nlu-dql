"""Download (once, checksummed) and load the public datasets used in the paper."""

import hashlib
import json
import re
import urllib.request
from functools import lru_cache
from pathlib import Path

from nlu_dql import Corpus, Sample

CACHE = Path(__file__).parent / ".dataset_cache"

_MIT = "https://groups.csail.mit.edu/sls/downloads/"
_GH = "https://raw.githubusercontent.com/"
_ATIS = _GH + "yvchen/JointSLU/master/data/"
_BRAUN = _GH + "sebischair/NLU-Evaluation-Corpora/master/"
_SNIPS = _GH + "MiuLab/SlotGated-SLU/master/data/snips/"

# name -> (url, sha256)
FILES = {
    "atis_train": (_ATIS + "atis-2.train.w-intent.iob",
        "c4b1fe74c23b226814ca0cb905eb68190226f3954799277a873a7d29347b7d0e"),
    "atis_dev": (_ATIS + "atis-2.dev.w-intent.iob",
        "99385eebb9295a214ed8a1c0cc547eb8e8d0618c2a4f1094720d52d8902f7ffc"),
    "atis_test": (_ATIS + "atis.test.w-intent.iob",
        "744bc272bce1c6a828df7b5580b47a4aee2ad2019e5d2376c348bea1c15f0d6e"),
    "movie_train": (_MIT + "movie/engtrain.bio",
        "68d90d7b29bc7dbf54efce6dfddbcdcb685293a00eaf76cd48c3acb5d3b68fe8"),
    "movie_test": (_MIT + "movie/engtest.bio",
        "2ba7c6da2e5c1d897ebbcbcefad9e0f03eed41b183106e7f26b7f24b704282fd"),
    "restaurant_train": (_MIT + "restaurant/restauranttrain.bio",
        "f51794247426c975e7701011d4dba668ac6b881358f162e2c2c10709f2d17b9b"),
    "restaurant_test": (_MIT + "restaurant/restauranttest.bio",
        "09809dd126a3781c4205d06e721752054e51a10b1c98f3495ef17cd723f25ce2"),
    "askubuntu.json": (_BRAUN + "AskUbuntuCorpus.json",
        "2eaac51ed3d53e06bc90f48d29367214ecf788965c6f540992250a0f12447b49"),
    "clinc.json": (_GH + "clinc/oos-eval/master/data/data_full.json",
        "36923c3705a59e08fe9c3883d8bc2dd966ef93e22cb78ac41171782a698d56e0"),
    "snips_train.seq.in": (_SNIPS + "train/seq.in",
        "04ad1e3f2121d83c6478f9a4b17d2dbdc21d06d6127f73cb7af835ed733f9855"),
    "snips_train.seq.out": (_SNIPS + "train/seq.out",
        "fd5f2121d8055827e5d6b3d3bac30f3d7e94e82a5d437751960cbdd9e1b4f6d3"),
    "snips_train.label": (_SNIPS + "train/label",
        "bfd7df6cf9dd76c5da5d8b61bc85f90386197bdd3d7510c1d324c051537b962f"),
    "snips_valid.seq.in": (_SNIPS + "valid/seq.in",
        "64e0f6d8ad8aab3a3828164d7d53731a0993d3ca1aed437ceaca6d3d568d410e"),
    "snips_valid.seq.out": (_SNIPS + "valid/seq.out",
        "712e6d34feb8d52d208b820a5f8bae6e6ff990f08374507dfde22de389088319"),
    "snips_valid.label": (_SNIPS + "valid/label",
        "9c1dd041216f647bcfca838aaf1a48eb5781e4404256d31ff07cd38a5436c52f"),
    "snips_test.seq.in": (_SNIPS + "test/seq.in",
        "c1e341173fcea2951a8ca371956a6f81c76de87b9583c62eb87edd6158fa3a7c"),
    "snips_test.seq.out": (_SNIPS + "test/seq.out",
        "58c07c9097d5e1f78889765c2a535a160f6455b90b3142055c8051847afcca47"),
    "snips_test.label": (_SNIPS + "test/label",
        "37a26da3ad079bb41c42c85a3a8f827eb47efec4c5917ce5d08f4b2736e4f830"),
}


def _read(name):
    url, sha256 = FILES[name]
    path = CACHE / name
    if path.exists():
        data = path.read_bytes()
    else:
        with urllib.request.urlopen(url, timeout=120) as response:
            data = response.read()
    if hashlib.sha256(data).hexdigest() != sha256:
        raise RuntimeError("%s does not have the expected checksum: either %s changed, or "
                           "the cached copy is damaged (delete it to retry)" % (name, url))
    if not path.exists():
        CACHE.mkdir(exist_ok=True)
        path.write_bytes(data)
    return data.decode("utf-8")


@lru_cache(maxsize=None)
def atis(*parts, split_intents=True):
    samples = []
    for part in parts:
        for line in _read("atis_" + part).splitlines():
            text, _, annotation = line.partition("\t")
            tokens, labels = text.split(), annotation.split()
            intents = [labels[-1].replace("atis_", "")]
            if split_intents:
                intents = intents[0].split("#")
            # Drop BOS and EOS; the last label is the intent.
            samples.append(Sample.from_iob(tokens[1:-1], labels[1:-1], intents))
    return Corpus(samples)


@lru_cache(maxsize=None)
def mit(*names):
    samples = []
    for name in names:
        for block in re.split(r"\n\s*\n", _read(name).replace("\r\n", "\n").strip()):
            rows = [line.split("\t") for line in block.split("\n")]
            samples.append(Sample.from_iob([r[1] for r in rows], [r[0] for r in rows]))
    return Corpus(samples)


@lru_cache(maxsize=None)
def snips(*parts):
    samples = []
    for part in parts:
        files = [_read("snips_%s.%s" % (part, kind)).splitlines()
                 for kind in ("seq.in", "seq.out", "label")]
        for text, labels, intent in zip(*files):
            samples.append(Sample.from_iob(text.split(), labels.split(), [intent.strip()]))
    return Corpus(samples)


@lru_cache(maxsize=None)
def clinc(*parts):
    data = json.loads(_read("clinc.json"))
    return Corpus([Sample(tuple(text.split()), (), (intent,))
                   for part in parts for text, intent in data[part]])


@lru_cache(maxsize=None)
def askubuntu():
    """Slots are placed using the published token offsets, errors included."""
    samples = []
    for sentence in json.loads(_read("askubuntu.json"))["sentences"]:
        tokens = re.findall(r"\w+|[^\w\s]", sentence["text"])
        labels = ["O"] * len(tokens)
        for e in sentence["entities"]:
            for i in range(e["start"], e["stop"] + 1):
                labels[i] = ("B-" if i == e["start"] else "I-") + e["entity"]
        samples.append(Sample.from_iob(tokens, labels, [sentence["intent"]]))
    return Corpus(samples)
