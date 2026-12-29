from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd

MAX_TEXTS = 3000


@dataclass
class Part:
    name: str
    question: str
    options: list[str]
    texts: list[str]
    gold: list[int]
    unlabeled: list[str]


REVISIONS = {
    "DeepPavlov/hwu64": "0dd289ccdeb185ec065d1ebcf5de1c443cd1620f",
    "PolyAI/minds14": "40ce77cb32a384e4d50a568e1ec39ac804019d33",
    "SetFit/20_newsgroups": "f1b91292074e7cfb69be58b642d583ec262f30ed",
    "SetFit/TREC-QC": "0a34640b3cac3affef6f0abdfb81e3d0ecffcf92",
    "SetFit/bbc-news": "9c31f7087a8c225be8b4c420d70216ef1f121eb0",
    "SetFit/student-question-categories": "a0053782f27c4d68d642f4b9169cb1cb49088ee2",
    "TimSchopf/medical_abstracts": "d6afbd7ff4eb215db2470980023d7d7a3dfee7dc",
    "armanc/pubmed-rct20k": "091aec1e2384a20b2b36eb96177755ca13dd0b42",
    "benayas/snips": "16915b895754dd4028068abe52b6851a904977d7",
    "btzsc/btzsc": "fef2a2ac62b69c58670047dddf045c53d7c3cb5e",
    "cardiffnlp/tweet_topic_single": "87b7a0d1c402dbb481db649569c556d9aa27ac05",
    "clinc/clinc_oos": "155b9c710419136e17307b80d0a13e68cd46b4ec",
    "coastalcph/lex_glue": "c23fdff1a6bf74e0e1a71cb86f1e781d37da888c",
    "dair-ai/emotion": "cab853a1dbdf4c42c2b3ef2173804746df8825fe",
    "fancyzhx/ag_news": "eb185aade064a813bc0b7f42de02595523103ca4",
    "gretelai/symptom_to_diagnosis": "722cfb0e11f8ae37339c7f573b5e10429b94df49",
    "mteb/amazon_massive_intent": "940fd47a81eaa7f2cc7b129674d945d618ac38c2",
    "mteb/banking77": "18072d2685ea682290f7b8924d94c62acc19c0b2",
    "mteb/mtop_domain": "b8451f34e224fe9b3b82ac712dba88dcdc9eb58f",
    "mteb/mtop_intent": "9a200bf94b01afa0438a39c54f6a3aceaf78856f",
    "tuetschek/atis": "d44649dde31b4c9d2104aac42a35ed83956e7dec",
    "zeroshot/twitter-financial-news-sentiment": "ccbe24de388e287beb92dd393a335c376b350ac3",
    "zeroshot/twitter-financial-news-topic": "acbc8af2a35ccf0916124efcbe9e6cf25f191012",
}


def download(repo: str, file: str) -> Path:
    if root := os.environ.get("OQD_DATA"):
        local = Path(root) / repo.replace("/", "__") / file
        if local.exists():
            return local
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo, file, repo_type="dataset", revision=REVISIONS[repo]))


@cache
def table(repo: str, file: str) -> pd.DataFrame:
    path = download(repo, file)
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    if path.suffix == ".csv":
        return pd.read_csv(path)
    with gzip.open(path, "rt") if path.suffix == ".gz" else open(path) as f:
        return pd.DataFrame([json.loads(line) for line in f])


def class_names(repo: str, file: str, column: str) -> list[str]:
    import pyarrow.parquet as pq

    header = json.loads(pq.read_schema(download(repo, file)).metadata[b"huggingface"])
    return header["info"]["features"][column]["names"]


Rows = tuple[list[str], list[str]]
Loader = Callable[[str], Rows]


def spaces(name: str) -> str:
    return name.replace("_", " ").strip()


def rows(texts, labels) -> Rows:
    return list(texts), list(labels)


def banking77(split):
    d = table("mteb/banking77", f"data/{split}-00000-of-00001.parquet")
    return rows(d.text, d.label_text.map(spaces))


def banking77_options():
    d = table("mteb/banking77", "data/test-00000-of-00001.parquet")
    return [spaces(x) for x in d.drop_duplicates("label").sort_values("label").label_text]


def clinc_names():
    return class_names("clinc/clinc_oos", "plus/test-00000-of-00001.parquet", "intent")


def clinc150(split):
    d = table("clinc/clinc_oos", f"plus/{split}-00000-of-00001.parquet")
    names = clinc_names()
    d = d[d.intent != names.index("oos")]
    return rows(d.text, [spaces(names[i]) for i in d.intent])


def massive(split):
    d = table("mteb/amazon_massive_intent", f"{split}/en.json.gz")
    return rows(d.text, d.label.map(spaces))


def massive_options():
    d = table("mteb/amazon_massive_intent", "train/en.json.gz")
    return [spaces(x) for x in sorted(set(d.label))]


def hwu64_options():
    d = table("DeepPavlov/hwu64", "intents/intents-00000-of-00001.parquet")
    return [spaces(x) for x in d.sort_values("id").name]


def hwu64(split):
    d = table("DeepPavlov/hwu64", f"data/{split}-00000-of-00001.parquet")
    names = hwu64_options()
    return rows(d.utterance, [names[i] for i in d.label])


NEWSGROUPS = {
    "alt.atheism": "atheism",
    "comp.graphics": "computer graphics",
    "comp.os.ms-windows.misc": "Microsoft Windows",
    "comp.sys.ibm.pc.hardware": "IBM PC hardware",
    "comp.sys.mac.hardware": "Apple Mac hardware",
    "comp.windows.x": "X Window System",
    "misc.forsale": "items for sale",
    "rec.autos": "cars",
    "rec.motorcycles": "motorcycles",
    "rec.sport.baseball": "baseball",
    "rec.sport.hockey": "hockey",
    "sci.crypt": "cryptography",
    "sci.electronics": "electronics",
    "sci.med": "medicine",
    "sci.space": "space",
    "soc.religion.christian": "Christianity",
    "talk.politics.guns": "gun politics",
    "talk.politics.mideast": "Middle East politics",
    "talk.politics.misc": "politics",
    "talk.religion.misc": "religion",
}


def news20(split):
    d = table("SetFit/20_newsgroups", f"{split}.jsonl")
    d = d[d.text.str.strip() != ""]
    return rows(d.text, d.label_text.map(NEWSGROUPS))


FINANCE_TOPICS = [
    "Analyst Update",
    "Fed | Central Banks",
    "Company or Product News",
    "Treasuries | Corporate Debt",
    "Dividend News",
    "Earnings",
    "Energy | Oil",
    "Financials",
    "Currencies",
    "General News | Opinion",
    "Gold | Metals | Materials",
    "IPO",
    "Legal | Regulation",
    "M&A | Investments",
    "Macro",
    "Markets",
    "Politics",
    "Personnel Change",
    "Stock Commentary",
    "Stock Movement",
]


def fin_topic(split):
    file = "topic_valid.csv" if split == "test" else "topic_train.csv"
    d = table("zeroshot/twitter-financial-news-topic", file)
    return rows(d.text, [FINANCE_TOPICS[i] for i in d.label])


FINANCE_SENTIMENT = ["bearish", "bullish", "neutral"]


def fin_sentiment(split):
    file = "sent_valid.csv" if split == "test" else "sent_train.csv"
    d = table("zeroshot/twitter-financial-news-sentiment", file)
    return rows(d.text, [FINANCE_SENTIMENT[i] for i in d.label])


EMOTIONS = ["sadness", "joy", "love", "anger", "fear", "surprise"]


def emotion(split):
    d = table("dair-ai/emotion", f"split/{split}-00000-of-00001.parquet")
    return rows(d.text, [EMOTIONS[i] for i in d.label])


ANSWER_TYPES = {
    "ABBR": "abbreviation",
    "ENTY": "entity or thing",
    "DESC": "description or explanation",
    "HUM": "person or group",
    "LOC": "location",
    "NUM": "number, date or quantity",
}


def trec6(split):
    d = table("SetFit/TREC-QC", f"{split}.jsonl")
    return rows(d.text, d.label_coarse_original.map(ANSWER_TYPES))


NEWS = ["world", "sports", "business", "science and technology"]


def ag_news(split):
    d = table("fancyzhx/ag_news", f"data/{split}-00000-of-00001.parquet")
    return rows(d.text, [NEWS[i] for i in d.label])


def snips(split):
    d = table("benayas/snips", "data/test-00000-of-00001.parquet")
    return rows(d.text, [re.sub(r"(?<=[a-z])(?=[A-Z])", " ", x).lower() for x in d.category])


def atis_table(split):
    d = table("tuetschek/atis", f"atis_{split}.csv")
    return d[~d.intent.str.contains("+", regex=False)]


def atis_name(intent):
    return "meaning of an abbreviation" if intent == "abbreviation" else spaces(intent)


def atis(split):
    d = atis_table(split)
    return rows(d.text, d.intent.map(atis_name))


def atis_options():
    return [atis_name(x) for x in sorted(set(atis_table("test").intent))]


def bbc_news(split):
    d = table("SetFit/bbc-news", "test.jsonl")
    return rows(d.text, d.label_text)


def mtop_intent(split):
    d = table("mteb/mtop_intent", f"en/{split}.jsonl")
    return rows(d.text, d.label_text.map(lambda x: x.replace("_", " ").lower()))


def mtop_domain(split):
    d = table("mteb/mtop_domain", f"en/{split}.jsonl")
    return rows(d.text, d.label_text.map(spaces))


DISEASES = [
    "neoplasms",
    "digestive system diseases",
    "nervous system diseases",
    "cardiovascular diseases",
    "general pathological conditions",
]


def medical_abstracts(split):
    d = table("TimSchopf/medical_abstracts", f"data/{split}-00000-of-00001.parquet")
    return rows(d.medical_abstract, [DISEASES[i - 1] for i in d.condition_label])


def ledgar_options():
    return class_names("coastalcph/lex_glue", "ledgar/test-00000-of-00001.parquet", "label")


def ledgar(split):
    d = table("coastalcph/lex_glue", f"ledgar/{split}-00000-of-00001.parquet")
    names = ledgar_options()
    return rows(d.text, [names[i] for i in d.label])


def symptoms(split):
    d = table("gretelai/symptom_to_diagnosis", f"{split}.jsonl")
    return rows(d.input_text, d.output_text)


def tweet_topic_options():
    path = download("cardiffnlp/tweet_topic_single", "dataset/label.single.json")
    ids = json.loads(path.read_text())
    return [x.replace("_&_", " and ").replace("_", " ") for x in sorted(ids, key=ids.get)]


def tweet_topic(split):
    d = table("cardiffnlp/tweet_topic_single", "dataset/split_temporal/test_2021.single.json")
    names = tweet_topic_options()
    return rows(d.text, [names[i] for i in d.label])


def student_subject(split):
    d = table("SetFit/student-question-categories", "test.jsonl")
    return rows(d.text, d.label_text)


def pubmed_rct(split):
    d = table("armanc/pubmed-rct20k", "test.jsonl")
    return rows(d.text, d.label)


MINDS = "en-US/train-00000-of-00001.parquet"


def minds14_options():
    return [spaces(x) for x in class_names("PolyAI/minds14", MINDS, "intent_class")]


def minds14(split):
    d = table("PolyAI/minds14", MINDS)
    names = minds14_options()
    return rows(d.english_transcription, [names[i] for i in d.intent_class])


@dataclass
class Task:
    question: str
    load: Loader
    options: Callable[[], list[str]] | None = None
    train: bool = True


NEWS_QUESTION = "What is the topic of this news article?"
VOICE_QUESTION = "What does the user want the voice assistant to do?"

DOMAIN = {
    "banking77": Task(
        "What is the intent of this banking customer's message?", banking77, banking77_options
    ),
    "clinc150": Task(
        "What is the intent of this user request to a virtual assistant?",
        clinc150,
        lambda: [spaces(x) for x in clinc_names() if x != "oos"],
    ),
    "massive": Task(VOICE_QUESTION, massive, massive_options),
    "hwu64": Task("What does the user want the home assistant to do?", hwu64, hwu64_options),
    "news20": Task("What is this newsgroup post about?", news20, lambda: list(NEWSGROUPS.values())),
    "fin_topic": Task(
        "What is the topic of this financial news tweet?", fin_topic, lambda: FINANCE_TOPICS
    ),
    "emotion": Task("Which emotion does the writer express?", emotion, lambda: EMOTIONS),
    "trec6": Task(
        "What kind of answer does this question ask for?",
        trec6,
        lambda: list(ANSWER_TYPES.values()),
    ),
    "ag_news": Task(NEWS_QUESTION, ag_news, lambda: NEWS),
    "snips": Task(VOICE_QUESTION, snips, train=False),
    "atis": Task("What is this airline travel query asking about?", atis, atis_options),
    "bbc_news": Task(NEWS_QUESTION, bbc_news, train=False),
    "mtop_intent": Task("What does the user want the assistant to do?", mtop_intent),
    "mtop_domain": Task("Which domain does this assistant request belong to?", mtop_domain),
    "fin_sentiment": Task(
        "What is the sentiment of this financial news tweet?",
        fin_sentiment,
        lambda: FINANCE_SENTIMENT,
    ),
    "medical_abstracts": Task(
        "Which medical condition does this abstract describe?",
        medical_abstracts,
        lambda: DISEASES,
    ),
    "ledgar": Task("What is the main topic of this contract provision?", ledgar, ledgar_options),
    "symptoms": Task("Which condition best explains the patient's symptoms?", symptoms),
    "tweet_topic": Task(
        "What is the topic of this tweet?", tweet_topic, tweet_topic_options, train=False
    ),
    "student_subject": Task(
        "Which school subject does this exam question belong to?", student_subject, train=False
    ),
    "pubmed_rct": Task(
        "Which section of a medical abstract does this sentence come from?",
        pubmed_rct,
        train=False,
    ),
    "minds14": Task(
        "What is the intent of this bank customer's phone request?",
        minds14,
        minds14_options,
        train=False,
    ),
}


BTZSC = [
    "agnews",
    "amazonpolarity",
    "appreviews",
    "banking77",
    "biasframes_intent",
    "biasframes_offensive",
    "biasframes_sex",
    "capsotu",
    "emotiondair",
    "empathetic",
    "financialphrasebank",
    "imdb",
    "manifesto",
    "massive",
    "rottentomatoes",
    "trueteacher",
    "wikitoxic_insult",
    "wikitoxic_obscene",
    "wikitoxic_threat",
    "wikitoxic_toxicaggregated",
    "yahootopics",
    "yelpreviews",
]


def btzsc(name: str) -> tuple[str, list[str], list[str], list[int]]:
    d = table("btzsc/btzsc", f"{name}/test-00000-of-00001.parquet")
    options = sorted(d.hypothesis.unique())
    d = d[d.labels == 1]
    gold = [options.index(h) for h in d.hypothesis]
    return "Which statement is true of this text?", options, list(d.text), gold


def halves(name, question, options, texts, gold) -> list[Part]:
    half = np.array([hashlib.sha1(t.encode()).digest()[0] % 2 for t in texts])
    parts = []
    for which, letter in enumerate("AB"):
        mine, other = np.flatnonzero(half == which), np.flatnonzero(half != which)
        other = other[np.random.default_rng(0).permutation(len(other))[:MAX_TEXTS]]
        parts.append(
            Part(
                f"{name}.{letter}",
                question,
                options,
                [texts[i] for i in mine],
                [gold[i] for i in mine],
                [texts[i] for i in other],
            )
        )
    return parts


def parts(suite: str, name: str) -> list[Part]:
    if suite == "btzsc":
        return halves(name, *btzsc(name))
    task = DOMAIN[name]
    texts, labels = task.load("test")
    options = task.options() if task.options else sorted(set(labels))
    gold = [options.index(x) for x in labels]
    if not task.train:
        return halves(name, task.question, options, texts, gold)
    seen = set(texts)
    unlabeled = [t for t in task.load("train")[0] if t not in seen]
    order = np.random.default_rng(0).permutation(len(unlabeled))
    order = order[: max(MAX_TEXTS, 30 * len(options))]
    unlabeled = [unlabeled[i] for i in order]
    return [Part(name, task.question, options, texts, gold, unlabeled)]


def tasks(suite: str) -> list[str]:
    return list(DOMAIN) if suite == "domain" else BTZSC


def fingerprint(texts: list[str]) -> str:
    return hashlib.sha1("\0".join(texts).encode()).hexdigest()


if __name__ == "__main__":
    for suite in ("domain", "btzsc"):
        for name in tasks(suite):
            p = parts(suite, name)
            sizes = f"{sum(len(x.texts) for x in p):6d} test texts, {len(p[0].options):3d} options"
            print(f"{suite:7s} {name:26s} {sizes}, {[len(x.unlabeled) for x in p]} unlabeled")
