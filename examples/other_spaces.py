import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from oqd import compile_vectors

HERE = Path(__file__).parent
MODEL = sys.argv[1] if len(sys.argv) > 1 else "sentence-transformers/all-MiniLM-L6-v2"

tokenizer, model = AutoTokenizer.from_pretrained(MODEL), AutoModel.from_pretrained(MODEL).eval()


@torch.inference_mode()
def embed(texts):
    batch = tokenizer(texts, padding=True, truncation=True, return_tensors="pt")
    mask = batch["attention_mask"][..., None]
    mean = (model(**batch).last_hidden_state * mask).sum(1) / mask.sum(1)
    return torch.nn.functional.normalize(mean, dim=1).numpy()


options = json.loads((HERE / "bank.json").read_text())["options"]
past, new, gold = (
    (HERE / f"bank_{name}.txt").read_text().splitlines() for name in ("calls", "new", "gold")
)
gold = np.array([options.index(x) for x in gold])
names, past, new = embed(options), embed(past), embed(new)

cosine = (new @ names.T).argmax(1)
compiled = compile_vectors(names, past)(new).argmax(1)
print(f"cosine with the names of the options: {np.mean(cosine == gold):.1%} right")
print(f"compiled with {len(past)} unlabeled texts:   {np.mean(compiled == gold):.1%} right")
