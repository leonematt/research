"""One fixed prompt set per workload, shared by every config, repeat and engine, plus what the
engines generated from it.

Prompt sets
-----------
Random-dataset workloads (grid / reference / prefix / rate) are measured on the vLLM side by
`vllm bench serve --dataset-name random --seed S`. Its RandomDataset is deterministic for a given
seed, tokenizer and shape, so the harness rebuilds the very same prompt texts in-process: to hash
them, and to hand them to the PyTorch worker, which tokenizes them the way the server does. (Its
"random" prompts are runs of consecutive token ids, decoded; they are not natural text.) `mixed`
and `text` workloads use the harness's own generator (workloads.make_prompts) with the same fixed
seed. The seed no longer changes per repeat: every repeat of every config sees identical prompts,
and `prompt_hash` on each row lets the analysis assert that.

Outputs
-------
Every request's generated text is saved to raw/outputs/<config>__<workload>__r<rep>.json.gz, in
prompt order, so speculative decoding can be checked against its non-speculative target and
looping generations can be flagged (`distinct4_mean`, `looping_share` on each row).
"""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
from typing import Optional

from .workloads import PromptSet, Workload, make_prompts

BENCH_KINDS = ("grid", "reference", "prefix", "rate")      # vllm bench's random dataset
LOOPING_DISTINCT4 = 0.5      # a generation with fewer distinct 4-grams than this is looping


def prompt_hash(ps: PromptSet) -> str:
    body = ps.texts if ps.texts and not ps.ids else ps.ids
    return hashlib.sha1(json.dumps([body, ps.out_lens], separators=(",", ":")).encode()).hexdigest()[:16]


def _bench_texts(w: Workload, n: int, seed: int, model: str) -> list[str]:
    """Exactly the prompts `vllm bench serve --dataset-name random --seed seed` sends."""
    from vllm.benchmarks.datasets.datasets import RandomDataset
    from vllm.tokenizers import get_tokenizer

    tok = get_tokenizer(model)
    reqs = RandomDataset(random_seed=seed, dataset_path=None).sample(
        tokenizer=tok, num_requests=n, prefix_len=w.prefix_len, input_len=w.input_len, output_len=w.output_len,
        range_ratio=0.0)
    return [r.prompt for r in reqs]


def prompt_set(w: Workload, n: int, seed: int, model: str, vocab: list[int], tokenizer=None,
               cache_dir: Optional[Path] = None, need_ids: bool = False) -> PromptSet:
    """The workload's prompt set (n prompts, fixed seed). For bench workloads `texts` holds the
    prompts; `ids` too when need_ids (PyTorch side) and a tokenizer is given."""
    key = f"{w.name}__n{n}__s{seed}"
    path = cache_dir / f"{key}.json" if cache_dir is not None else None
    ps = None
    if path is not None and path.exists():
        d = json.loads(path.read_text())
        ps = PromptSet(ids=d.get("ids") or [], texts=d.get("texts") or [], out_lens=d["out_lens"])
    elif w.kind in BENCH_KINDS:
        ps = PromptSet(texts=_bench_texts(w, n, seed, model), out_lens=[w.output_len] * n)
    else:
        ps = make_prompts(w, n, vocab, seed, tokenizer=tokenizer)
    if path is not None and not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(dict(ids=ps.ids, texts=ps.texts, out_lens=ps.out_lens, hash=prompt_hash(ps))))
    h = prompt_hash(ps)
    if need_ids and not ps.ids and ps.texts and tokenizer is not None:
        # the server's /v1/completions tokenizes a text prompt with special tokens (Qwen3 adds none)
        ps = PromptSet(ids=[tokenizer.encode(t) for t in ps.texts], texts=ps.texts, out_lens=ps.out_lens)
    ps.hash = h            # hash of the set as generated (texts for bench workloads), engine-independent
    return ps


# ----------------------------------------------------------------------------
# outputs
# ----------------------------------------------------------------------------

def distinct4(ids: list[int]) -> float:
    grams = [tuple(ids[i:i + 4]) for i in range(len(ids) - 3)]
    return len(set(grams)) / len(grams) if grams else float("nan")


def output_stats(token_lists: list[list[int]]) -> dict:
    d = [distinct4(t) for t in token_lists]
    d = [x for x in d if x == x]
    if not d:
        return {}
    return dict(distinct4_mean=sum(d) / len(d), looping_share=sum(1 for x in d if x < LOOPING_DISTINCT4) / len(d))


def save_outputs(raw_dir: Path, cfg: str, wl: str, rep: int, texts: list, extra: Optional[dict] = None) -> Path:
    out = raw_dir / "outputs"
    out.mkdir(exist_ok=True)
    p = out / f"{cfg}__{wl}__r{rep}.json.gz"
    with gzip.open(p, "wt") as f:
        json.dump(dict(texts=texts, **(extra or {})), f)
    return p


def load_outputs(raw_dir: Path, cfg: str, wl: str, rep: Optional[int] = None) -> Optional[dict]:
    files = sorted((raw_dir / "outputs").glob(f"{cfg}__{wl}__r*.json.gz")) if rep is None else \
        [raw_dir / "outputs" / f"{cfg}__{wl}__r{rep}.json.gz"]
    for p in files:
        if p.exists():
            with gzip.open(p, "rt") as f:
                return json.load(f)
    return None
