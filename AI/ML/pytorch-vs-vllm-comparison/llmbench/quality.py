"""Output-quality checks: is a faster config still computing the same model?

Run once per config that changes numerics or decoding (quantized weights/KV, speculative decoding)
plus the bf16 references (vllm_default, and pt_sdpa on the PyTorch side), on a server or model
that is already up, after its measured workloads. Greedy (temperature 0) throughout.

  agreement  the 168 unique harness text prompts (workloads.text_prompts' 42 topics x 4 templates),
             AGREE_TOKENS greedy tokens each, sent one at a time (AGREE_CONCURRENCY = 1, so batch
             composition can't change the numerics). Compared with the baseline: exact-match share
             and mean first-divergence position. The baselines (REPEAT_AGREEMENT) run twice: their
             self-agreement is the floor nondeterminism alone produces.
  nll        mean negative log-likelihood per token of the GSM8K test solutions (question +
             reference answer, natural text), from prompt logprobs (vLLM) or one forward pass
             (PyTorch). Perplexity = exp(nll). For FP8-KV configs and their bf16 same-backend bases
             it is measured again with prefill chunked into CHUNK_TOKENS-token pieces
             (`nll_chunked`), so every token after the first chunk attends to K/V read back from the
             cache: the only way prompt logprobs exercise the KV dtype.
  gsm8k      the full GSM8K test set, 4-shot (the first 4 test items are the shots and are not
             scored: 1,315 questions), greedy, answer = the number after '####' (else the last
             number). The baseline runs it twice: flips between identical runs are the noise.

Saved to raw/quality/<config>.json; analysis (results.write_quality) compares each to its baseline
and flags an accuracy drop whose exact sign test has p < SIGN_P (paired 95% CI printed), or a
perplexity rise > PPL_RISE whose paired 95% CI excludes zero.
"""
from __future__ import annotations

import json
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

from .workloads import _TEMPLATES, _TOPICS

AGREE_TOKENS = 128
N_GSM = None            # all of the test set after the shots (1,315)
# offline tests: LLMBENCH_QUALITY_N=<n> shrinks every set to n items; LLMBENCH_FAKE_GSM=1 makes up GSM8K
_TEST_N = int(__import__("os").environ.get("LLMBENCH_QUALITY_N") or 0)
N_SHOTS = 4
CONCURRENCY = 16        # GSM8K / NLL requests in flight
AGREE_CONCURRENCY = 1   # agreement prompts one at a time
SIGN_P = 0.05           # flag: accuracy lower with an exact sign-test p below this
PPL_RISE = 0.02         # flag: perplexity more than 2% above the baseline (and its CI above zero)
CHUNK_TOKENS = 32       # prefill chunk for the KV-reading perplexity
REPEAT_AGREEMENT = ("vllm_default", "vllm_optimized", "pt_sdpa")   # floors: run twice
GSM_URL = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl"
GSM_CACHE = Path.home() / ".cache" / "llmbench" / "gsm8k_test.jsonl"
BASELINE = "vllm_default"


def agreement_prompts() -> list[str]:
    ps = [tpl.format(t=t) for t in _TOPICS for tpl in _TEMPLATES]
    return ps[:_TEST_N] if _TEST_N else ps


def gsm8k() -> list[dict]:
    import os
    if os.environ.get("LLMBENCH_FAKE_GSM") == "1":
        return [dict(question=f"What is {i} + {i}?", answer=f"{i} + {i} = {2 * i}\n#### {2 * i}")
                for i in range(N_SHOTS + (_TEST_N or 20))]
    if _TEST_N:
        return _gsm8k_file()[:N_SHOTS + _TEST_N]
    return _gsm8k_file()


def _gsm8k_file() -> list[dict]:
    if not GSM_CACHE.exists():
        GSM_CACHE.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(GSM_URL, timeout=60) as r:
            GSM_CACHE.write_bytes(r.read())
    items = [json.loads(x) for x in GSM_CACHE.read_text().splitlines() if x.strip()]
    return items if N_GSM is None else items[:N_SHOTS + N_GSM]


def gsm_prompt(shots: list[dict], q: str) -> str:
    head = "".join(f"Question: {s['question']}\nAnswer: {s['answer']}\n\n" for s in shots)
    return head + f"Question: {q}\nAnswer:"


_NUM = r"-?[\d,]*\.?\d+"


def _norm(s: str) -> Optional[str]:
    try:
        f = float(s.replace(",", "").rstrip("."))
    except ValueError:
        return None
    return str(int(f)) if f == int(f) else str(f)


def gsm_answer(text: str) -> Optional[str]:
    """The model's final answer: the number after '####', else the last number it wrote."""
    m = re.search(r"####\s*(" + _NUM + ")", text)
    if m:
        return _norm(m.group(1))
    nums = re.findall(_NUM, text.split("Question:")[0])
    return _norm(nums[-1]) if nums else None


def gsm_gold(answer: str) -> Optional[str]:
    return _norm(answer.split("####")[-1].strip())


# ----------------------------------------------------------------------------
# backends
# ----------------------------------------------------------------------------

class HTTPBackend:
    """A running vLLM server (/v1/completions)."""

    def __init__(self, port: int, model: str, timeout: float = 600.0):
        self.url = f"http://127.0.0.1:{port}/v1/completions"
        self.root = f"http://127.0.0.1:{port}"
        self.model = model
        self.timeout = timeout

    def reset_cache(self) -> bool:
        """Empty the server's prefix cache (dev-mode route, VLLM_SERVER_DEV_MODE=1). A repeat pass
        must start from the same cache state as the first: on a 3090, Qwen3-4B bf16 greedy at c=1
        matched itself on 168/168 prompts fresh-vs-fresh and cached-vs-cached, but only 69/168
        fresh-vs-cached (a prefix-cache hit runs a different attention kernel path)."""
        try:
            urllib.request.urlopen(urllib.request.Request(self.root + "/reset_prefix_cache", data=b"", method="POST"),
                                   timeout=60).read()
            return True
        except Exception:  # noqa: BLE001
            return False

    def _post(self, body: dict) -> dict:
        req = urllib.request.Request(self.url, data=json.dumps(dict(model=self.model, **body)).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read())

    def _map(self, fn, xs, conc: int = CONCURRENCY):
        with ThreadPoolExecutor(conc) as ex:
            return list(ex.map(fn, xs))

    def greedy_ids(self, prompts: list[str], n: int, conc: int = AGREE_CONCURRENCY) -> list[list[int]]:
        def one(p):
            ch = self._post(dict(prompt=p, max_tokens=n, min_tokens=n, temperature=0.0, ignore_eos=True,
                                 logprobs=0, return_tokens_as_token_ids=True))["choices"][0]
            return [int(t.split(":", 1)[1]) for t in ch["logprobs"]["tokens"]]
        return self._map(one, prompts, conc)

    def generate(self, prompts: list[str], n: int, stop: list[str]) -> list[str]:
        def one(p):
            return self._post(dict(prompt=p, max_tokens=n, temperature=0.0, stop=stop))["choices"][0]["text"]
        return self._map(one, prompts)

    def nll(self, texts: list[str]) -> list[tuple[float, int]]:
        """(sum of -logprob, n tokens) per text, first token excluded (it has no context)."""
        def one(t):
            ch = self._post(dict(prompt=t, max_tokens=1, temperature=0.0, prompt_logprobs=0))["choices"][0]
            s, k = 0.0, 0
            for pos in (ch.get("prompt_logprobs") or [])[1:]:
                if not pos:
                    continue
                # prompt_logprobs=0: only the actual token; with more, the actual one is listed too
                lp = min(pos.values(), key=lambda d: d.get("rank", 1) if isinstance(d, dict) else 1)
                v = lp["logprob"] if isinstance(lp, dict) else float(lp)
                s, k = s - v, k + 1
            return s, k
        return self._map(one, texts)


class HFBackend:
    """A model already loaded in the PyTorch worker (static path, greedy generate())."""

    def __init__(self, model, tok, dev: str, gen_kwargs: Optional[dict] = None, batch: int = CONCURRENCY):
        self.model, self.tok, self.dev, self.gen, self.batch = model, tok, dev, dict(gen_kwargs or {}), batch

    def _gen_ids(self, prompts: list[str], n: int, min_new: bool, batch: Optional[int] = None,
                 stop: Optional[list[str]] = None) -> list[list[int]]:
        import torch
        out: list[list[int]] = []
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else 0
        batch = batch or self.batch
        for i in range(0, len(prompts), batch):
            enc = [self.tok.encode(p, add_special_tokens=False) for p in prompts[i:i + batch]]
            L = max(len(e) for e in enc)
            ids = torch.tensor([[pad] * (L - len(e)) + e for e in enc], device=self.dev)
            mask = torch.tensor([[0] * (L - len(e)) + [1] * len(e) for e in enc], device=self.dev)
            kw = dict(max_new_tokens=n, do_sample=False, pad_token_id=pad, **self.gen)
            if min_new:
                kw["min_new_tokens"] = n
            if stop:                      # finish each sequence at the next question (truncated after)
                kw.update(stop_strings=stop, tokenizer=self.tok)
            with torch.inference_mode():
                g = self.model.generate(input_ids=ids, attention_mask=mask, **kw)
            out += [row[L:].tolist() for row in g]
        return out

    def greedy_ids(self, prompts: list[str], n: int, conc: int = AGREE_CONCURRENCY) -> list[list[int]]:
        return [x[:n] for x in self._gen_ids(prompts, n, True, batch=conc)]

    def generate(self, prompts: list[str], n: int, stop: list[str]) -> list[str]:
        texts = self.tok.batch_decode(self._gen_ids(prompts, n, False, stop=stop), skip_special_tokens=True)
        for i, t in enumerate(texts):
            cut = min([t.find(s) for s in stop if s in t] or [len(t)])
            texts[i] = t[:cut]
        return texts

    def nll(self, texts: list[str]) -> list[tuple[float, int]]:
        import torch
        res = []
        for t in texts:
            ids = torch.tensor([self.tok.encode(t, add_special_tokens=False)], device=self.dev)
            with torch.inference_mode():
                logits = self.model(input_ids=ids).logits[0, :-1].float()
            lp = torch.log_softmax(logits, -1).gather(1, ids[0, 1:, None])[:, 0]
            res.append((float(-lp.sum()), int(lp.numel())))
        return res


# ----------------------------------------------------------------------------
# run + compare
# ----------------------------------------------------------------------------

def nll_texts() -> list[str]:
    return [f"Question: {x['question']}\nAnswer: {x['answer']}" for x in gsm8k()[N_SHOTS:]]


def _nll_fields(nl: list[tuple[float, int]], key: str = "nll") -> dict:
    s, k = sum(x for x, _ in nl), sum(n for _, n in nl)
    return {f"{key}_sum": s, f"{key}_tokens": k, key: s / max(1, k), f"{key}_per_text": [list(x) for x in nl]}


def _gsm(backend, test, shots) -> tuple[list[bool], list[str]]:
    gen = backend.generate([gsm_prompt(shots, x["question"]) for x in test], 320, ["\n\nQuestion:", "Question:"])
    return [gsm_answer(g) is not None and gsm_answer(g) == gsm_gold(x["answer"]) for g, x in zip(gen, test)], gen


def run(backend, out_path: Path, repeat_agreement: bool = False, repeat_gsm: bool = False) -> dict:
    """All three checks on one backend; written to out_path and returned."""
    t0 = time.time()
    res: dict = dict(agree_tokens=AGREE_TOKENS, agree_concurrency=AGREE_CONCURRENCY)
    prompts = agreement_prompts()
    reset = getattr(backend, "reset_cache", None)
    if reset is not None:
        res["cache_reset_first"] = reset()        # every config's first pass starts from an empty prefix cache
    res["agreement_ids"] = backend.greedy_ids(prompts, AGREE_TOKENS)
    if repeat_agreement:
        if reset is not None:
            res["cache_reset_agreement_repeat"] = reset()
        res["agreement_ids_repeat"] = backend.greedy_ids(prompts, AGREE_TOKENS)
    items = gsm8k()
    shots, test = items[:N_SHOTS], items[N_SHOTS:]
    res.update(_nll_fields(backend.nll(nll_texts())))
    correct, gen = _gsm(backend, test, shots)
    res.update(gsm8k_correct=correct, gsm8k_acc=sum(correct) / len(correct), gsm8k_n=len(correct), gsm8k_outputs=gen)
    if repeat_gsm:
        if reset is not None:
            res["cache_reset_gsm_repeat"] = reset()
        again, _ = _gsm(backend, test, shots)
        res.update(gsm8k_correct_repeat=again, gsm8k_flips=sum(1 for x, y in zip(correct, again) if x != y))
    res["elapsed_s"] = round(time.time() - t0, 1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res))
    return res


def add_chunked_nll(backend, out_path: Path) -> dict:
    """nll_chunked into an existing quality file, measured on a server whose prefill is chunked
    into CHUNK_TOKENS-token pieces (vllm_runner restarts the config that way for this)."""
    res = json.loads(out_path.read_text())
    t0 = time.time()
    res.update(_nll_fields(backend.nll(nll_texts()), "nll_chunked"), chunk_tokens=CHUNK_TOKENS,
               nll_chunked_s=round(time.time() - t0, 1))
    out_path.write_text(json.dumps(res))
    return res


def agreement(a: list[list[int]], b: list[list[int]]) -> dict:
    """Token-level agreement of two greedy runs over the same prompts."""
    exact, first = 0, []
    for x, y in zip(a, b):
        n = min(len(x), len(y))
        if not n:
            continue
        d = next((i for i in range(n) if x[i] != y[i]), n)
        exact += d == n and len(x) == len(y)
        first.append(d)
    k = len(first)
    return dict(exact_match_share=exact / k if k else float("nan"),
                mean_first_divergence=sum(first) / k if k else float("nan"), n_prompts=k)


def paired_acc_ci(only_base: int, only_cfg: int, n: int) -> tuple[float, float, float]:
    """(difference cfg - base, lo, hi) in accuracy points, paired 95% normal CI over n questions."""
    import math
    if not n:
        return float("nan"), float("nan"), float("nan")
    d = (only_cfg - only_base) / n
    var = ((only_base + only_cfg) / n - d * d) / max(1, n - 1)
    h = 1.96 * math.sqrt(max(0.0, var))
    return d * 100, (d - h) * 100, (d + h) * 100


def paired_ppl_ci(a: list, b: list) -> tuple[float, float, float]:
    """(perplexity change %, lo, hi) of a vs b, paired over texts (95% CI). Token-weighted ratio
    estimator: the point is exactly the corpus perplexity ratio (sum of NLL differences / tokens), and
    the CI is that same estimator's standard error, so the point always lies inside its interval."""
    import math
    pr = [(x[0] - y[0], x[1]) for x, y in zip(a, b) if x[1] and y[1]]
    k = len(pr)
    if k < 3:
        return float("nan"), float("nan"), float("nan")
    n_tot = sum(n for _, n in pr)
    m = sum(d for d, _ in pr) / n_tot
    nbar = n_tot / k
    se = math.sqrt(sum((d - m * n) ** 2 for d, n in pr) / (k * (k - 1))) / nbar
    return tuple((math.exp(v) - 1) * 100 for v in (m, m - 1.96 * se, m + 1.96 * se))


def sign_test_p(a: int, b: int) -> float:
    """Exact two-sided sign test (McNemar) on the questions only one side got right."""
    from math import comb
    n = a + b
    if n == 0:
        return 1.0
    k = min(a, b)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def load(raw_dir: Path, cfg: str) -> Optional[dict]:
    p = raw_dir / "quality" / f"{cfg}.json"
    return json.loads(p.read_text()) if p.exists() else None


def compare(raw_dir: Path, cfg: str, base: str = BASELINE, kv_cache_ppl: bool = False) -> Optional[dict]:
    """cfg vs base. cfg == base: the base against its own repeat (agreement and GSM8K flips).
    kv_cache_ppl: perplexity from the chunked (KV-reading) measurements of both sides."""
    q, b = load(raw_dir, cfg), load(raw_dir, base)
    if q is None or b is None:
        return None
    import math
    self_cmp = cfg == base
    ag = agreement(b["agreement_ids"], b.get("agreement_ids_repeat") or b["agreement_ids"]) if self_cmp else \
        agreement(b["agreement_ids"], q["agreement_ids"])
    qc = q.get("gsm8k_correct_repeat") if self_cmp else q["gsm8k_correct"]
    out = dict(config=cfg, baseline=base, **ag, agree_concurrency=q.get("agree_concurrency", CONCURRENCY),
               gsm8k_n=q["gsm8k_n"], gsm8k_acc=q["gsm8k_acc"] * 100, gsm8k_acc_baseline=b["gsm8k_acc"] * 100)
    key = "nll_chunked" if kv_cache_ppl else "nll"
    if key in q and key in b:
        ppl, ppl_b = math.exp(q[key]), math.exp(b[key])
        ch, lo, hi = paired_ppl_ci(q.get(f"{key}_per_text") or [], b.get(f"{key}_per_text") or [])
        out.update(ppl=ppl, ppl_baseline=ppl_b, ppl_change_pct=(ppl / ppl_b - 1) * 100, ppl_ci_lo=lo, ppl_ci_hi=hi,
                   ppl_source=f"chunked prefill ({q.get('chunk_tokens', CHUNK_TOKENS)}-token chunks, reads the KV cache)"
                   if kv_cache_ppl else "prompt logprobs")
    else:
        out.update(ppl=float("nan"), ppl_baseline=float("nan"), ppl_change_pct=float("nan"), ppl_ci_lo=float("nan"),
                   ppl_ci_hi=float("nan"), ppl_source="not measured (no KV-reading perplexity)" if kv_cache_ppl else "")
    if qc is None:
        out.update(gsm8k_only_base=0, gsm8k_only_cfg=0, gsm8k_diff_pt=float("nan"), gsm8k_ci_lo=float("nan"),
                   gsm8k_ci_hi=float("nan"), gsm8k_sign_p=float("nan"), flag="")
        return out
    both = list(zip(b["gsm8k_correct"], qc))
    ob, oc = sum(1 for x, y in both if x and not y), sum(1 for x, y in both if y and not x)
    d, lo, hi = paired_acc_ci(ob, oc, len(both))
    out.update(gsm8k_only_base=ob, gsm8k_only_cfg=oc, gsm8k_diff_pt=d, gsm8k_ci_lo=lo, gsm8k_ci_hi=hi,
               gsm8k_sign_p=sign_test_p(ob, oc))
    if self_cmp:
        out.update(gsm8k_acc=sum(qc) / len(qc) * 100 if qc else float("nan"), gsm8k_flips=ob + oc)
    flags = []
    if ob > oc and out["gsm8k_sign_p"] < SIGN_P:
        flags.append(f"GSM8K {d:+.1f} pt (95% CI {lo:+.1f}..{hi:+.1f}; {ob} vs {oc} split questions, "
                     f"sign test p={out['gsm8k_sign_p']:.3f})")
    pc = out.get("ppl_change_pct")
    if pc == pc and pc > PPL_RISE * 100 and out["ppl_ci_lo"] == out["ppl_ci_lo"] and out["ppl_ci_lo"] > 0:
        flags.append(f"perplexity {pc:+.1f}% (95% CI {out['ppl_ci_lo']:+.1f}..{out['ppl_ci_hi']:+.1f})")
    out["flag"] = "; ".join(flags)
    return out
