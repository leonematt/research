"""Which measurements may be attributed to an optimization, and how large an effect must be to count.

Built from results.csv, results_all.csv and summary.json, written to analysis.json, and used by
results.py (optimizations / category_summary / ladder / engine_matrix) and report.py.

capacity_limited  a (config, workload) cell where any counted repeat preempted requests. Throughput
                  there depends on the size of the config's KV pool, which differs between configs
                  for reasons that have nothing to do with the knob (compile mode, draft model, FP8
                  KV). These cells are kept out of every attribution number and reported apart.
reference         the largest grid workload on which every bf16 vLLM config ran without
                  preemptions (configs that preempt by design or carry a draft model are exempt).
signatures        the resolved engine state of each config (what the engine reported, not what was
                  asked for). Two configs with equal signatures are a NOOP pair, unless they differ
                  by a flag the harness can't read back (UNVERIFIED) or are literally the same
                  definition (duplicate). Comparisons across a NOOP pair are excluded.
noise floors      per metric, measured two ways: the spread between repeats of one cell (same
                  server session) and the disagreement between configs with identical resolved
                  state (separate sessions). The larger p90 is the floor, never below FLOOR_MIN
                  (3% for throughput, more for tail latencies) and widened to the drift the
                  vllm_default re-measurements found, when that is larger. Effects within 2x the
                  floor are "no measurable effect".
drift             vllm_default re-measured at the reference every few configs (--drift-every),
                  each probe against vllm_default's own measurement earlier in the run.
pt_optimized rule this card keeps its torchao quant as pt_optimized only if it beats pt_compile at
                  every measured c>=2 point and passes the quality gate vs pt_sdpa; otherwise
                  pt_optimized is restricted to c=1 and pt_compile is the static-path anchor at c>1.
"""
from __future__ import annotations

import itertools
import json
import math
from pathlib import Path

from .util import is_num

# preempts on purpose (it is the KV-pressure config): never blocks the reference choice
PREEMPTS_BY_DESIGN = {"gpu_mem_low"}
# flags whose effect the harness can't read back from the engine (no fact records it)
UNREADABLE_FLAGS = {"--block-size": "KV block size", "--max-num-seqs": "running-request cap",
                    "-O3": "passes -O3 adds over -O2"}
# workload kinds where output throughput is just the offered load (open loop, below saturation)
OPEN_LOOP_KINDS = {"rate"}
THROUGHPUT_METRICS = {"output_throughput", "output_throughput_per_gpu", "request_throughput",
                      "total_token_throughput"}
OPEN_LOOP_FOCUS_METRICS = ["request_goodput", "median_ttft_ms", "p99_ttft_ms", "median_tpot_ms", "p99_tpot_ms"]
FLOOR_METRICS = ["output_throughput", "output_throughput_per_gpu", "request_throughput", "request_goodput",
                 "median_ttft_ms", "p99_ttft_ms", "median_tpot_ms", "p99_tpot_ms", "median_e2el_ms", "peak_mem_gib"]
UNMEASURED_FLOOR = 0.05
# never call an effect real below these, whatever the repeats measured: run-to-run state (clocks,
# thermal, allocator) moves numbers this much between sessions on a consumer card
FLOOR_MIN = {"output_throughput": 0.03, "output_throughput_per_gpu": 0.03, "request_throughput": 0.03,
             "request_goodput": 0.03, "median_ttft_ms": 0.05, "p99_ttft_ms": 0.10, "median_tpot_ms": 0.03,
             "p99_tpot_ms": 0.05, "median_e2el_ms": 0.03, "peak_mem_gib": 0.01}
DRIFT_TO_FLOOR = {"output_throughput": ["output_throughput", "output_throughput_per_gpu", "request_throughput",
                                        "request_goodput"],
                  "median_ttft_ms": ["median_ttft_ms"], "median_tpot_ms": ["median_tpot_ms"],
                  "median_e2el_ms": ["median_e2el_ms"]}


def _none(v) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v)) or str(v).strip().lower() in ("", "none", "nan")


def is_quantized(cfg: dict, facts: dict) -> bool:
    if cfg.get("engine") == "pytorch":
        return not _none(facts.get("quant")) or "quant=" in str(facts.get("resolved") or "")
    return (not _none(facts.get("cfg_quantization")) or str(facts.get("cfg_kv_cache_dtype") or "auto") != "auto"
            or bool(cfg.get("model_override")))


def is_spec(cfg: dict, facts: dict) -> bool:
    if cfg.get("engine") == "pytorch":
        return "draft=" in str(facts.get("resolved") or "") or bool((cfg.get("pt") or {}).get("assisted"))
    return not _none(facts.get("cfg_speculative"))


def signature(cfg: dict, facts: dict) -> tuple:
    """The engine state a config resolved to, as the engine reported it."""
    if cfg.get("engine") == "pytorch":
        # `resolved` omits use_kernels; `kernels` is read back from the loaded model
        return ("pytorch", str(facts.get("resolved") or ""), bool(facts.get("kernels")), cfg.get("client") or "default")
    sig = {}
    for k, v in facts.items():
        if not (k.startswith("cfg_") or k == "attention_backend"):
            continue
        v = "" if v is None else str(v).strip()
        if k == "attention_backend":
            v = v.removesuffix(" attention")          # two log lines print the same backend
        if k == "cfg_custom_ops" and v in ("", "[]"):
            v = "none"                                # empty list = vLLM's default ("none" under Inductor)
        sig[k] = v.lower()
    return ("vllm", tuple(sorted(sig.items())), cfg.get("model_override") or "", cfg.get("client") or "default",
            facts.get("gpu_mem_used"))


def _definition(cfg: dict) -> tuple:
    return (tuple(cfg.get("args") or []), json.dumps(cfg.get("env") or {}, sort_keys=True), cfg.get("model_override"),
            cfg.get("client"), json.dumps(cfg.get("pt") or {}, sort_keys=True))


def _flags(args: list) -> dict:
    """CLI args -> {flag: value} ('' for a bare switch)."""
    out, i = {}, 0
    args = list(args or [])
    while i < len(args):
        a = str(args[i])
        if a.startswith("-"):
            nxt = args[i + 1] if i + 1 < len(args) else None
            if nxt is not None and not str(nxt).startswith("-"):
                out[a] = str(nxt)
                i += 2
                continue
            out[a] = ""
        i += 1
    return out


def _unreadable_diff(a: dict, b: dict) -> list[str]:
    fa, fb = _flags(a.get("args")), _flags(b.get("args"))
    diff = {k for k in fa.keys() | fb.keys() if fa.get(k) != fb.get(k)}
    return sorted({f"{flag} ({what})" for flag, what in UNREADABLE_FLAGS.items() if flag in diff})


def config_pairs(summary: dict) -> dict:
    """Every same-engine config pair with identical resolved state, classified."""
    cfgs = {c["name"]: c for c in summary.get("configs", [])}
    facts = summary.get("server_facts", {})
    live = [n for n in cfgs if facts.get(n, {}).get("status") == "ok"]
    sigs = {n: signature(cfgs[n], facts[n]) for n in live}
    pairs = []
    for x, y in itertools.combinations(live, 2):
        if cfgs[x].get("engine") != cfgs[y].get("engine") or sigs[x] != sigs[y]:
            continue
        if _definition(cfgs[x]) == _definition(cfgs[y]):
            kind, why = "duplicate", "same definition"
        elif (unread := _unreadable_diff(cfgs[x], cfgs[y])):
            kind, why = "unverified", "differ only by flags that can't be read back: " + ", ".join(unread)
        else:
            kind, why = "noop", "different flags, same resolved engine state"
        pairs.append(dict(a=x, b=y, kind=kind, why=why))
    # A config whose flags resolve to another config's state measures that config, not its own knob.
    noop_configs = {}
    for p in pairs:
        if p["kind"] != "noop":
            continue
        a, b = p["a"], p["b"]
        base = next((n for n in (a, b) if cfgs[n].get("tier") == "default"), None)
        if base:
            other = b if base == a else a
            noop_configs[other] = base
            continue
        va, vb = bool(cfgs[a].get("verify")), bool(cfgs[b].get("verify"))
        if va != vb:
            noop_configs[a if vb else b] = b if vb else a
    groups = {}
    for n in live:
        groups.setdefault(sigs[n], []).append(n)
    groups = [g for g in groups.values() if len(g) > 1]
    return dict(pairs=pairs, noop_configs=noop_configs, groups=groups)


def comparison_status(off: str, on: str, pairs: dict) -> tuple[str, str]:
    """(verified | NOOP | UNVERIFIED, why) for one off -> on comparison."""
    for p in pairs["pairs"]:
        if {p["a"], p["b"]} == {off, on}:
            return ("UNVERIFIED" if p["kind"] == "unverified" else "NOOP"), p["why"]
    for side in (off, on):
        if side in pairs["noop_configs"]:
            return "NOOP", f"{side} resolves to the same engine state as {pairs['noop_configs'][side]}"
    for side in (off, on):
        if side in pairs.get("no_evidence", {}):
            return "NOOP", f"no behavioral evidence that {side}'s knob did anything ({pairs['no_evidence'][side]})"
    return "verified", ""


def capacity_limited(row) -> bool:
    return is_num(row.get("max_preemptions")) and float(row.get("max_preemptions")) > 0


def choose_reference(df, summary: dict) -> dict:
    """The largest grid workload on which every bf16 vLLM config ran without preemptions."""
    cfgs = {c["name"]: c for c in summary.get("configs", [])}
    facts = summary.get("server_facts", {})
    ok = df[(df["status"] == "ok") & df["kind"].isin(["grid", "reference"])]
    exempt, pool = {}, []
    for n, c in cfgs.items():
        f = facts.get(n, {})
        if c.get("engine") != "vllm" or f.get("status") != "ok" or is_quantized(c, f):
            continue
        if n in PREEMPTS_BY_DESIGN:
            exempt[n] = "preempts by design"
        elif is_spec(c, f):
            exempt[n] = "draft/speculation shrinks its KV pool"
        else:
            pool.append(n)
    sub = ok[ok["config"].isin(pool)]
    if not len(sub):
        return dict(label=summary.get("reference_label"), why="no bf16 vLLM configs measured; kept the configured one")
    g = sub.groupby("workload_label").agg(n=("config", "nunique"), inp=("input_len", "first"),
                                         out=("output_len", "first"), c=("concurrency", "first"),
                                         pre=("max_preemptions", lambda s: int((s.fillna(0) > 0).sum())))
    g["demand"] = g["c"] * (g["inp"] + g["out"])
    full = int(g["n"].max())
    elig = g[(g["n"] == full) & (g["pre"] == 0)]
    old = summary.get("reference_label")
    rin, rout, _ = summary.get("reference") or (None, None, None)
    if not len(elig):
        return dict(label=old, why=f"no grid workload is preemption-free across all {full} bf16 vLLM configs; "
                                   f"kept the configured reference {old}")
    elig = elig.assign(same_shape=(elig["inp"] == rin) & (elig["out"] == rout))
    best = elig.sort_values(["demand", "same_shape", "c", "out"], ascending=False).iloc[0]
    label = best.name
    kv = [facts[n]["kv_cache_tokens"] for n in pool if is_num(facts.get(n, {}).get("kv_cache_tokens"))]
    why = (f"largest grid workload (KV demand c x (in+out) = {int(best['demand']):,} tokens) on which all {full} "
           "bf16 vLLM configs ran with zero preemptions"
           + (f" (their KV pools: {int(min(kv)):,}-{int(max(kv)):,} tokens)" if kv else ""))
    if old and old != label and old in g.index:
        o = g.loc[old]
        why += (f". The configured reference `{old}` needs {int(o['demand']):,} KV tokens and preempted in "
                f"{int(o['pre'])} of {int(o['n'])} bf16 vLLM configs")
        q = ok[(ok["workload_label"] == old) & ok["config"].map(
            lambda n: n in cfgs and is_quantized(cfgs[n], facts.get(n, {})) and cfgs[n].get("engine") == "vllm")]
        if len(q):
            why += f" and in {int((q['max_preemptions'].fillna(0) > 0).sum())} of {len(q)} quantized ones"
    if exempt:
        why += ". Exempt: " + ", ".join(f"{n} ({w})" for n, w in exempt.items())
    wl = sub[sub["workload_label"] == label].iloc[0]
    return dict(label=label, workload=wl["workload"], shape=[int(wl["input_len"]), int(wl["output_len"]),
                                                             int(wl["concurrency"])], why=why)


def _counted_repeats(all_df):
    """results_all rows the aggregate counts: ok, and the retry rows only when they superseded the rest."""
    ok = all_df[all_df["status"] == "ok"]
    if "retry" not in ok.columns:
        return ok
    parts = []
    for _, g in ok.groupby(["config", "workload"], sort=False):
        rg = g[g["retry"].fillna(0).astype(float) > 0]
        parts.append(rg if len(rg) >= 2 else g)
    import pandas as pd
    return pd.concat(parts) if parts else ok


def cell_cv(all_df) -> dict:
    """(config, workload) -> {metric: coefficient of variation over counted repeats} (n >= 2 only)."""
    rep = _counted_repeats(all_df)
    out = {}
    for key, g in rep.groupby(["config", "workload"], sort=False):
        if len(g) < 2:
            continue
        d = {}
        for m in FLOOR_METRICS:
            if m in g.columns:
                s = g[m].dropna()
                if len(s) >= 2 and s.mean():
                    d[m] = float(s.std() / abs(s.mean()))
        out[key] = d
    return out


def _p(xs, q):
    xs = sorted(xs)
    if not xs:
        return float("nan")
    i = (len(xs) - 1) * q
    lo, hi = math.floor(i), math.ceil(i)
    return xs[lo] + (xs[hi] - xs[lo]) * (i - lo)


def noise_floors(df, all_df, summary: dict, pairs: dict, cvs: dict) -> dict:
    """Per metric: p90 of the repeat spread (non-spec cells) and of identical-config disagreement."""
    cfgs = {c["name"]: c for c in summary.get("configs", [])}
    facts = summary.get("server_facts", {})
    spec = {n for n, c in cfgs.items() if is_spec(c, facts.get(n, {}))}
    ok = df[df["status"] == "ok"].set_index(["config", "workload"])
    have = set(ok.index.get_level_values(0))
    same = [p for p in pairs["pairs"] if p["kind"] in ("noop", "duplicate") and p["a"] in have and p["b"] in have]
    out = {}
    for m in FLOOR_METRICS:
        rep = [d[m] for (c, _w), d in cvs.items() if m in d and c not in spec]
        dup = []
        for p in same:
            for wl in set(ok.loc[p["a"]].index) & set(ok.loc[p["b"]].index):
                ra, rb = ok.loc[(p["a"], wl)], ok.loc[(p["b"], wl)]
                if capacity_limited(ra) or capacity_limited(rb):
                    continue
                va, vb = ra.get(m), rb.get(m)
                if is_num(va) and is_num(vb) and va > 0 and vb > 0:
                    dup.append(math.exp(abs(math.log(va / vb))) - 1)
        rp, dp = _p(rep, 0.9), _p(dup, 0.9)
        meas = [x for x in (rp, dp) if is_num(x)]
        mfl = max(meas) if meas else UNMEASURED_FLOOR
        out[m] = dict(floor=max(mfl, FLOOR_MIN.get(m, 0.0)), measured_floor=mfl, floor_min=FLOOR_MIN.get(m, 0.0),
                      measured=bool(meas), repeat_p90=rp, repeat_n=len(rep), dup_p90=dp,
                      dup_max=max(dup) if dup else float("nan"), dup_n=len(dup), drift=float("nan"),
                      drift_widened=False)
    return out


def drift_analysis(df, summary: dict, floors: dict) -> dict:
    """Each drift probe against vllm_default's own cell at that workload; widens the floors."""
    probes = summary.get("drift") or []
    if not probes:
        return {}
    ok = df[(df["status"] == "ok") & (df["config"] == "vllm_default")].set_index("workload")
    out, worst = [], {}
    for p in probes:
        rec = dict(p)
        if p.get("workload") in ok.index:
            base = ok.loc[p["workload"]]
            for m in ("output_throughput", "median_ttft_ms", "median_tpot_ms", "median_e2el_ms"):
                v, b = p.get(m), base.get(m)
                if is_num(v) and is_num(b) and b > 0:
                    rec[f"{m}_ratio"] = v / b
                    worst[m] = max(worst.get(m, 0.0), abs(v / b - 1))
        out.append(rec)
    for m, d in worst.items():
        for fm in DRIFT_TO_FLOOR.get(m, []):
            f = floors.get(fm)
            if f is None:
                continue
            f["drift"] = d
            if d > f["floor"]:
                f["floor"], f["drift_widened"] = d, True
    return dict(probes=out, max_abs=worst)


def pt_optimized_rule(df, summary: dict, raw_dir: Path) -> dict:
    """Keep this card's torchao quant as pt_optimized only if it beats pt_compile at every measured
    closed-loop c>=2 point and passes the quality gate against pt_sdpa; else restrict it to c=1."""
    facts = summary.get("server_facts", {})
    f = facts.get("pt_optimized") or {}
    if f.get("status") != "ok":
        return {}
    ok = df[(df["status"] == "ok") & ~df["kind"].isin(list(OPEN_LOOP_KINDS))]
    a = ok[ok["config"] == "pt_optimized"].set_index("workload")
    b = ok[ok["config"] == "pt_compile"].set_index("workload")
    pts = []
    for wl in sorted(set(a.index) & set(b.index)):
        c = a.loc[wl, "concurrency"]
        if is_num(c) and c >= 2 and is_num(a.loc[wl, "output_throughput"]) and is_num(b.loc[wl, "output_throughput"]):
            pts.append(dict(workload=wl, label=a.loc[wl, "workload_label"], concurrency=int(c),
                            x_vs_pt_compile=a.loc[wl, "output_throughput"] / b.loc[wl, "output_throughput"]))
    from . import quality
    qc = quality.compare(raw_dir, "pt_optimized", base="pt_sdpa")
    q_ok = None if qc is None else not qc.get("flag")
    beats = bool(pts) and all(p["x_vs_pt_compile"] >= 1 for p in pts)
    keep = beats and q_ok is not False
    why = []
    if not pts and a.empty:
        why.append("pt_optimized failed on every workload (see its server log); nothing to judge")
    elif not pts:
        why.append("no c>=2 point measured for both pt_optimized and pt_compile")
    elif not beats:
        worst = min(pts, key=lambda p: p["x_vs_pt_compile"])
        why.append(f"slower than pt_compile at c>=2 (worst x{worst['x_vs_pt_compile']:.2f} at {worst['label']})")
    if q_ok is False:
        why.append(f"quality gate vs pt_sdpa: {qc['flag']}")
    elif q_ok is None:
        why.append("quality not measured")
    return dict(quant=f.get("quant_config") or f.get("quant"), points=pts, beats_pt_compile_c2plus=beats,
                quality_ok=q_ok, keep=keep, restrict_c1=not keep,
                why="; ".join(why) or "beats pt_compile at every c>=2 point and passes the quality gate")


def repeat_distribution(df) -> dict:
    ok = df[df["status"] == "ok"]
    vc = ok["n_repeats"].value_counts().sort_index()
    return {"cells": int(len(ok)), "counts": {int(k): int(v) for k, v in vc.items()}}


def build(run_dir: Path, df, summary: dict) -> dict:
    """Everything above, written to analysis.json."""
    import pandas as pd

    p = run_dir / "results_all.csv"
    all_df = pd.read_csv(p) if p.exists() else df
    pairs = config_pairs(summary)
    from .checklist import evidence
    ev = {}
    for n, f in summary.get("server_facts", {}).items():
        if isinstance(f, dict) and f.get("status") == "ok":
            ok_, txt = evidence(n, f, summary.get("server_facts", {}), all_df)
            if txt != "state only":
                ev[n] = [ok_, txt]
    pairs["no_evidence"] = {n: t for n, (ok_, t) in ev.items() if ok_ is False}
    cvs = cell_cv(all_df)
    floors = noise_floors(df, all_df, summary, pairs, cvs)
    a = dict(reference=choose_reference(df, summary), pairs=pairs, evidence=ev,
             floors=floors, drift=drift_analysis(df, summary, floors), repeats=repeat_distribution(df),
             configured_repeats=[summary.get("min_repeats"), summary.get("max_repeats")],
             pt_optimized_rule=pt_optimized_rule(df, summary, run_dir / "raw"),
             arch=summary.get("arch") or {})
    cfgs = {c["name"]: c for c in summary.get("configs", [])}
    facts = summary.get("server_facts", {})
    a["quantized"] = sorted(n for n, c in cfgs.items() if facts.get(n, {}).get("status") == "ok"
                            and is_quantized(c, facts.get(n, {})))
    a["spec"] = sorted(n for n, c in cfgs.items() if facts.get(n, {}).get("status") == "ok"
                       and is_spec(c, facts.get(n, {})))
    (run_dir / "analysis.json").write_text(json.dumps(a, indent=1, default=float))
    a["_cvs"] = cvs
    return a


def effect_label(sp: float, floor: float) -> str:
    if not is_num(sp) or sp <= 0:
        return ""
    if abs(math.log(sp)) <= math.log(1 + 2 * floor):
        return "no measurable effect"
    return "helps" if sp > 1 else "hurts"
