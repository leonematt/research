"""Aggregation and every CSV.

On disk the source of truth is raw/<config>__<workload>__r<repeat>.row.json: one file per
measured run, written by the vLLM runner and the PyTorch worker alike. Everything below is
rebuilt from those files, so a run can be resumed, retried or extended at any time.

CSV outputs (results/<run_id>/)
-------------------------------
results_all.csv      one row per measured run (every repeat, including failed ones)
results.csv          one row per (config, workload): median of the GOOD repeats, n_repeats, cv
results_long.csv     tidy/long: one row per (config, workload, metric) with every label you'd
                     filter or color by. The file to load into a plotting tool.
optimizations.csv    one row per (comparison, workload, metric): off/on values, delta %, speedup
                     (>1 = the optimization helps), noise and a significance flag
category_summary.csv one row per comparison: speedup at its focus workload + geomean over all
headline.csv         the anchors (PyTorch eager/optimized, vLLM minimal/default/optimized) per workload
ladder.csv           cumulative build-up steps per engine with each step's share of the total gain
kernel_breakdown.csv GPU time by kernel class per config (only with --profile)
anomalies.csv        what the anomaly walk found and what the retry did about it
analysis.json        reference workload, identical-state config pairs, noise floors (see attribution.py)
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Optional

from .taxonomy import CATEGORY_LABEL, CATEGORY_ORDER, COMPARE_METRICS, ENABLER_STEPS, METRICS, all_comparisons
from .util import is_num, durable_write, read_row

LONG_METRICS = list(METRICS)
# columns that identify a (config, workload) pair; everything else in a row is a measurement
ID_COLS = ["config", "engine", "tier", "categories", "knob", "model", "workload", "workload_label", "kind",
           "dataset", "input_len", "output_len", "prefix_len", "concurrency", "request_rate", "num_prompts",
           "gpu_count", "client"]


def base_row(cfg, wl, model: str, rep: int, gpu_count: int) -> dict:
    return dict(config=cfg.name, engine=cfg.engine, tier=cfg.tier, categories=";".join(cfg.categories),
                knob=cfg.knob, model=model, workload=wl.name, workload_label=wl.label, kind=wl.kind,
                dataset=wl.dataset, input_len=wl.input_len, output_len=wl.output_len, prefix_len=wl.prefix_len,
                concurrency=wl.concurrency, request_rate=wl.request_rate, num_prompts=wl.num_prompts,
                repeat=rep, gpu_count=gpu_count)


def write_row(raw_dir: Path, row: dict) -> None:
    name = f"{row['config']}__{row['workload']}__r{int(row.get('repeat') or 0)}.row.json"
    durable_write(raw_dir / name, json.dumps(row, default=float))


def load_rows(run_dir: Path) -> list[dict]:
    rows = []
    for f in sorted((run_dir / "raw").glob("*.row.json")):
        try:
            r = read_row(f)
            if r is not None:
                rows.append(r)
        except Exception:  # noqa: BLE001
            pass
    return rows


def _status(r: dict) -> str:
    if r.get("skipped"):
        return "skipped"          # past this config's limit on this shape (see sweep.py)
    if not r.get("bench_rc") and is_num(r.get("output_throughput")):
        return "ok"
    err = str(r.get("bench_error") or "")
    return "oom" if err.startswith("OOM") else "failed"


def aggregate(run_dir: Path) -> None:
    """results_all.csv (every run) and results.csv (median of the good repeats per pair)."""
    import pandas as pd

    rows = load_rows(run_dir)
    if not rows:
        return
    for r in rows:
        r["status"] = _status(r)
        g = r.get("gpu_count") or 1
        if is_num(r.get("output_throughput")):
            r["output_throughput_per_gpu"] = r["output_throughput"] / g
    all_df = pd.DataFrame(rows)
    all_df.to_csv(run_dir / "results_all.csv", index=False)
    all_df = all_df.copy()

    key = ["config", "workload"]
    out = []
    # Session round of each row: 0 = the sweep, k = retry round k (older runs only marked retry=1).
    rnd = all_df["retry_round"] if "retry_round" in all_df.columns else pd.Series(float("nan"), index=all_df.index)
    retry = all_df["retry"] if "retry" in all_df.columns else pd.Series(0.0, index=all_df.index)
    all_df["_round"] = rnd.fillna(retry.fillna(0).astype(float).clip(upper=1)).astype(int)
    for (_cfg, _wl), g in all_df.groupby(key, sort=False):
        # A cell is built from ONE session round, never a mix: the latest round that produced >= 2
        # good repeats (a retry runs because the earlier data was suspect, and re-measures the
        # comparison's paired base in the same round), else the sweep. Older rows stay in
        # results_all.csv / raw/ for the audit trail.
        rounds = sorted(g["_round"].unique(), reverse=True)
        n_ok = {r_: int(((g["_round"] == r_) & (g["status"] == "ok")).sum()) for r_ in rounds}
        chosen = int(next((r_ for r_ in rounds if n_ok[r_] >= 2 or r_ == 0), None)
                     if any(n_ok[r_] >= 2 or r_ == 0 for r_ in rounds)
                     else next((r_ for r_ in rounds if n_ok[r_]), rounds[0]))
        superseded = int((g["_round"] != chosen).sum())
        g = g[g["_round"] == chosen]
        ok = g[g["status"] == "ok"]
        src = ok if len(ok) else g
        rec = {}
        for c in g.columns:
            if c in key:
                continue
            col = src[c]
            if pd.api.types.is_numeric_dtype(col) and c not in ("repeat",):
                rec[c] = col.median() if col.notna().any() else float("nan")
            else:
                nn = col.dropna()
                rec[c] = nn.iloc[-1] if len(nn) else None
        rec["config"], rec["workload"] = _cfg, _wl
        rec["n_repeats"] = int(len(ok))
        rec["n_failed"] = int(len(g) - len(ok))
        rec["status"] = "ok" if len(ok) else src["status"].iloc[-1]
        thr = ok["output_throughput"].dropna() if "output_throughput" in ok else []
        rec["cv_output_throughput"] = float(thr.std() / thr.mean()) if len(thr) >= 2 and thr.mean() else float("nan")
        rec["retried"] = int(bool(g.get("retry", pd.Series(dtype=float)).fillna(0).astype(float).sum()))
        rec["superseded_repeats"] = superseded
        rec["session_round"] = chosen
        sess = g["session_id"].dropna().unique() if "session_id" in g else []
        rec["session_id"] = ";".join(map(str, sess)) if len(sess) else None
        rec["n_sessions"] = len(sess)
        if "prompt_hash" in g:
            ph = g["prompt_hash"].dropna().unique()
            rec["prompt_hash"] = ";".join(map(str, ph)) if len(ph) else None
        # the median hides a single preempted repeat; the anomaly walk needs the worst one
        pre = ok["preemptions"].dropna() if "preemptions" in ok else []
        rec["max_preemptions"] = float(pre.max()) if len(pre) else float("nan")
        out.append(rec)
    agg = pd.DataFrame(out).drop(columns=["_round"], errors="ignore")
    front = [c for c in ["config", "workload", "status", "n_repeats", "n_failed", "cv_output_throughput"] if c in agg]
    agg = agg[front + [c for c in agg.columns if c not in front]]
    agg.to_csv(run_dir / "results.csv", index=False)


# ----------------------------------------------------------------------------
# derived CSVs
# ----------------------------------------------------------------------------

def _summary(run_dir: Path) -> dict:
    return json.loads((run_dir / "summary.json").read_text())


def _run_labels(summary: dict) -> dict:
    env = summary.get("environment", {})
    hwd = env.get("hardware", {})
    gpus = hwd.get("gpus") or [{}]
    return dict(run_id=summary.get("run_id"), hardware=hwd.get("describe"), gpu_name=gpus[0].get("name"),
                gpus_visible=len(hwd.get("gpus") or []), vllm_version=env.get("vllm"), torch_version=env.get("torch"),
                base_model=summary.get("model"), base_tp=summary.get("tp"), grid=summary.get("grid"))


def write_long(run_dir: Path, df, summary: dict) -> None:
    import pandas as pd

    labels = _run_labels(summary)
    facts = summary.get("server_facts", {})
    id_cols = [c for c in ID_COLS if c in df.columns] + [c for c in ("status", "n_repeats", "cv_output_throughput",
                                                                    "retried") if c in df.columns]
    metrics = [m for m in LONG_METRICS if m in df.columns]
    long = df.melt(id_vars=id_cols, value_vars=metrics, var_name="metric", value_name="value")
    long = long[long["value"].notna()]
    long["metric_label"] = long["metric"].map(lambda m: METRICS[m][0])
    long["unit"] = long["metric"].map(lambda m: METRICS[m][2])
    long["higher_is_better"] = long["metric"].map(lambda m: METRICS[m][1])
    # engine-level facts that are per config, not per workload
    extra = []
    for name, f in facts.items():
        for k, unit in (("kv_cache_tokens", "tokens"), ("startup_s", "s"), ("compile_s", "s"),
                        ("cudagraph_capture_s", "s"), ("gpu_busy_pct", "%"), ("weights_gib", "GiB")):
            if is_num(f.get(k)):
                extra.append(dict(config=name, workload="(server)", metric=k, value=float(f[k]), unit=unit,
                                  metric_label=k.replace("_", " "), higher_is_better=k in ("kv_cache_tokens",)))
    if extra:
        meta = df.drop_duplicates("config").set_index("config")
        ex = pd.DataFrame(extra)
        for c in ("engine", "tier", "categories", "knob", "model", "gpu_count"):
            if c in meta.columns:
                ex[c] = ex["config"].map(meta[c])
        long = pd.concat([long, ex], ignore_index=True)
    for k, v in reversed(list(labels.items())):
        long.insert(0, k, v)
    long["category_labels"] = long["categories"].fillna("").map(
        lambda s: ";".join(CATEGORY_LABEL.get(c, c) for c in str(s).split(";") if c))
    long.to_csv(run_dir / "results_long.csv", index=False)


def _better(metric: str) -> bool:
    return METRICS.get(metric, ("", True, ""))[1]


def _speedup(metric: str, off: float, on: float) -> float:
    if not (is_num(off) and is_num(on)) or off <= 0 or on <= 0:
        return float("nan")
    return on / off if _better(metric) else off / on


def _category_focus(category: str, engine: str) -> str:
    """The workload kind a category's ablations are judged on, when they all agree (else '')."""
    from .taxonomy import COMPARISONS
    fs = {c.focus for c in COMPARISONS if c.category == category and c.engine == engine and c.method == "ablation"}
    return fs.pop() if len(fs) == 1 else ""


def _ladder_comparisons(ladders: dict, names: set[str], known: set[tuple[str, str]] = frozenset()) -> list[dict]:
    out = []
    seen = set(known)
    for lname, steps in ladders.items():
        present = [s for s in steps if s["config"] in names]
        for prev, cur in zip(present, present[1:]):
            if (prev["config"], cur["config"]) in seen:      # already an ablation / another ladder
                continue
            if cur["config"] in ENABLER_STEPS:                 # not an optimization on its own
                continue
            seen.add((prev["config"], cur["config"]))
            eng = lname.split("_")[0]
            out.append(dict(category=cur["category"] or "end_to_end", engine=eng, off=prev["config"],
                            on=cur["config"], what=cur["added"], method="ladder",
                            focus=_category_focus(cur["category"], eng), confounded_with="", note=f"ladder {lname}"))
    return out


def ladders_split(summary: dict, names: set) -> dict:
    """The ladders with every step that also switched the attention backend split in two: the
    previous config pinned to the new backend (its twin, "+ <backend>"), then the knob itself."""
    twins = {(t["off"], t["on"]): t for t in summary.get("backend_twins") or [] if t.get("twin") in names}
    out = {}
    for lname, steps in (summary.get("ladders") or {}).items():
        present = [s for s in steps if s["config"] in names]
        new = []
        for i, s in enumerate(present):
            t = twins.get((present[i - 1]["config"], s["config"])) if i else None
            if t:
                new.append(dict(config=t["twin"], added=f"+ {t['backend']} attention backend (forced by the next step)",
                                category="model_kernels", backend_step=True))
                new.append(dict(s, added=f"{s['added']} (same {t['backend']} backend)"))
            else:
                new.append(s)
        out[lname] = new
    return out


def backend_split_comparisons(summary: dict, comps: list[dict], names: set) -> tuple[list[dict], dict]:
    """For each comparison whose sides resolved to different attention backends: the backend
    change (off -> off pinned to the new backend) and the knob on that same backend (twin -> on).
    Returns (new comparisons, {(off, on): note for the original})."""
    new, notes = [], {}
    for t in summary.get("backend_twins") or []:
        if t.get("twin") not in names:
            continue
        orig = next((c for c in comps if c["off"] == t["off"] and c["on"] == t["on"]), None)
        if orig is None:
            continue
        bo = str((summary.get("server_facts", {}).get(t["off"]) or {}).get("attention_backend") or "?")
        notes[(t["off"], t["on"])] = (f"attention backend switched ({bo} -> {t['backend']}): attributed as "
                                      f"{t['off']} -> {t['twin']} (backend) + {t['twin']} -> {t['on']} (knob)")
        new.append(dict(orig, category="model_kernels", on=t["twin"], method="backend",
                        what=f"attention backend {bo} -> {t['backend']} (what {t['on']} switches to)",
                        focus="", confounded_with="", note=f"backend half of {t['off']} -> {t['on']}"))
        new.append(dict(orig, off=t["twin"], what=f"{orig['what']} (same {t['backend']} backend)",
                        note=f"knob half of {t['off']} -> {t['on']}"))
    return new, notes


def capacity_differs(summary: dict, off: str, on: str) -> str:
    """'' when both sides ran on the same KV pool; otherwise why not. A run with a fixed pool
    (summary.kv_pool_tokens) gives every config that pool unless it couldn't hold it."""
    f = summary.get("server_facts", {})
    k = [_facts_num(summary, c, "kv_cache_tokens") for c in (off, on)]
    modes = [(f.get(c) or {}).get("kv_pool") for c in (off, on)]
    if summary.get("kv_pool_tokens"):
        bad = [c for c, m in zip((off, on), modes) if m is not None and m != "fixed"]
        if bad:
            return "capacity differs (" + ", ".join(f"{c}: {(f.get(c) or {}).get('kv_pool')}" for c in bad) + ")"
        return ""
    if all(is_num(x) for x in k) and min(k) > 0 and max(k) / min(k) > 1.02:
        return f"capacity differs (KV {int(k[0]):,} vs {int(k[1]):,} tokens)"
    return ""


def _facts_num(summary: dict, cfg: str, key: str) -> float:
    v = summary.get("server_facts", {}).get(cfg, {}).get(key)
    return float(v) if is_num(v) else float("nan")


def write_optimizations(run_dir: Path, df, summary: dict, an: dict) -> None:
    import pandas as pd

    from .attribution import (OPEN_LOOP_KINDS, PREEMPTS_BY_DESIGN, THROUGHPUT_METRICS, capacity_limited,
                              comparison_status, effect_label)

    labels = _run_labels(summary)
    ok = df[df["status"] == "ok"].set_index(["config", "workload"])
    names = sorted(set(df["config"]))
    comps = [c.__dict__ for c in all_comparisons(names, int(summary.get("tp") or 1))]
    rule = an.get("pt_optimized_rule") or {}
    if rule.get("restrict_c1") and "pt_compile" in names:
        # pt_optimized only runs (counts) at c=1 on this card: pt_compile is the static-path anchor at c>1
        why = "pt_optimized restricted to c=1 on this card: " + str(rule.get("why"))
        comps += [dict(category="end_to_end", engine="pytorch", off="pt_eager", on="pt_compile",
                       what="PyTorch eager -> optimized static path at c>1 (pt_compile)", method="engine", focus="",
                       confounded_with="", note=why),
                  dict(category="end_to_end", engine="cross", off="pt_compile", on="vllm_optimized",
                       what="optimized PyTorch static path at c>1 (pt_compile) -> optimized vLLM", method="engine",
                       focus="", confounded_with="", note=why)]
    lad_all = summary.get("ladders", {})
    comps += _ladder_comparisons(ladders_split(summary, set(names)) if lad_all else {}, set(names),
                                 {(c["off"], c["on"]) for c in comps})
    split, split_notes = backend_split_comparisons(summary, comps, set(names))
    comps += split
    spec = set(an["spec"])
    floors, cvs = an["floors"], an["_cvs"]
    rows = []
    for cmp_ in comps:
        try:
            a = ok.xs(cmp_["off"], level="config")
            b = ok.xs(cmp_["on"], level="config")
        except KeyError:
            continue
        status, why = comparison_status(cmp_["off"], cmp_["on"], an["pairs"])
        is_spec_cmp = (cmp_["off"] in spec) != (cmp_["on"] in spec)
        focus = cmp_["focus"] or ("text" if is_spec_cmp else "")
        # a comparison that exists to measure KV pressure keeps its preempting cells (still flagged)
        pressure = bool({cmp_["off"], cmp_["on"]} & PREEMPTS_BY_DESIGN)
        cap_differs = capacity_differs(summary, cmp_["off"], cmp_["on"])
        if cap_differs:
            why = (why + "; " if why else "") + cap_differs
        switched = split_notes.get((cmp_["off"], cmp_["on"]))
        if switched:
            why = (why + "; " if why else "") + switched
        for wl in [w for w in b.index if w in a.index]:
            ra, rb = a.loc[wl], b.loc[wl]
            cap = capacity_limited(ra) or capacity_limited(rb)
            paired = int(ra.get("session_round") or 0) == int(rb.get("session_round") or 0)
            representative = not (is_spec_cmp and rb.get("dataset") != "text")
            open_loop = rb.get("kind") in OPEN_LOOP_KINDS
            for m in COMPARE_METRICS:
                if m not in ok.columns:
                    continue
                vo, vn = ra.get(m), rb.get(m)
                if not (is_num(vo) and is_num(vn)):
                    continue
                sp = _speedup(m, vo, vn)
                fl = floors.get(m, {}).get("floor", 0.05)
                cell = [cvs.get((cmp_[k], wl), {}).get(m) for k in ("off", "on")]
                noise = max([fl] + [x for x in cell if is_num(x)])
                eff = effect_label(sp, noise)
                ttft_bad = m in TTFT_METRICS and (_inflight_unverified(ra, cmp_["off"]) or
                                                  _inflight_unverified(rb, cmp_["on"]))
                rows.append(dict(**labels, category=cmp_["category"],
                                 category_label=CATEGORY_LABEL.get(cmp_["category"], cmp_["category"]),
                                 engine=cmp_["engine"], method=cmp_["method"], comparison=f"{cmp_['off']} -> {cmp_['on']}",
                                 what=cmp_["what"], config_off=cmp_["off"], config_on=cmp_["on"], workload=wl,
                                 workload_label=rb.get("workload_label"), kind=rb.get("kind"), dataset=rb.get("dataset"),
                                 input_len=rb.get("input_len"), output_len=rb.get("output_len"),
                                 concurrency=rb.get("concurrency"), request_rate=rb.get("request_rate"),
                                 is_focus=bool(focus) and rb.get("kind") == focus, focus_kind=focus,
                                 metric=m, metric_label=METRICS[m][0], unit=METRICS[m][2],
                                 higher_is_better=_better(m), value_off=vo, value_on=vn,
                                 delta_pct=(vn - vo) / vo * 100 if vo else float("nan"),
                                 speedup_x=sp, improves=bool(sp > 1) if is_num(sp) else None,
                                 noise_floor_pct=noise * 100, significant=eff in ("helps", "hurts"), effect=eff,
                                 kv_cache_tokens_off=_facts_num(summary, cmp_["off"], "kv_cache_tokens"),
                                 kv_cache_tokens_on=_facts_num(summary, cmp_["on"], "kv_cache_tokens"),
                                 max_preemptions_off=ra.get("max_preemptions"), max_preemptions_on=rb.get("max_preemptions"),
                                 capacity_limited=cap, representative=representative,
                                 open_loop=open_loop, open_loop_throughput=open_loop and m in THROUGHPUT_METRICS,
                                 kv_pressure_comparison=pressure, capacity_differs=bool(cap_differs),
                                 paired_sessions=paired,
                                 verification=status, verification_note=why,
                                 backend_switch=bool(switched) and cmp_["method"] != "engine",
                                 ttft_inflight_unverified=ttft_bad,
                                 attributable=(not cap or pressure) and representative and status != "NOOP" and paired
                                 and not (open_loop and m in THROUGHPUT_METRICS) and not ttft_bad
                                 # a switch is attributed through its same-backend halves (end-to-end
                                 # composites keep it: the backend change is part of what they deliver)
                                 and not (switched and cmp_["method"] != "engine"),
                                 confounded_with=cmp_["confounded_with"], note=cmp_["note"]))
    out = pd.DataFrame(rows)
    out.to_csv(run_dir / "optimizations.csv", index=False)
    write_category_summary(run_dir, out, summary, an)


TTFT_METRICS = {"median_ttft_ms", "p99_ttft_ms", "median_e2el_ms"}


def _inflight_unverified(r, cfg: str) -> bool:
    """A closed-loop PyTorch continuous-batching cell whose client may have had more than C
    requests in flight (harnesses before the closed-loop client queued them all up front): its
    TTFT includes queueing, so it can't be compared. Fails or lacks the in-flight check."""
    if not (cfg.startswith("pt_cb") or cfg.startswith("pt_serve")) or r.get("kind") in ("rate",):
        return False
    mi, c, lr = r.get("max_inflight"), r.get("concurrency"), r.get("littles_ratio")
    if is_num(mi):
        return (is_num(c) and mi > c) or (is_num(lr) and lr > 1.05)
    return True


def _geomean(xs) -> float:
    xs = [x for x in xs if is_num(x) and x > 0]
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else float("nan")


def write_category_summary(run_dir: Path, opt, summary: dict, an: dict) -> None:
    """One row per comparison. Every speedup here comes from attributable cells only: no
    preemptions on either side, not a NOOP pair, spec decoding on real text, and no output
    throughput from open-loop rate workloads (below saturation it's just the offered load)."""
    import pandas as pd

    from .attribution import effect_label

    if opt is None or not len(opt):
        pd.DataFrame().to_csv(run_dir / "category_summary.csv", index=False)
        return
    ref_label = an["reference"]["label"]
    floors = an["floors"]
    rows = []
    for (cat, comparison, method), g in opt.groupby(["category", "comparison", "method"], sort=False):
        first = g.iloc[0]
        att = g[g["attributable"]]
        focus_kind = first["focus_kind"] if isinstance(first["focus_kind"], str) else ""

        def gm(metric, sub_labels, src=att):
            return _geomean(src[(src["metric"] == metric) & (src["workload_label"].isin(sub_labels))]["speedup_x"])

        thr_all = g[(g["metric"] == "output_throughput") & ~g["open_loop"]]
        thr = thr_all[thr_all["attributable"]]
        why_no_focus = ""
        if focus_kind == "rate":
            cells = g[(g["metric"] == "request_goodput") & g["is_focus"]]
        elif thr_all["is_focus"].any():
            cells = thr_all[thr_all["is_focus"]]
        else:
            cells = thr_all[thr_all["workload_label"] == ref_label]
            if focus_kind:
                why_no_focus = f"{focus_kind} not measured for both; "
            if not len(cells):     # e.g. PyTorch static batching OOMs at the reference
                cells = thr_all
                why_no_focus += "reference not measured for both: geomean over all attributable workloads"
            elif focus_kind:
                why_no_focus += "at the reference"
        focus_labels = list(cells[cells["attributable"]]["workload_label"])
        if len(cells) and not focus_labels:
            why_no_focus = ("focus cells capacity-limited" if cells["capacity_limited"].all()
                            else "focus cells not representative" if not cells["representative"].any()
                            else "focus cells not attributable")
        elif not len(cells):
            why_no_focus = "focus workload not measured"
        if first["kv_pressure_comparison"] and g["capacity_limited"].any():
            why_no_focus = (why_no_focus + "; " if why_no_focus else "") + \
                "capacity-limited cells kept: this comparison exists to measure KV pressure"
        main_metric = "request_goodput" if focus_kind == "rate" else "output_throughput"
        x_focus = gm(main_metric, focus_labels)
        noop = first["verification"] == "NOOP"
        fc = cells if len(cells) else thr_all.iloc[0:0]
        r = dict(category=cat, category_label=CATEGORY_LABEL.get(cat, cat), engine=first["engine"],
                 method=method, comparison=comparison, what=first["what"],
                 verification=first["verification"], verification_note=first["verification_note"],
                 focus_kind=focus_kind or "reference",
                 focus_workloads=";".join(focus_labels[:4]) + ("…" if len(focus_labels) > 4 else ""),
                 focus_note=why_no_focus,
                 throughput_x_focus=float("nan") if focus_kind == "rate" else x_focus,
                 goodput_x_focus=x_focus if focus_kind == "rate" else float("nan"),
                 effect_focus=effect_label(x_focus, floors.get(main_metric, {}).get("floor", 0.05)),
                 ttft_x_focus=gm("median_ttft_ms", focus_labels), tpot_x_focus=gm("median_tpot_ms", focus_labels),
                 e2e_x_focus=gm("median_e2el_ms", focus_labels),
                 p99_ttft_x_focus=gm("p99_ttft_ms", focus_labels), p99_tpot_x_focus=gm("p99_tpot_ms", focus_labels),
                 throughput_x_geomean_all=_geomean(thr["speedup_x"]),
                 throughput_x_min=thr["speedup_x"].min() if len(thr) else float("nan"),
                 throughput_x_max=thr["speedup_x"].max() if len(thr) else float("nan"),
                 significant_share=float(thr["significant"].mean()) if len(thr) else float("nan"),
                 n_workloads=int(thr["workload"].nunique()),
                 n_capacity_limited=int(thr_all[thr_all["capacity_limited"] & ~thr_all["attributable"]
                                                & thr_all["representative"]]["workload"].nunique()),
                 n_not_representative=int(thr_all[~thr_all["representative"]]["workload"].nunique()),
                 capacity_limited_x_geomean=_geomean(thr_all[thr_all["capacity_limited"] & ~thr_all["attributable"]
                                                             & thr_all["representative"]]["speedup_x"]),
                 kv_cache_tokens_off=first["kv_cache_tokens_off"], kv_cache_tokens_on=first["kv_cache_tokens_on"],
                 max_preemptions_off_focus=fc["max_preemptions_off"].max() if len(fc) else float("nan"),
                 max_preemptions_on_focus=fc["max_preemptions_on"].max() if len(fc) else float("nan"),
                 noise_floor_pct=floors.get(main_metric, {}).get("floor", float("nan")) * 100,
                 confounded_with=first["confounded_with"], note=first["note"])
        if noop:      # identical engine state: nothing to attribute
            for k in ("throughput_x_focus", "goodput_x_focus", "ttft_x_focus", "tpot_x_focus", "e2e_x_focus",
                      "p99_ttft_x_focus", "p99_tpot_x_focus", "throughput_x_geomean_all"):
                r[k] = float("nan")
            r["effect_focus"] = "NOOP"
        rows.append(r)
    out = pd.DataFrame(rows)
    _combine_duplicates(out, an)
    order = {c: i for i, c in enumerate(CATEGORY_ORDER)}
    m_order = {"ablation": 0, "ladder": 1, "variant": 2, "engine": 3}
    out["_o"] = out["category"].map(lambda c: order.get(c, 99)) * 10 + out["method"].map(lambda m: m_order.get(m, 9))
    out.sort_values("_o", kind="stable").drop(columns="_o").to_csv(run_dir / "category_summary.csv", index=False)


def _combine_duplicates(out, an: dict) -> None:
    """Comparisons that measure the same engine-state change (each side identical to the other
    comparison's side: duplicate definitions or NOOP-equal configs) get one combined verdict:
    the geomean of their focus speedups, judged against the floor, and the range."""
    from .attribution import effect_label

    parent: dict = {}

    def canon(x):
        while parent.get(x, x) != x:
            x = parent[x]
        return x
    for p in (an.get("pairs") or {}).get("pairs", []):
        if p["kind"] in ("duplicate", "noop"):
            parent[canon(p["a"])] = canon(p["b"])
    out["duplicate_group"] = ""
    out["combined_x_focus"] = float("nan")
    out["combined_effect"] = ""
    out["combined_range"] = ""
    if not len(out):
        return
    keys = [f"{canon(c.split(' -> ')[0])} -> {canon(c.split(' -> ')[1])}" if " -> " in c else c
            for c in out["comparison"]]
    out["_k"] = keys
    floor = ((an.get("floors") or {}).get("output_throughput") or {}).get("floor", 0.05)
    for k, g in out.groupby("_k"):
        if g["comparison"].nunique() < 2 or (g["effect_focus"] == "NOOP").all():
            continue
        xs = [x for x in g["throughput_x_focus"] if is_num(x)]
        if len(xs) < 2:
            continue
        gx = _geomean(xs)
        out.loc[g.index, "duplicate_group"] = " = ".join(sorted(g["comparison"].unique()))
        out.loc[g.index, "combined_x_focus"] = gx
        out.loc[g.index, "combined_effect"] = effect_label(gx, floor)
        out.loc[g.index, "combined_range"] = f"x{min(xs):.2f}..x{max(xs):.2f}"
    out.drop(columns="_k", inplace=True)


HEADLINE_ANCHORS = ["pt_eager", "pt_optimized", "pt_serve_optimized", "pytorch_best",
                    "vllm_minimal", "vllm_default", "vllm_optimized", "vllm_optimized_spec", "vllm_best"]


def write_headline(run_dir: Path, df, summary: dict, an: dict) -> None:
    import pandas as pd

    labels = _run_labels(summary)
    ok = df[df["status"] == "ok"]
    spec = set(an["spec"])
    rows = []
    for wl, g in ok.groupby("workload", sort=False):
        g = g.set_index("config")
        text = "dataset" in g.columns and (g["dataset"] == "text").all()
        picks = {}
        for name in HEADLINE_ANCHORS:
            if name in g.index and (text or name not in spec):
                picks[name] = name
        if ("pt_optimized" not in picks and (an.get("pt_optimized_rule") or {}).get("restrict_c1")
                and "pt_compile" in g.index):
            picks["pt_optimized"] = "pt_compile"      # the static-path optimized anchor at c>1 on this card
        for eng, label in (("pytorch", "pytorch_best"), ("vllm", "vllm_best")):
            # speculative decoding on random prompts isn't representative: never the "best" there
            sub = g[(g["engine"] == eng) & (text | ~g.index.isin(spec))]["output_throughput"].dropna()
            if len(sub):
                picks[label] = sub.idxmax()
        eager = g.loc["pt_eager", "output_throughput"] if "pt_eager" in g.index else float("nan")
        vdef = g.loc["vllm_default", "output_throughput"] if "vllm_default" in g.index else float("nan")
        for anchor in HEADLINE_ANCHORS:
            if anchor not in picks:
                continue
            r = g.loc[picks[anchor]]
            thr = r.get("output_throughput")
            rows.append(dict(**labels, workload=wl, workload_label=r.get("workload_label"), kind=r.get("kind"),
                             input_len=r.get("input_len"), output_len=r.get("output_len"),
                             concurrency=r.get("concurrency"), request_rate=r.get("request_rate"),
                             anchor=anchor, config=picks[anchor], engine=r.get("engine"),
                             output_throughput=thr, output_throughput_per_gpu=r.get("output_throughput_per_gpu"),
                             request_throughput=r.get("request_throughput"),
                             median_ttft_ms=r.get("median_ttft_ms"), p99_ttft_ms=r.get("p99_ttft_ms"),
                             median_tpot_ms=r.get("median_tpot_ms"), median_e2el_ms=r.get("median_e2el_ms"),
                             peak_mem_gib=r.get("peak_mem_gib"), max_preemptions=r.get("max_preemptions"),
                             kv_cache_tokens=_facts_num(summary, picks[anchor], "kv_cache_tokens"),
                             x_vs_pt_eager=thr / eager if is_num(eager) and eager and is_num(thr) else float("nan"),
                             x_vs_vllm_default=thr / vdef if is_num(vdef) and vdef and is_num(thr) else float("nan")))
    pd.DataFrame(rows).to_csv(run_dir / "headline.csv", index=False)


def write_ladder(run_dir: Path, df, summary: dict, an: dict) -> None:
    """Waterfall rows. `step_x` / `share_of_total_gain` are attribution numbers, so they are left
    empty where the step or the one before it preempted (capacity-limited; `step_x_raw` keeps the
    ratio); `share` only exists where no step of the ladder preempted. Speculative steps are left
    out of the waterfall on random prompts (not representative)."""
    import pandas as pd

    from .attribution import OPEN_LOOP_KINDS, capacity_limited

    labels = _run_labels(summary)
    ok = df[df["status"] == "ok"].set_index(["config", "workload"])
    spec = set(an["spec"])
    ref_label = an["reference"]["label"]
    rows = []
    have = set(ok.index.get_level_values(0))
    fl_thr = ((an.get("floors") or {}).get("output_throughput") or {}).get("floor", 0.05)
    for lname, steps in ladders_split(summary, have).items():
        present = [s for s in steps if s["config"] in have]
        if len(present) < 2:
            continue
        eng = lname.split("_")[0]
        wls = set().union(*(set(ok.xs(s["config"], level="config").index) for s in present))
        for wl in sorted(wls):
            base = next(ok.loc[(s["config"], wl)] for s in present if (s["config"], wl) in ok.index)
            text = base.get("dataset") == "text"
            # speculative steps are not part of the waterfall on random prompts
            in_ladder = [text or s["config"] not in spec for s in present]
            cells = [ok.loc[(s["config"], wl)] if inl and (s["config"], wl) in ok.index else None
                     for s, inl in zip(present, in_ladder)]
            caps = [c is not None and capacity_limited(c) for c in cells]
            complete = all(c is not None for c, inl in zip(cells, in_ladder) if inl)
            ladder_clean = complete and not any(caps)
            for m in ("output_throughput", "median_ttft_ms", "median_tpot_ms", "median_e2el_ms"):
                vals = [c.get(m) if c is not None else float("nan") for c in cells]
                start = next((v for v in vals if is_num(v)), float("nan"))
                end = next((v for v in reversed(vals) if is_num(v)), float("nan"))
                total = _speedup(m, start, end)
                # shares only describe a waterfall that goes one way: suppressed when the ladder ends
                # below where it started, or when a step (beyond the noise floor) goes against the total
                steps_x = [_speedup(m, x, y) for x, y in zip(vals, vals[1:]) if is_num(x) and is_num(y)]
                tol = math.log(1 + fl_thr)
                share_note = ""
                if not (is_num(total) and total >= 1):
                    share_note = "shares suppressed: the ladder ends below its start"
                elif any(is_num(s_) and s_ > 0 and math.log(s_) < -tol for s_ in steps_x):
                    share_note = "shares suppressed: steps change sign"
                prev, prev_cap = float("nan"), False
                for i, (s, v, cap) in enumerate(zip(present, vals, caps)):
                    if not is_num(v):
                        prev, prev_cap = float("nan"), False
                        continue
                    # a step is only measured against the step right before it, never across a gap
                    raw = 1.0 if i == 0 else _speedup(m, prev, v)
                    step_cap = cap or prev_cap
                    blocked = step_cap or (base.get("kind") in OPEN_LOOP_KINDS and m == "output_throughput")
                    share = (math.log(raw) / math.log(total) if ladder_clean and not blocked and is_num(total)
                             and abs(math.log(total)) > 1e-9 and is_num(raw) and not share_note else float("nan"))
                    r0 = cells[i]
                    fk = _category_focus(s["category"], eng)
                    rows.append(dict(**labels, ladder=lname, step=i, config=s["config"], added=s["added"],
                                     category=s["category"], category_label=CATEGORY_LABEL.get(s["category"], ""),
                                     workload=wl, workload_label=r0.get("workload_label"), kind=r0.get("kind"),
                                     dataset=r0.get("dataset"), concurrency=r0.get("concurrency"), metric=m,
                                     metric_label=METRICS[m][0], value=v,
                                     step_x=float("nan") if blocked else raw, step_x_raw=raw,
                                     cumulative_x=_speedup(m, start, v), share_of_total_gain=share,
                                     share_note=share_note, backend_step=bool(s.get("backend_step")),
                                     capacity_limited=step_cap, max_preemptions=r0.get("max_preemptions"),
                                     kv_cache_tokens=_facts_num(summary, s["config"], "kv_cache_tokens"),
                                     focus_kind=fk or "reference",
                                     is_focus=(r0.get("kind") == fk) if fk else (r0.get("workload_label") == ref_label)))
                    prev, prev_cap = v, cap
    pd.DataFrame(rows).to_csv(run_dir / "ladder.csv", index=False)


def write_kernel_breakdown(run_dir: Path, summary: dict) -> None:
    import pandas as pd

    rows = []
    labels = _run_labels(summary)
    cfg_meta = {c["name"]: c for c in summary.get("configs", [])}
    for f in sorted((run_dir / "raw").glob("*__profile.json")):
        bd = json.loads(f.read_text())
        c = cfg_meta.get(bd.get("config"), {})
        for cls, d in bd.get("classes", {}).items():
            rows.append(dict(**labels, config=bd.get("config"), engine=bd.get("engine"), tier=c.get("tier"),
                             categories=";".join(c.get("categories", [])), workload=bd.get("workload"),
                             kernel_class=cls, gpu_ms=d["ms"], pct_of_gpu_time=d["pct"], n_kernels=d["n"],
                             top_kernel=d.get("top", ""), gpu_busy_pct=bd.get("gpu_busy_pct"),
                             window_ms=bd.get("window_ms"), device=bd.get("device")))
    if rows:
        pd.DataFrame(rows).to_csv(run_dir / "kernel_breakdown.csv", index=False)


# PyTorch vs vLLM x not optimized vs optimized. Fixed anchors per side, except the two "best"
# sides, which pick the fastest config of a declared set at each operating point:
#   pytorch_optimized  the better of the two optimized PyTorch paths (static FP8 / CB bf16)
#   pytorch_bf16_best  the fastest bf16 PyTorch config (no quantization, no speculation): the fair
#                      opponent for vllm_default, which is bf16 too
# vllm_optimized is always `vllm_optimized` (FP8, no speculation): picking the better of it and the
# speculative variant per point credited speculation on random prompts, where it isn't representative.
MATRIX_SIDES = {
    "pytorch_baseline": ["pt_eager"],
    "pytorch_optimized": ["pt_optimized", "pt_serve_optimized"],
    "pytorch_bf16_best": None,          # filled per run: every bf16, non-speculative PyTorch config
    "vllm_baseline": ["vllm_minimal"],
    "vllm_default": ["vllm_default"],
    "vllm_optimized": ["vllm_optimized"],
}
MATRIX_METRICS = ["output_throughput_per_gpu", "output_throughput", "request_throughput", "median_ttft_ms",
                  "p99_ttft_ms", "median_tpot_ms", "median_e2el_ms", "peak_mem_gib"]


def engine_matrix(df, an: Optional[dict] = None, summary: Optional[dict] = None) -> list[dict]:
    """One row per (workload, metric) with the four corners + vLLM default and the gains between
    them (speedups oriented so > 1 is better)."""
    from .attribution import capacity_limited

    an = an or {"quantized": [], "spec": []}
    excluded = set(an["quantized"]) | set(an["spec"])
    pt_bf16 = sorted({c for c in df[df["engine"] == "pytorch"]["config"]} - excluded)
    sides = {k: (v if v is not None else pt_bf16) for k, v in MATRIX_SIDES.items()}
    rows = []
    for wl, g in df.groupby("workload", sort=False):
        g = g.set_index("config")
        first = g.iloc[0]
        pick, status = {}, {}
        for side, cands in sides.items():
            have = [c for c in cands if c in g.index]
            ok = [c for c in have if g.loc[c, "status"] == "ok" and is_num(g.loc[c].get("output_throughput"))]
            if ok:
                pick[side] = max(ok, key=lambda c: g.loc[c, "output_throughput"])
                status[side] = "ok"
            else:
                pick[side] = have[0] if have else None
                status[side] = (str(g.loc[have[0], "status"]) if have else "not run")
        if not any(status[s] == "ok" for s in sides):
            continue
        for m in MATRIX_METRICS:
            if m not in g.columns:
                continue
            vals = {s: (g.loc[pick[s], m] if status[s] == "ok" and pick[s] is not None else float("nan"))
                    for s in sides}
            if not any(is_num(v) for v in vals.values()):
                continue
            sp = lambda a, b: _speedup(m, vals[a], vals[b])  # noqa: E731
            r = dict(workload=wl, workload_label=first.get("workload_label"), kind=first.get("kind"),
                     dataset=first.get("dataset"), input_len=first.get("input_len"), output_len=first.get("output_len"),
                     concurrency=first.get("concurrency"), metric=m, metric_label=METRICS[m][0],
                     unit=METRICS[m][2], higher_is_better=METRICS[m][1])
            for side in sides:
                r[side] = vals[side]
                r[side + "_config"] = pick[side]
                r[side + "_status"] = status[side]
                r[side + "_capacity_limited"] = bool(status[side] == "ok" and capacity_limited(g.loc[pick[side]]))
            r.update(pytorch_optimization_x=sp("pytorch_baseline", "pytorch_optimized"),
                     vllm_optimization_x=sp("vllm_baseline", "vllm_optimized"),
                     vllm_vs_pytorch_baseline_x=sp("pytorch_baseline", "vllm_baseline"),
                     vllm_vs_pytorch_optimized_x=sp("pytorch_optimized", "vllm_optimized"),
                     vllm_default_vs_pytorch_bf16_x=sp("pytorch_bf16_best", "vllm_default"),
                     vllm_quantization_x=sp("vllm_default", "vllm_optimized"),
                     end_to_end_x=sp("pytorch_baseline", "vllm_optimized"))
            rows.append(r)
    return rows


def write_engine_matrix(run_dir: Path, df, summary: dict, an: Optional[dict] = None) -> None:
    import pandas as pd

    rows = engine_matrix(df, an, summary)
    labels = _run_labels(summary)
    pd.DataFrame([{**labels, **r} for r in rows]).to_csv(run_dir / "engine_matrix.csv", index=False)


def write_all(run_dir: Path) -> None:
    """Every derived CSV from results.csv + summary.json (+ analysis.json, built here)."""
    import pandas as pd

    from .attribution import build

    if not (run_dir / "results.csv").exists():
        return
    summary = _summary(run_dir)
    df = pd.read_csv(run_dir / "results.csv")
    if "status" not in df.columns:
        df["status"] = "ok"
    if "max_preemptions" not in df.columns:
        df["max_preemptions"] = float("nan")
    an = build(run_dir, df, summary)
    r = an["reference"]
    print(f"[analysis] reference workload: {r['label']} ({r['why']})")
    rule = an.get("pt_optimized_rule") or {}
    if rule:
        print(f"[analysis] pt_optimized ({rule.get('quant')}): "
              + ("kept" if rule.get("keep") else "restricted to c=1, pt_compile is the static anchor at c>1")
              + f" ({rule.get('why')})")
    if rule.get("restrict_c1") and "concurrency" in df:
        # its c>1 cells stay in results.csv but count nowhere
        df = df[~((df["config"] == "pt_optimized") & (df["concurrency"].fillna(1) > 1))]
    write_long(run_dir, df, summary)
    write_optimizations(run_dir, df, summary, an)
    write_headline(run_dir, df, summary, an)
    write_ladder(run_dir, df, summary, an)
    write_kernel_breakdown(run_dir, summary)
    write_engine_matrix(run_dir, df, summary, an)
    integ = write_integrity(run_dir, df, summary)
    if integ:
        print(f"[integrity] prompt sets identical across configs on {integ['hash_ok']}/{integ['n_workloads']} "
              f"workloads; Little's-law violations: {integ['littles_violations']} of {integ['rows_checked']} "
              f"closed-loop rows; outputs saved for {integ['outputs']}/{integ['rows']} rows")
    write_quality(run_dir, summary, an)
    ck = write_clocks(run_dir)
    if ck:
        print(f"[clocks] {ck['cells']} cells sampled, typical SM clock {ck['typical']:.0f} MHz, max temp "
              f"{ck['temp_max']:.0f} C, clock drops flagged in {ck['flagged']}")
    write_side_runs(run_dir, df, summary, an)
    d = an.get("drift") or {}
    if d.get("probes"):
        print(f"[drift] {len(d['probes'])} vllm_default re-measurements; max throughput drift "
              f"{(d.get('max_abs') or {}).get('output_throughput', float('nan')):.1%}")


CSV_FILES = ["engine_matrix.csv", "integrity.csv", "quality.csv", "clocks.csv", "drift.csv", "capacity.csv", "results_long.csv", "optimizations.csv", "category_summary.csv", "headline.csv", "ladder.csv",
             "kernel_breakdown.csv", "anomalies.csv", "results.csv"]


def collect(out_dir: Path, run_ids: Optional[list[str]] = None) -> list[Path]:
    """Concatenate every run's CSVs into out_dir/all_<name>.csv, for cross-hardware charts."""
    import pandas as pd

    runs = [d for d in sorted(out_dir.iterdir()) if d.is_dir() and (d / "summary.json").exists()
            and (run_ids is None or d.name in run_ids)]
    written = []
    for name in CSV_FILES:
        parts = []
        for d in runs:
            p = d / name
            if p.exists() and p.stat().st_size > 1:
                try:
                    t = pd.read_csv(p)
                except Exception:  # noqa: BLE001  (empty file)
                    continue
                if "run_id" not in t.columns:
                    t.insert(0, "run_id", d.name)
                parts.append(t)
        if parts:
            dst = out_dir / f"all_{name}"
            pd.concat(parts, ignore_index=True).to_csv(dst, index=False)
            written.append(dst)
    return written


# ----------------------------------------------------------------------------
# integrity + output quality (harness checks, not speed)
# ----------------------------------------------------------------------------

def write_integrity(run_dir: Path, df, summary: dict) -> Optional[dict]:
    """integrity.csv, one row per workload: do all configs share one prompt set (prompt_hash),
    did every closed-loop cell keep <= C requests in flight (Little's law), are outputs saved,
    how repetitive are the generations (distinct-4-gram ratio). A config is flagged as looping
    only on text workloads (distinct-4 more than 0.1 below vllm_default's): continuations of
    random-token prompts are repetitive on every engine."""
    import pandas as pd

    p = run_dir / "results_all.csv"
    if not p.exists():
        return None
    allr = pd.read_csv(p, low_memory=False)
    ok = allr[(allr["bench_rc"].fillna(0) == 0) & allr["output_throughput"].notna()] if "bench_rc" in allr else allr
    rows = []
    for wl, g in ok.groupby("workload"):
        hashes = g["prompt_hash"].dropna().unique() if "prompt_hash" in g else []
        by_cfg = g.groupby("config")["prompt_hash"].agg(lambda s: ";".join(sorted(s.dropna().unique()))) \
            if "prompt_hash" in g else pd.Series(dtype=str)
        lr = g["littles_ratio"] if "littles_ratio" in g else pd.Series(dtype=float)
        bad_l = g[lr > 1.05] if len(lr) else g.iloc[0:0]
        d4 = g.groupby("config")["distinct4_mean"].median() if "distinct4_mean" in g else pd.Series(dtype=float)
        base_d4 = d4.get("vllm_default", float("nan"))
        rows.append(dict(
            workload=wl, workload_label=g["workload_label"].iloc[0], kind=g["kind"].iloc[0],
            n_configs=g["config"].nunique(), n_rows=len(g),
            prompt_hashes=len(hashes), prompt_hash_ok=len(hashes) == 1,
            configs_without_hash=int((by_cfg == "").sum()) if len(by_cfg) else g["config"].nunique(),
            configs_mismatched=";".join(sorted(by_cfg[(by_cfg != "") & (by_cfg != (hashes[0] if len(hashes) else ""))].index))
            if len(hashes) > 1 else "",
            littles_max=float(lr.max()) if len(lr.dropna()) else float("nan"),
            littles_violations=len(bad_l), littles_violators=";".join(sorted(bad_l["config"].unique())),
            outputs_saved=int(g["outputs_saved"].fillna(0).sum()) if "outputs_saved" in g else 0,
            distinct4_baseline=base_d4,
            distinct4_min=float(d4.min()) if len(d4.dropna()) else float("nan"),
            distinct4_min_config=str(d4.idxmin()) if len(d4.dropna()) else "",
            looping_configs=";".join(sorted(c for c, v in d4.items()
                                            if v == v and base_d4 == base_d4 and v < base_d4 - 0.1))
            if g["kind"].iloc[0] == "text" else ""))       # random-token prompts degenerate anyway
    out = pd.DataFrame(rows)
    out.to_csv(run_dir / "integrity.csv", index=False)
    return dict(n_workloads=len(out), hash_ok=int(out["prompt_hash_ok"].sum()),
                littles_violations=int(out["littles_violations"].sum()),
                rows_checked=int(ok["littles_ratio"].notna().sum()) if "littles_ratio" in ok else 0,
                outputs=int(out["outputs_saved"].sum()), rows=len(ok))


def write_quality(run_dir: Path, summary: dict, an: dict) -> None:
    """quality.csv, one row per quality-checked config.

    baseline        vllm_default for vLLM configs, pt_sdpa for PyTorch ones; the baselines' own rows
                    are their run-twice self-agreement (agreement at concurrency 1, GSM8K flips).
    same backend    a config whose attention backend differs from vllm_default's (FP8 KV forces
                    FLASHINFER on sm_86) is also compared with bf16 on that backend (attn_* or a
                    twin); its quality flag comes from that comparison. FP8-KV perplexity is the
                    chunked-prefill (KV-reading) measurement on both sides.
    speculative     against the same config without speculation, read against the cross-compile floor.
    cross-compile   vllm_default vs attn_<its own backend>: the same model and kernels, compiled on
    floor           another server. Inductor picks reduction block sizes by timing at compile time, so
                    two compiles can round differently (3090: 34-40% exact, against 100% for a second
                    pass on one server). Exact agreement between any two vLLM configs is read against
                    this, not the run-twice floor."""
    import pandas as pd

    from . import quality

    raw = run_dir / "raw"
    if not (raw / "quality").exists():
        return
    names = sorted(p.stem for p in (raw / "quality").glob("*.json"))
    facts = summary.get("server_facts", {})
    twins = summary.get("backend_twins") or []
    spec, quant = set(an.get("spec", [])), set(an.get("quantized", []))
    bases = [b for b in ("vllm_default", "pt_sdpa", "vllm_optimized") if b in names]

    def kv_fp8(n):
        return str((facts.get(n) or {}).get("cfg_kv_cache_dtype") or "auto").startswith("fp8")

    xc = xcompile_floor(raw, facts)
    rows = []
    plan = [(b, True) for b in bases if "agreement_ids_repeat" in (quality.load(raw, b) or {})]
    plan += [(n, False) for n in names if n not in ("vllm_default", "pt_sdpa")]
    for n, self_row in plan:
        is_pt = n.startswith("pt_")
        base = "pt_sdpa" if is_pt and "pt_sdpa" in names else quality.BASELINE
        c = quality.compare(raw, n, base=n if self_row else base)
        if c is None:
            continue
        c["kind"] = ("baseline (run twice)" if self_row else "speculative" if n in spec
                     else "quantized" if n in quant else "bf16 reference")
        c["engine"] = "pytorch" if is_pt else "vllm"
        c["attention_backend"] = str((facts.get(n) or {}).get("attention_backend") or "")
        c["quant_path"] = (facts.get(n) or {}).get("quant_path") or (facts.get(n) or {}).get("quant") or ""
        c["kv_fp8"] = kv_fp8(n)
        if xc and not is_pt and not self_row:
            c.update(xcompile_floor_config=xc["config"], xcompile_floor_exact=xc["exact_match_share"],
                     xcompile_floor_first_divergence=xc["mean_first_divergence"])
        if c["kv_fp8"] and not self_row:
            # unchunked prompt logprobs on FP8 KV run a different prefill kernel, not the cache
            for k in ("ppl", "ppl_baseline", "ppl_change_pct", "ppl_ci_lo", "ppl_ci_hi"):
                c[k] = float("nan")
            c["ppl_source"] = "see same-backend (chunked prefill reads the cache)"
            c["flag"] = "; ".join(f for f in str(c.get("flag") or "").split("; ") if not f.startswith("perplexity"))
        if c["kind"] in ("bf16 reference",) or self_row:
            c["flag"] = ""                                # context, not gated
        # same-backend bf16 base
        tw = [t for t in twins if t["on"] == n and t.get("twin") in names]
        tw = sorted(tw, key=lambda t: t["off"] != quality.BASELINE)
        sb = tw[0]["twin"] if tw else None
        bk = c["attention_backend"]
        base_bk = str((facts.get(base) or {}).get("attention_backend") or "")
        if sb is None and not is_pt and not self_row and bk and base_bk and bk != base_bk:
            # no recorded switch (e.g. a backend twin itself), but it runs on another backend than its base:
            # gate it against bf16 pinned to that backend when one was measured
            cand = f"attn_{bk.lower()}"
            if cand in names and cand != n:
                sb = cand
        if sb:
            sc = quality.compare(raw, n, base=sb, kv_cache_ppl=c["kv_fp8"])
            c.update(same_backend_base=sb, sb_exact=sc["exact_match_share"], sb_first_divergence=sc["mean_first_divergence"],
                     sb_gsm8k_diff_pt=sc["gsm8k_diff_pt"], sb_gsm8k_ci_lo=sc["gsm8k_ci_lo"], sb_gsm8k_ci_hi=sc["gsm8k_ci_hi"],
                     sb_gsm8k_sign_p=sc["gsm8k_sign_p"], sb_only_base=sc["gsm8k_only_base"],
                     sb_only_cfg=sc["gsm8k_only_cfg"], sb_ppl_change_pct=sc["ppl_change_pct"],
                     sb_ppl_ci_lo=sc["ppl_ci_lo"], sb_ppl_ci_hi=sc["ppl_ci_hi"], sb_ppl_source=sc["ppl_source"])
            if c["kind"] in ("quantized", "speculative"):
                c["flag"] = sc["flag"]                     # the gate: knob vs bf16 on the same backend
                c["flag_vs"] = sb
        elif c["kind"] in ("quantized", "speculative"):
            c["flag_vs"] = base
        # speculative correctness: vs the same config without speculation, against its floor
        if n in spec:
            tgt = n[:-len("_spec")] if n.endswith("_spec") and n[:-len("_spec")] in names else quality.BASELINE
            sc = quality.compare(raw, n, base=tgt)
            fl = quality.compare(raw, tgt, base=tgt) if "agreement_ids_repeat" in (quality.load(raw, tgt) or {}) else None
            if xc:      # spec and target are separate compiles: the cross-compile floor applies
                fl = xc
            c.update(spec_target=tgt, spec_floor_kind="cross-compile" if xc else "run twice", spec_exact=sc["exact_match_share"], spec_first_divergence=sc["mean_first_divergence"],
                     spec_floor_exact=fl["exact_match_share"] if fl else float("nan"),
                     spec_floor_first_divergence=fl["mean_first_divergence"] if fl else float("nan"),
                     spec_gsm8k_diff_pt=sc["gsm8k_diff_pt"], spec_gsm8k_sign_p=sc["gsm8k_sign_p"])
        if is_pt and quality.BASELINE in names:
            vc = quality.compare(raw, n, base=quality.BASELINE)
            c.update(gsm8k_diff_vs_vllm_default_pt=vc["gsm8k_diff_pt"], exact_vs_vllm_default=vc["exact_match_share"])
        rows.append(c)
    if rows:
        pd.DataFrame(rows).to_csv(run_dir / "quality.csv", index=False)


def xcompile_floor(raw: Path, facts: dict) -> Optional[dict]:
    """vllm_default against attn_<vllm_default's own backend> (same config, its own compile), or None."""
    from . import quality
    from .vllm_runner import backend_of
    bk = str(backend_of(facts.get(quality.BASELINE)) or "")
    ctl = f"attn_{bk.lower()}" if bk else ""
    if not ctl or quality.load(raw, ctl) is None or quality.load(raw, quality.BASELINE) is None:
        return None
    c = quality.compare(raw, ctl, base=quality.BASELINE)
    return dict(config=ctl, exact_match_share=c["exact_match_share"], mean_first_divergence=c["mean_first_divergence"])


def write_clocks(run_dir: Path) -> Optional[dict]:
    """clocks.csv: per (config, workload) the GPU state nvidia-smi sampled during the measured
    windows. A cell is flagged when its median SM clock is more than CLOCK_DROP below its workload's
    typical (p90 of that workload's cell medians across configs: prefill-heavy workloads run at the
    power cap's lower clock for every config, which is the workload, not drift) or the GPU reported a hardware slowdown (hw_slowdown, hw_thermal,
    hw_power_brake). sw_power_cap / sw_thermal are the driver's normal boost management (a 3090
    reports them on ~1/4 of cells for 1-3% dips) and are listed, not flagged on their own."""
    import pandas as pd

    p = run_dir / "results_all.csv"
    if not p.exists():
        return None
    allr = pd.read_csv(p, low_memory=False)
    if "gpu_sm_clock_median_mhz" not in allr or not allr["gpu_sm_clock_median_mhz"].notna().any():
        return None
    g = allr[allr["gpu_sm_clock_median_mhz"].notna()]
    cells = g.groupby(["config", "workload"]).agg(
        workload_label=("workload_label", "first"), n=("gpu_sm_clock_median_mhz", "size"),
        sm_clock_median_mhz=("gpu_sm_clock_median_mhz", "median"), sm_clock_min_mhz=("gpu_sm_clock_min_mhz", "min"),
        mem_clock_median_mhz=("gpu_mem_clock_median_mhz", "median"), temp_max_c=("gpu_temp_max_c", "max"),
        power_mean_w=("gpu_power_mean_w", "mean"),
        slowdown_reasons=("gpu_slowdown_reasons", lambda s: ";".join(sorted({x for v in s.dropna() for x in str(v).split(";") if x}))),
    ).reset_index()
    typical = float(cells["sm_clock_median_mhz"].quantile(0.9))
    cells["typical_sm_clock_mhz"] = cells.groupby("workload")["sm_clock_median_mhz"].transform(lambda s: s.quantile(0.9))
    cells["sm_clock_vs_typical"] = cells["sm_clock_median_mhz"] / cells["typical_sm_clock_mhz"]
    hard = cells["slowdown_reasons"].str.contains("hw_slowdown|hw_thermal|hw_power_brake", regex=True)
    cells["clock_drop"] = (cells["sm_clock_vs_typical"] < 1 - CLOCK_DROP) | hard
    cells.to_csv(run_dir / "clocks.csv", index=False)
    return dict(cells=len(cells), flagged=int(cells["clock_drop"].sum()), typical=typical,
                temp_max=float(cells["temp_max_c"].max()))


CLOCK_DROP = 0.05


def write_side_runs(run_dir: Path, df, summary: dict, an: dict) -> None:
    """drift.csv (vllm_default re-measured during the run) and capacity.csv (vllm_default /
    vllm_optimized at their own KV pool vs the run's fixed pool, high-concurrency points)."""
    import pandas as pd

    dr = (an.get("drift") or {}).get("probes") or []
    if dr:
        pd.DataFrame(dr).to_csv(run_dir / "drift.csv", index=False)
    cap = summary.get("capacity_runs") or {}
    if not cap:
        return
    rows = []
    side = [read_row(f) for f in sorted((run_dir / "raw" / "capacity").glob("*.row.json"))]
    side = [r for r in side if r and not r.get("bench_rc") and is_num(r.get("output_throughput"))]
    fixed = df[df["status"] == "ok"].set_index(["config", "workload"])
    for cfg, info in cap.items():
        for wl in info.get("workloads", []):
            rs = [r for r in side if r.get("config") == cfg and r.get("workload") == wl]
            if not rs:
                continue
            med = lambda k: float(pd.Series([r.get(k) for r in rs], dtype=float).median())
            f = fixed.loc[(cfg, wl)] if (cfg, wl) in fixed.index else None
            rows.append(dict(config=cfg, workload=wl, workload_label=rs[0].get("workload_label"),
                             concurrency=rs[0].get("concurrency"), kv_tokens_fixed=info.get("fixed_pool_tokens"),
                             kv_tokens_own=info.get("kv_cache_tokens"), n_own=len(rs),
                             throughput_fixed=f.get("output_throughput") if f is not None else float("nan"),
                             throughput_own=med("output_throughput"),
                             preemptions_fixed=f.get("max_preemptions") if f is not None else float("nan"),
                             preemptions_own=float(pd.Series([r.get("preemptions") for r in rs], dtype=float).max()),
                             ttft_p50_fixed=f.get("median_ttft_ms") if f is not None else float("nan"),
                             ttft_p50_own=med("median_ttft_ms")))
    if rows:
        out = pd.DataFrame(rows)
        out["own_vs_fixed_x"] = out["throughput_own"] / out["throughput_fixed"]
        out.to_csv(run_dir / "capacity.csv", index=False)
