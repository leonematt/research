"""report.md (+ plots/) from the CSVs. Everything here reads files written by results.py, so
`python -m llmbench report <run_id>` can rebuild it at any time."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Optional

from .taxonomy import CATEGORY_LABEL, CATEGORY_ORDER
from .util import is_num, md_table


def _read(run_dir: Path, name: str, **kw):
    import pandas as pd
    p = run_dir / name
    if not p.exists() or p.stat().st_size < 2:
        return None
    try:
        return pd.read_csv(p, **kw)
    except Exception:  # noqa: BLE001
        return None


def _analysis(run_dir: Path) -> dict:
    p = run_dir / "analysis.json"
    return json.loads(p.read_text()) if p.exists() else {}


def _repeat_line(an: dict) -> str:
    rep = an.get("repeats") or {}
    cells, counts = rep.get("cells") or 0, {int(k): v for k, v in (rep.get("counts") or {}).items()}
    if not cells:
        return ""
    parts = " · ".join(f"n={k}: {v:,} ({v / cells:.0%})" for k, v in sorted(counts.items()))
    return f"repeats actually measured per cell ({cells:,} cells): {parts}"


def _floor_line(an: dict) -> str:
    fl = an.get("floors") or {}
    bits = []
    for m, lab in (("output_throughput", "throughput"), ("median_ttft_ms", "TTFT p50"), ("median_tpot_ms", "TPOT p50"),
                   ("p99_ttft_ms", "TTFT p99")):
        f = fl.get(m)
        if not f:
            continue
        mx = f" (max {1 + f['dup_max']:.2f}x)" if is_num(f.get("dup_max")) else ""
        src = (f"repeats {f['repeat_p90']:.1%}, identical configs {f['dup_p90']:.1%}{mx}"
               if is_num(f.get("dup_p90")) else f"repeats {f.get('repeat_p90', float('nan')):.1%}")
        if f.get("floor_min") and f.get("measured_floor", 0) < f["floor_min"] and not f.get("drift_widened"):
            src += f"; minimum {f['floor_min']:.0%} applies"
        if f.get("drift_widened"):
            src += f"; widened to the measured drift {f['drift']:.1%}"
        bits.append(f"{lab} {f['floor']:.1%} ({src})")
    return "; ".join(bits)


def write_report(run_dir: Path, make_plots: bool = True) -> None:
    import pandas as pd

    summary = json.loads((run_dir / "summary.json").read_text())
    res = _read(run_dir, "results.csv")
    if res is None:
        (run_dir / "report.md").write_text(f"# `{run_dir.name}`\n\nNo results yet: every config failed before "
                                           "producing a row. See server_logs/.\n")
        print(f"[report] no results yet; wrote stub {run_dir / 'report.md'}")
        return
    env = summary.get("environment", {})
    hwd = env.get("hardware", {})
    an = _analysis(run_dir)
    aref = an.get("reference") or {}
    ref = aref.get("label") or summary.get("reference_label")
    gpu0 = (hwd.get("gpus") or [{}])[0]
    cc = gpu0.get("cc")
    out = [f"# PyTorch vs vLLM — `{run_dir.name}`\n"]
    out += superseded_banner(run_dir, summary)
    out += [f"Model `{summary['model']}` · {hwd.get('describe', '?')} · TP={summary.get('tp', 1)} · "
            f"dtype={summary.get('dtype', '?')} · max_model_len={summary.get('max_model_len')}\n",
            f"**GPU** {gpu0.get('name', '?')} · compute capability **{cc if cc is not None else '?'}** "
            f"(sm_{str(cc).replace('.', '') if cc is not None else '?'}) · CUDA build (torch) {env.get('cuda', '?')} · "
            f"driver {env.get('driver', '?')} · vLLM {env.get('vllm', '?')} · torch {env.get('torch', '?')} · "
            f"transformers {env.get('transformers', '?')} · torchao {env.get('torchao') or '–'}\n"]
    out += arch_lines(summary, an)
    out += [
           f"grid `{summary.get('grid')}` · {_repeat_line(an) or 'repeats ?'}"
           + (f" · rate workloads at fractions of {summary['rate_base_rps']:.2f} req/s" if summary.get("rate_base_rps") else "")
           + "\n"]
    if summary.get("autosize_why"):
        out.append("Auto-sizing: " + "; ".join(summary["autosize_why"]) + "\n")
    if summary.get("kv_pool_tokens"):
        out.append(f"**KV pool**: every vLLM config gets {int(summary['kv_pool_tokens']):,} tokens"
                   + (f" ({summary['kv_pool_why']})" if summary.get("kv_pool_why") else "")
                   + "; configs that can't hold it run at their own pool and are marked *capacity differs*.\n")
    if summary.get("bench_temperature") is None and summary.get("environment"):
        t = _gen_temperature(summary.get("model"))
        out.append("**Sampling**: this run predates the harness passing `--temperature 0` to `vllm bench serve`: "
                   "every bench-client workload sampled at the model's generation_config temperature"
                   + (f" ({t})" if t is not None else "") + ", not greedily. Throughput is comparable across "
                   "configs of this run; speculative-decoding acceptance and output agreement are not comparable "
                   "with later (greedy) runs.\n")
    out.append(f"**Reference workload: `{ref}`**: {aref.get('why', 'as configured')}.\n")
    if an.get("floors"):
        out.append(f"**Noise floors** (p90; the larger of the repeat spread and the disagreement between configs "
                   f"with identical engine state): {_floor_line(an)}. Effects within 2x the floor (or 2x the cell's "
                   "own repeat CV, if larger) are reported as **no measurable effect**.\n")
    out.append("**Attribution rules.** Cells where either side preempted requests in any repeat are "
               "*capacity-limited*: their throughput tracks the KV pool, which differs between configs for reasons "
               "unrelated to the knob. They are left out of every speedup in sections 1b-3 and listed in section 2b. "
               "Comparisons between configs that resolve to the same engine state are NOOP and excluded. "
               "Speculative decoding is judged on real text only (appendix A has the rest). On open-loop rate "
               "workloads output throughput equals the offered load, so goodput and latency are used there.\n")
    out.append("Graph-ready CSVs in this folder: `results_long.csv` (every metric, tidy), `optimizations.csv` "
               "(every off→on comparison, with `capacity_limited`, `verification`, `effect`), `category_summary.csv` "
               "(one line per optimization), `headline.csv` (baseline vs optimized anchors), `ladder.csv` (cumulative "
               "build-up), `analysis.json` (reference choice, NOOP pairs, noise floors), `kernel_breakdown.csv` "
               "(with --profile), `anomalies.csv`.\n")

    # 1. headline
    head = _read(run_dir, "headline.csv")
    out.append("## 1. Headline: baselines vs fully optimized\n")
    if head is not None and len(head):
        h = head[head["workload_label"] == ref]
        if not len(h):
            h = head[head["workload"] == head["workload"].iloc[0]]
        cols = [c for c in ["config", "output_throughput", "median_ttft_ms", "median_tpot_ms", "median_e2el_ms",
                            "kv_cache_tokens", "max_preemptions", "x_vs_pt_eager", "x_vs_vllm_default"] if c in h.columns]
        t = h.set_index("anchor")[cols].copy()
        for c in ("kv_cache_tokens", "max_preemptions"):
            if c in t:
                t[c] = [f"{int(v):,}" if is_num(v) else "–" for v in t[c]]
        qd = _read(run_dir, "quality.csv")
        if qd is not None and len(qd) and "flag" in qd.columns:
            fl = sorted({str(c) for c, f in zip(qd["config"], qd["flag"]) if isinstance(f, str) and f.strip()
                         and str(c) in set(h["config"])})
            qnote = ("their quality gate is in section 2f" + (f"; flagged there: {', '.join(f'`{c}`' for c in fl)}"
                                                               if fl else "; none of the configs above is flagged") + ".")
        else:
            qnote = "quality was not measured in this run."
        out.append(f"At `{h['workload_label'].iloc[0]}`. `pytorch_best` / `vllm_best` = the fastest config of "
                   "that engine at this workload (speculative configs only on real text). Quantized configs "
                   f"(FP8 / 4-bit) are faster partly because they change the model: {qnote}\n")
        out.append(md_table(t, "{:,.2f}"))
        p = head[head["anchor"].isin(["pt_eager", "pt_optimized", "pt_serve_optimized", "vllm_minimal",
                                      "vllm_default", "vllm_optimized"])]
        if len(p):
            pv = p.pivot_table(index="workload_label", columns="anchor", values="output_throughput", aggfunc="first")
            cols = [c for c in ["pt_eager", "pt_optimized", "pt_serve_optimized", "vllm_minimal", "vllm_default",
                                "vllm_optimized"] if c in pv.columns]
            out.append("### Output throughput (tok/s) per workload\n")
            out.append(md_table(pv[cols], "{:,.0f}"))
    else:
        out.append("_no anchors measured_\n")

    # 1b. engines at bf16, then quantization
    em = _read(run_dir, "engine_matrix.csv")
    if em is not None and len(em):
        out += engine_matrix_section(em, summary, an, _read(run_dir, "optimizations.csv", low_memory=False),
                                     _read(run_dir, "quality.csv"))

    # 2. breakdown by category
    cs = _read(run_dir, "category_summary.csv")
    out.append("## 2. Optimization breakdown by category\n")
    out.append("Speedup = on/off for throughput, off/on for latency, so **> 1.00 means the optimization helps**. "
               "`focus` = the workload kind where that optimization should matter (e.g. the shared-prefix workload "
               "for prefix caching), else the reference workload; on `rate` focus the speedup is goodput. "
               "Every number here excludes capacity-limited cells; `n` = attributable workloads, `n cap` = "
               "capacity-limited ones (section 2b). `verify`: `UNVERIFIED` = the knob can't be read back from the "
               "engine and the engine state equals the other side's. `ablation` = vLLM default with that one "
               "thing switched off; `ladder` = one cumulative build-up step; `variant` = an alternative "
               "implementation; `engine` = end-to-end anchors.\n")
    if cs is not None and len(cs):
        noop = cs[cs["verification"] == "NOOP"]
        live = cs[cs["verification"] != "NOOP"]
        for cat in CATEGORY_ORDER:
            sub = live[live["category"] == cat]
            if not len(sub):
                continue
            t = pd.DataFrame(index=sub["comparison"])
            t["method"] = list(sub["method"])
            t["verify"] = [v if v != "verified" else "" for v in sub["verification"]]
            t["focus"] = list(sub["focus_kind"])
            t["x focus"] = [g if f == "rate" else x for f, x, g in zip(sub["focus_kind"], sub["throughput_x_focus"],
                                                                        sub["goodput_x_focus"])]
            t["of"] = ["goodput" if f == "rate" else "tok/s" for f in sub["focus_kind"]]
            t["effect"] = list(sub["effect_focus"].fillna(""))
            t["TTFT x"] = list(sub["ttft_x_focus"])
            t["TPOT x"] = list(sub["tpot_x_focus"])
            t["geomean all"] = list(sub["throughput_x_geomean_all"])
            t["n"] = [str(int(x)) for x in sub["n_workloads"]]
            t["n cap"] = [str(int(x)) for x in sub["n_capacity_limited"]]
            t["KV tokens off→on"] = [_kv(a, b) for a, b in zip(sub["kv_cache_tokens_off"], sub["kv_cache_tokens_on"])]
            t["preempt @focus off/on"] = [_pre(a, b) for a, b in zip(sub["max_preemptions_off_focus"],
                                                                      sub["max_preemptions_on_focus"])]
            out.append(f"### {CATEGORY_LABEL.get(cat, cat)}\n")
            out.append(md_table(t, "{:,.2f}"))
            for _, n in sub.iterrows():
                notes = []
                if isinstance(n.get("focus_note"), str) and n["focus_note"]:
                    notes.append(n["focus_note"])
                if isinstance(n.get("confounded_with"), str) and n["confounded_with"]:
                    notes.append("confounded with " + CATEGORY_LABEL.get(n["confounded_with"], n["confounded_with"])
                                 + (f": {n['note']}" if isinstance(n["note"], str) and n["note"] else ""))
                if n["verification"] == "UNVERIFIED":
                    notes.append(str(n["verification_note"]))
                if "attention backend switched" in str(n.get("verification_note") or ""):
                    notes.append(str(n["verification_note"]).split("; ")[-1])
                if isinstance(n.get("duplicate_group"), str) and n["duplicate_group"]:
                    notes.append(f"measures the same engine-state change as {n['duplicate_group']}: one combined "
                                 f"verdict, ×{n['combined_x_focus']:.2f} ({n['combined_range']}): {n['combined_effect']}")
                if notes:
                    out.append(f"- `{n['comparison']}`: " + "; ".join(notes) + "\n")
        opt_all = _read(run_dir, "optimizations.csv", low_memory=False)
        if opt_all is not None and "ttft_inflight_unverified" in opt_all and \
                opt_all["ttft_inflight_unverified"].astype(str).eq("True").any():
            bad = opt_all[opt_all["ttft_inflight_unverified"].astype(str) == "True"]
            out.append("**TTFT dropped** where a PyTorch continuous-batching side fails or predates the in-flight check "
                       "(its client may have queued more than C requests, so TTFT includes queueing): "
                       + "; ".join(f"`{c}` ({', '.join(sorted(set(g['workload_label'].astype(str))))[:120]})"
                                   for c, g in bad.groupby("comparison")) + ".\n")
        if len(noop):
            out.append("### NOOP comparisons (excluded)\n")
            for _, n in noop.iterrows():
                out.append(f"- `{n['comparison']}` ({CATEGORY_LABEL.get(n['category'], n['category'])}): "
                           f"{n['verification_note']}\n")
        out += capacity_section(cs, _read(run_dir, "optimizations.csv", low_memory=False))
    else:
        out.append("_no comparable config pairs measured_\n")
    out += engine_state_section(an)
    out += evidence_section(an)
    out += integrity_section(_read(run_dir, "integrity.csv"), summary)
    out += quality_section(_read(run_dir, "quality.csv"))
    out += side_runs_section(run_dir, an)

    # 3. ladders
    lad = _read(run_dir, "ladder.csv")
    if lad is not None and len(lad):
        out += ladder_section(lad, ref, an)

    appendix = spec_appendix(_read(run_dir, "optimizations.csv", low_memory=False), res, an)

    # 4. anomalies
    an = _read(run_dir, "anomalies.csv")
    out.append("## 4. Anomalies and retries\n")
    if an is not None and len(an):
        last = an.sort_values("round").groupby(["config", "workload", "check"]).tail(1)
        cnt = last["outcome"].value_counts().to_dict()
        out.append(", ".join(f"{v} {k}" for k, v in cnt.items()) + ". `resolved` = the retry disagreed with the "
                   "first measurement (it was the outlier); `persisting` = the retry reproduced it (likely real).\n")
        t = last.set_index("config")[["workload_label", "check", "outcome", "detail"]].copy()
        t["detail"] = t["detail"].astype(str).str.slice(0, 80)
        out.append(md_table(t.head(60)))
    else:
        out.append("_none found_\n")

    # 5. configs and engine facts
    out.append("## 5. Configurations and engine facts\n")
    rows = []
    for c in summary["configs"]:
        f = summary.get("server_facts", {}).get(c["name"], {})
        kv = f.get("kv_cache_tokens")
        cold = f.get("cold_start") or {}
        comp = f.get("compile_s")
        comp_txt = f"{cold['compile_s']:.1f} cold / {comp or 0:.1f} warm" if cold.get("compile_s") else comp
        resolved = f.get("resolved") or " ".join(
            f"{lbl}={f[k]}" for k, lbl in (("cfg_compile_mode", "compile"), ("cfg_cudagraph_mode", "graphs"),
                                          ("cfg_kv_cache_dtype", "kv"), ("cfg_prefix_caching", "apc"),
                                          ("cfg_chunked_prefill", "chunked"), ("cfg_quantization", "quant"),
                                          ("cfg_speculative", "spec"), ("attention_backend", "attn"))
            if f.get(k) is not None)
        rows.append(dict(config=c["name"], engine=c.get("engine"), tier=c.get("tier"),
                         categories=", ".join(CATEGORY_LABEL.get(x, x) for x in c.get("categories", [])),
                         knob=c.get("knob", "")[:70], status=f.get("status", "skipped"), resolved=resolved[:80] or None,
                         gpus=f.get("gpu_count"), startup_s=f.get("startup_s"), compile_s=comp_txt,
                         kv_tokens=f"{int(kv):,}" if is_num(kv) else None, peak_gib=f.get("peak_mem_gib"),
                         note=(f.get("error") or c.get("note") or "")[:80]))
    out.append(md_table(pd.DataFrame(rows).set_index("config")))
    if summary.get("skipped"):
        out.append("Skipped here: " + "; ".join(f"`{k}` ({v})" for k, v in summary["skipped"].items()) + "\n")

    # 6. pivots
    cfg_order = [c["name"] for c in summary["configs"]]
    wl_order = [w["label"] for w in summary["workloads"]]
    ok = res[res["status"] == "ok"]
    out.append("## 6. Full grid (rows = config, columns = workload; medians of good repeats)\n")
    for col, title, ff in [("output_throughput", "Output throughput (tok/s)", "{:,.0f}"),
                           ("median_ttft_ms", "TTFT p50 (ms)", "{:,.1f}"),
                           ("median_tpot_ms", "TPOT p50 (ms)", "{:,.2f}"),
                           ("p99_itl_ms", "ITL p99 (ms)", "{:,.2f}")]:
        if col not in ok.columns:
            continue
        p = ok.pivot_table(index="config", columns="workload_label", values=col, aggfunc="first")
        p = p.reindex([c for c in cfg_order if c in p.index])[[w for w in wl_order if w in p.columns]]
        if p.notna().any().any():
            out.append(f"### {title}\n")
            out.append(md_table(p, ff))

    # 7. kernels
    kb = _read(run_dir, "kernel_breakdown.csv")
    if kb is not None and len(kb):
        out.append("## 7. Where the GPU time goes (profiled pass at the reference shape)\n")
        p = kb.pivot_table(index="config", columns="kernel_class", values="pct_of_gpu_time", aggfunc="first").fillna(0)
        busy = kb.drop_duplicates("config").set_index("config")["gpu_busy_pct"]
        p.insert(0, "GPU busy %", busy)
        out.append(md_table(p, "{:,.1f}"))

    # 8. failures
    adf = _read(run_dir, "results_all.csv")
    fails = [(n, f) for n, f in summary.get("server_facts", {}).items() if f.get("status") != "ok"]
    bench_fail = adf[~adf["status"].isin(["ok", "skipped"])] if adf is not None and "status" in adf else []
    if fails or len(bench_fail):
        out.append("## 8. Failures\n")
        for n, f in fails:
            out.append(f"- **{n}**: {f.get('error', f.get('status'))} — see `server_logs/{n}.log`")
        for _, rw in (bench_fail.iterrows() if len(bench_fail) else []):
            out.append(f"- `{rw['config']}` / `{rw['workload_label']}` r{int(rw.get('repeat') or 0)}: "
                       f"{str(rw.get('bench_error', ''))[:160]}")
        out.append("")

    out += appendix
    (run_dir / "report.md").write_text("\n".join(out))
    print(f"[report] wrote {run_dir / 'report.md'}")
    try:
        from .dashboard import write_dashboard
        d = write_dashboard(run_dir)
        if d:
            print(f"[dashboard] wrote {d}  (open it in a browser)")
    except Exception as e:  # noqa: BLE001
        print(f"[dashboard] skipped: {type(e).__name__}: {e}")
    if make_plots:
        try:
            plots(run_dir, summary)
        except Exception as e:  # noqa: BLE001
            print(f"[plots] skipped: {type(e).__name__}: {e}")


def _kv(a, b) -> str:
    f = lambda v: f"{int(v):,}" if is_num(v) else "–"  # noqa: E731
    return f"{f(a)} → {f(b)}" if is_num(a) or is_num(b) else "–"


def _pre(a, b) -> str:
    f = lambda v: f"{int(v)}" if is_num(v) else "–"  # noqa: E731
    return f"{f(a)} / {f(b)}" if is_num(a) or is_num(b) else "–"


def _gm(xs) -> tuple[float, int]:
    xs = [float(x) for x in xs if is_num(x) and x > 0]
    return (math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else float("nan")), len(xs)


MATRIX_SHOW = [("output_throughput_per_gpu", "Output tok/s per GPU", "{:,.0f}"),
               ("median_ttft_ms", "TTFT p50 (ms)", "{:,.0f}"),
               ("median_tpot_ms", "TPOT p50 (ms)", "{:,.1f}"),
               ("median_e2el_ms", "E2E p50 (ms)", "{:,.0f}")]


def _cell(r, side, ff):
    v = r.get(side)
    if is_num(v):
        return ff.format(float(v)) + (" †" if str(r.get(side + "_capacity_limited")) == "True" else "")
    st = str(r.get(side + "_status") or "")
    return "OOM" if st == "oom" else "saturated" if st == "skipped" else "–"


def _x(v):
    return f"×{float(v):.2f}" if is_num(v) else "–"


def _points(em, an: dict, summary: dict) -> list:
    rin, rout, rc = (an.get("reference") or {}).get("shape") or summary["reference"]
    pts = []
    grid = em[em["kind"].isin(["grid", "reference"]) & (em["input_len"] == rin) & (em["output_len"] == rout)]
    for c in sorted({1, 8, int(rc)}):
        if (grid["concurrency"] == c).any():
            pts.append(grid[grid["concurrency"] == c].drop_duplicates("metric"))
    text1 = em[(em["kind"] == "text") & (em["concurrency"] == 1)]
    if len(text1):
        pts.append(text1)
    return pts


def _overall(opt, comparison: str, text_only: bool = False) -> str:
    if opt is None or not len(opt):
        return "–"
    d = opt[(opt["comparison"] == comparison) & (opt["metric"] == "output_throughput") & opt["attributable"]]
    if text_only:
        d = d[d["dataset"] == "text"]
    g, n = _gm(d["speedup_x"])
    if not n:
        return "not measured"
    return f"**×{g:.2f}** geomean over {n} attributable workloads (min ×{d['speedup_x'].min():.2f}, max ×{d['speedup_x'].max():.2f})"


def _quant_label(summary: dict, cfg: str) -> str:
    f = summary.get("server_facts", {}).get(cfg) or {}
    return f.get("quant_path") or f.get("quant") or "path not recorded"


def _gen_temperature(model: Optional[str]):
    """The model's generation_config temperature from the local HF cache (None if not there)."""
    import os
    if not model:
        return None
    hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    for p in sorted(hub.glob(f"models--{model.replace('/', '--')}/snapshots/*/generation_config.json")):
        try:
            g = json.loads(p.read_text())
        except Exception:  # noqa: BLE001
            continue
        bits = [f"{k} {g[k]}" for k in ("temperature", "top_p", "top_k") if g.get(k) is not None]
        return ", ".join(bits) or None
    return None


def superseded_banner(run_dir: Path, summary: dict) -> list[str]:
    """A newer run of the same GPU and model, by the harness that records arch choices, supersedes
    a run without them."""
    if summary.get("arch"):
        return []
    slug = ((summary.get("environment") or {}).get("hardware") or {}).get("slug")
    newer = []
    for p in sorted(run_dir.parent.glob("*/summary.json")):
        if p.parent == run_dir:
            continue
        try:
            s = json.loads(p.read_text())
        except Exception:  # noqa: BLE001
            continue
        if (s.get("arch") and s.get("model") == summary.get("model") and s.get("grid") in ("standard", "full")
                and ((s.get("environment") or {}).get("hardware") or {}).get("slug") == slug
                and (p.parent / "report.md").exists()):
            newer.append(p.parent.name)
    if not newer:
        return []
    return [f"> **Superseded** by `{newer[-1]}` (same GPU and model, current harness: greedy bench sampling, fixed KV "
            "pool, closed-loop PyTorch client, quality gate). Keep this report for history only.\n"]


def arch_lines(summary: dict, an: dict) -> list[str]:
    """The architecture-dependent choices, expected (from the compute capability) and observed."""
    ar = summary.get("arch") or {}
    if not ar:
        return []
    facts = summary.get("server_facts", {})
    obs = []
    for c in ("fp8_online", "fp8_ckpt", "vllm_optimized", "w4a16", "kv_fp8"):
        if (facts.get(c) or {}).get("quant_path"):
            obs.append(f"`{c}` {facts[c]['quant_path']}")
    pf = (facts.get("pt_optimized") or {})
    rule = an.get("pt_optimized_rule") or {}
    fz = []
    for c in ("fp8_online", "fp8_nofuse"):
        if (facts.get(c) or {}).get("fusion_matches") is not None:
            fz.append(f"`{c}` {facts[c].get('fusion_quant_matches')} quant-fusion matches")
    kvb = backend = (facts.get("kv_fp8") or {}).get("attention_backend")
    lines = [f"**Architecture-dependent choices** (sm_{str(ar.get('compute_capability')).replace('.', '')}, "
             f"FP8 compute: {'yes' if ar.get('fp8_compute') else 'no'}): vLLM FP8 expected {ar.get('vllm_fp8_expected')}"
             + (f", observed: {'; '.join(obs)}" if obs else "") + ". "
             f"fp8_nofuse: {ar.get('fp8_nofuse')}" + (f" ({'; '.join(fz)})" if fz else "") + ". "
             f"pt_optimized quant: {pf.get('quant_label') or pf.get('quant_config') or ar.get('pt_quant')}"
             + (f" (compile probe skipped {'; '.join((pf.get('quant_probe') or {}).get('skipped'))})"
                if (pf.get("quant_probe") or {}).get("skipped") else "")
             + (f" — {'kept' if rule.get('keep') else 'restricted to c=1; pt_compile is the static anchor at c>1'} "
                f"({rule.get('why')})" if rule else "") + ". "
             + (f"FP8 KV cache resolved to the {kvb} attention backend "
                f"(bf16 default: {(facts.get('vllm_default') or {}).get('attention_backend', '?')})." if backend else "")
             + "\n"]
    return lines


def engine_matrix_section(em, summary: dict, an: dict, opt=None, quality_df=None) -> list[str]:
    """(a) bf16 vLLM default vs the best bf16 PyTorch config; (b) what quantization adds on top."""
    pts = _points(em, an, summary)
    excluded = set(an.get("quantized", [])) | set(an.get("spec", []))
    pt_bf16 = sorted(set(em["pytorch_bf16_best_config"].dropna())) if "pytorch_bf16_best_config" in em else []
    out = ["## 1b. PyTorch vs vLLM\n",
           "### (a) Engines at bf16: `vllm_default` vs the best bf16 PyTorch config\n",
           "Neither side quantized, neither speculating. The PyTorch side is the fastest unquantized, "
           f"non-speculative PyTorch config at each point (here: {', '.join(f'`{c}`' for c in pt_bf16) or 'none'}; "
           f"excluded: {', '.join(f'`{c}`' for c in sorted(excluded) if c.startswith('pt_')) or 'none'}). "
           "† = capacity-limited (preempted), left out of the geomean. Peak memory is not compared: vLLM "
           "reserves `gpu_memory_utilization` of the card up front, so its peak is a setting, not a measurement.\n"]
    if "vllm_default_vs_pytorch_bf16_x" in em:
        t = em[(em["metric"] == "output_throughput") & (em["kind"] != "rate")
               & (em["vllm_default_capacity_limited"].astype(str) != "True")]
        g, n = _gm(t["vllm_default_vs_pytorch_bf16_x"])
        if n:
            x = t["vllm_default_vs_pytorch_bf16_x"].dropna()
            out.append(f"Output throughput, vLLM default ÷ best bf16 PyTorch: **×{g:.2f}** geomean over {n} "
                       f"closed-loop workloads without preemptions (min ×{x.min():.2f}, max ×{x.max():.2f}).\n")
    for sub in pts:
        sub = sub.set_index("metric")
        lab = sub["workload_label"].iloc[0]
        lines = ["| metric | best bf16 PyTorch | vLLM default | vLLM ÷ PyTorch |", "|---|---|---|---|"]
        for m, label, ff in MATRIX_SHOW:
            if m not in sub.index:
                continue
            r = sub.loc[m]
            lines.append(f"| {label} | {_cell(r, 'pytorch_bf16_best', ff)} | {_cell(r, 'vllm_default', ff)} | "
                         f"{_x(r.get('vllm_default_vs_pytorch_bf16_x'))} |")
        r0 = sub.iloc[0]
        out += [f"#### `{lab}`\n", "\n".join(lines) + "\n",
                f"PyTorch = `{r0.get('pytorch_bf16_best_config')}`\n"]
    q = quality_df
    has_q = q is not None and len(q)

    def qtxt(cfg):
        if not has_q or cfg not in set(q["config"]):
            return "quality not measured"
        rows = q[q["config"] == cfg]
        cmp_rows = rows[rows["baseline"].astype(str) != cfg]   # an anchor also has a self-repeat row: not its gate
        r = (cmp_rows if len(cmp_rows) else rows).iloc[0]
        vs = r.get("flag_vs") if isinstance(r.get("flag_vs"), str) else r.get("baseline")
        f = r.get("flag") if isinstance(r.get("flag"), str) and r.get("flag") else ""
        return (f"**quality flag vs `{vs}`: {f}**" if f else f"quality gate passed vs `{vs}` "
                f"(GSM8K {r['gsm8k_acc']:.1f}%, Δ {r.get('sb_gsm8k_diff_pt', r['gsm8k_diff_pt']) if is_num(r.get('sb_gsm8k_diff_pt')) else r['gsm8k_diff_pt']:+.1f} pt)")
    rule = an.get("pt_optimized_rule") or {}
    ptq = rule.get("quant") or "torchao"
    out += ["### (b) Quantization gains, with their quality gate\n",
            "`vllm_optimized` = FP8 weights + FP8 KV cache: a fixed anchor, no speculation. FP8 / 4-bit change the "
            "model's numerics: each speedup is listed with its quality result (section 2f has the numbers)"
            + ("" if has_q else "; no quality numbers exist for this run, so read these as speed only") + ".\n",
            f"- vLLM default → optimized ({_quant_label(summary, 'vllm_optimized')}): "
            f"{_overall(opt, 'vllm_default -> vllm_optimized')} — {qtxt('vllm_optimized')}\n",
            f"- PyTorch `pt_compile` → `pt_optimized` ({ptq}"
            + (", restricted to c=1 on this card" if rule.get("restrict_c1") else "") + f"): "
            f"{_overall(opt, 'pt_compile -> pt_optimized')} — {qtxt('pt_optimized')}\n",
            f"- Speculative decoding on top (`vllm_optimized` → `vllm_optimized_spec`), real text only: "
            f"{_overall(opt, 'vllm_optimized -> vllm_optimized_spec', text_only=True)} — {qtxt('vllm_optimized_spec')}\n"]
    for qc in (["fp8_online", "fp8_ckpt", "kv_fp8", "w4a16"] if has_q else []):
        if opt is not None and len(opt) and (opt["comparison"] == f"vllm_default -> {qc}").any():
            out.append(f"- `{qc}` ({_quant_label(summary, qc)}): {_overall(opt, f'vllm_default -> {qc}')} — {qtxt(qc)}\n")
    for sub in pts:
        sub = sub.set_index("metric")
        lab = sub["workload_label"].iloc[0]
        lines = ["| metric | vLLM default | vLLM optimized (FP8) | gain |", "|---|---|---|---|"]
        for m, label, ff in MATRIX_SHOW:
            if m not in sub.index:
                continue
            r = sub.loc[m]
            lines.append(f"| {label} | {_cell(r, 'vllm_default', ff)} | {_cell(r, 'vllm_optimized', ff)} | "
                         f"{_x(r.get('vllm_quantization_x'))} |")
        out += [f"#### `{lab}`\n", "\n".join(lines) + "\n"]
    return out


def capacity_section(cs, opt) -> list[str]:
    sub = cs[(cs["n_capacity_limited"].fillna(0) > 0) & (cs["verification"] != "NOOP")]
    out = ["## 2b. Capacity-limited cells (excluded from attribution)\n"]
    if not len(sub):
        return out + ["_none: no comparison had a preempting cell_\n"]
    out.append("Workloads where either side preempted in some repeat. Here throughput mostly tracks how many KV "
               "tokens each config could allocate, so the ratio mixes the knob with the pool size. `x cap` = "
               "geomean throughput speedup over these cells, `x attributable` = the same over the clean cells "
               "(section 2): the gap between them is the capacity effect.\n")
    rows = []
    for _, r in sub.iterrows():
        d = opt[(opt["comparison"] == r["comparison"]) & (opt["metric"] == "output_throughput")
                & opt["capacity_limited"] & ~opt["attributable"] & opt["representative"]] if opt is not None else None
        rows.append({"comparison": r["comparison"], "category": CATEGORY_LABEL.get(r["category"], r["category"]),
                     "n cap": str(int(r["n_capacity_limited"])), "x cap": r["capacity_limited_x_geomean"],
                     "x attributable": r["throughput_x_geomean_all"],
                     "KV tokens off→on": _kv(r["kv_cache_tokens_off"], r["kv_cache_tokens_on"]),
                     "max preempt off/on": _pre(d["max_preemptions_off"].max(), d["max_preemptions_on"].max())
                     if d is not None and len(d) else "–"})
    import pandas as pd
    out.append(md_table(pd.DataFrame(rows).set_index("comparison"), "{:,.2f}"))
    return out


def evidence_section(an: dict) -> list[str]:
    ev = an.get("evidence") or {}
    if not ev:
        return []
    out = ["## 2d. Behavioral evidence per knob\n",
           "A flag the engine echoes back is not proof it changed anything. Each knob with an observable "
           "consequence is probed (graphs captured/replayed, compile ran, prefix hits, draft acceptance, "
           "weight/KV size, KV block size). ✗ = no evidence: the config counts as NOOP and its comparisons "
           "are excluded. ? = the probe had no data in this run. Knobs not listed have no probe "
           "(\"state only\": async scheduling, custom ops, max-seqs, chunked prefill / batch-token budget, "
           "static waves, attention backends, PyTorch static KV / kernels / CB scheduling knobs).\n",
           "| config | evidence | observed |", "|---|---|---|"]
    for n, (ok, txt) in sorted(ev.items()):
        out.append(f"| `{n}` | {'✓' if ok is True else '✗ NOOP' if ok is False else '?'} | {txt} |")
    return out + [""]


def integrity_section(it, summary: dict) -> list[str]:
    if it is None or not len(it):
        return []
    n = len(it)
    ok_h = int(it["prompt_hash_ok"].sum())
    nl = int(it["littles_violations"].sum())
    out = ["## 2e. Measurement integrity\n",
           f"- **Prompt sets**: identical across every config on {ok_h}/{n} workloads (one fixed seed per "
           "workload; the PyTorch worker sends the exact prompts `vllm bench` generates)."
           + ("" if ok_h == n else " Mismatches: " + "; ".join(
               f"{r.workload_label}: {r.configs_mismatched or 'configs without a hash'}"
               for r in it[~it["prompt_hash_ok"]].itertuples())) + "\n",
           f"- **Requests in flight** (Little's law, request_throughput × mean E2E ≤ 1.05 × C on every closed-loop "
           f"row): {nl} violation(s); worst ratio {it['littles_max'].max():.3f}."
           + ("" if not nl else " Violators: " + "; ".join(
               f"{r.workload_label}: {r.littles_violators}" for r in it[it["littles_violations"] > 0].itertuples()))
           + "\n",
           f"- **Saved outputs**: {int(it['outputs_saved'].sum())} rows have every request's generated text "
           "(raw/outputs/).\n"]
    txt = it[it["kind"] == "text"]
    if len(txt):
        out.append("- **Repetition** (distinct-4-gram ratio, text workloads; flagged when > 0.1 below vllm_default): "
                   + "; ".join(f"{r.workload_label}: baseline {r.distinct4_baseline:.2f}, lowest {r.distinct4_min:.2f} "
                               f"(`{r.distinct4_min_config}`)" + (f", **looping: {r.looping_configs}**"
                                                                  if isinstance(r.looping_configs, str) and r.looping_configs else "")
                               for r in txt.itertuples()) + "\n")
    return out


def _f(v, fmt):
    return fmt.format(v) if is_num(v) else "–"


def quality_section(q) -> list[str]:
    if q is None or not len(q):
        return ["## 2f. Output quality\n", "_no quality checks in this run_\n"]
    conc = int(q["agree_concurrency"].dropna().iloc[0]) if "agree_concurrency" in q and q["agree_concurrency"].notna().any() else None
    n_gsm = int(q["gsm8k_n"].max()) if "gsm8k_n" in q else 0
    out = ["## 2f. Output quality (greedy)\n",
           f"**Agreement**: 168 text prompts × 128 greedy tokens, sent at concurrency {conc if conc else '?'}"
           + (" (one at a time, so batching can't change the numerics)" if conc == 1 else "")
           + ": exact-match share and mean first-divergence position against the baseline. **GSM8K**: "
           f"{n_gsm:,} test questions, 4-shot, greedy; `Δ pt` with its paired 95% CI and the exact sign test on the "
           "questions only one side got right; **flagged when the config is worse with p < 0.05**. **Perplexity** "
           "(GSM8K solutions, prompt logprobs) is flagged above +2% when its paired 95% CI excludes zero. Baselines: "
           "`vllm_default` (vLLM) and `pt_sdpa` (PyTorch); their own rows are a second identical run (the floor). "
           "Configs whose attention backend differs from vllm_default's are also judged against bf16 on the same "
           "backend, and that comparison is their gate; FP8-KV perplexity there is measured with 32-token prefill "
           "chunks, so tokens past the first chunk attend to K/V read back from the FP8 cache (unchunked prompt "
           "logprobs run a different prefill kernel and are not reported for FP8-KV configs).\n",
           "| config | kind | path | vs | exact | first div. (of 128) | perplexity Δ (95% CI) | GSM8K | Δ pt (95% CI) | "
           "split base/cfg, p | flag |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in q.itertuples():
        def ppl(ch, lo, hi):
            return f"{ch:+.2f}% ({_f(lo, '{:+.2f}')}..{_f(hi, '{:+.2f}')})" if is_num(ch) else "–"
        rows = [(r.baseline, r.exact_match_share, r.mean_first_divergence,
                 ppl(r.ppl_change_pct, getattr(r, "ppl_ci_lo", float("nan")), getattr(r, "ppl_ci_hi", float("nan"))),
                 r.gsm8k_diff_pt, r.gsm8k_ci_lo, r.gsm8k_ci_hi, r.gsm8k_only_base, r.gsm8k_only_cfg, r.gsm8k_sign_p)]
        sb = getattr(r, "same_backend_base", None)
        if isinstance(sb, str) and sb:
            rows.append((sb, r.sb_exact, r.sb_first_divergence, ppl(r.sb_ppl_change_pct, r.sb_ppl_ci_lo, r.sb_ppl_ci_hi)
                         + (" ‡" if getattr(r, "kv_fp8", False) is True else ""),
                         r.sb_gsm8k_diff_pt, r.sb_gsm8k_ci_lo, r.sb_gsm8k_ci_hi, r.sb_only_base, r.sb_only_cfg,
                         r.sb_gsm8k_sign_p))
        for k, (vs, ex, fd, pp, d, lo, hi, ob, oc, pv) in enumerate(rows):
            gate = (getattr(r, "flag_vs", None) == vs) or (k == 0 and len(rows) == 1)
            flag = (r.flag if isinstance(r.flag, str) and r.flag else "–") if gate else "(context)"
            out.append(f"| `{r.config}` | {r.kind if k == 0 else ''} | {(r.quant_path if isinstance(getattr(r, 'quant_path', ''), str) else '') if k == 0 else ''} "
                       f"| `{vs}` | {_f(ex, '{:.0%}')} | {_f(fd, '{:.0f}')} | {pp} | "
                       f"{_f(r.gsm8k_acc, '{:.1f}%') if k == 0 else ''} | "
                       f"{_f(d, '{:+.1f}')} ({_f(lo, '{:+.1f}')}..{_f(hi, '{:+.1f}')}) | "
                       f"{int(ob) if is_num(ob) else '–'}/{int(oc) if is_num(oc) else '–'}, p={_f(pv, '{:.3f}')} | {flag} |")
    selfr = q[q["kind"].astype(str).str.startswith("baseline")]
    if len(selfr):
        out.append("\n**Floors** (each baseline against a second identical run): " + "; ".join(
            f"`{r.config}` exact {r.exact_match_share:.0%}, first divergence {r.mean_first_divergence:.0f}"
            + (f", GSM8K {int(r.gsm8k_flips)} of {int(r.gsm8k_n)} questions flipped" if is_num(getattr(r, "gsm8k_flips", float("nan"))) else "")
            for r in selfr.itertuples())
            + (f". **Cross-compile floor**: `vllm_default` vs `{q['xcompile_floor_config'].dropna().iloc[0]}` (same config "
               f"and kernels, compiled on its own server; Inductor picks reduction block sizes by timing, so two compiles "
               f"can round differently): exact {q['xcompile_floor_exact'].dropna().iloc[0]:.0%}, first divergence "
               f"{q['xcompile_floor_first_divergence'].dropna().iloc[0]:.0f}. Exact agreement between vLLM configs is "
               f"read against this floor; GSM8K and perplexity carry the quality gate"
               if "xcompile_floor_exact" in q.columns and q["xcompile_floor_exact"].notna().any() else "") + "\n")
    if "same_backend_base" in q.columns and q["same_backend_base"].notna().any():
        out.append("‡ perplexity from chunked prefill on both sides (reads the KV cache).\n")
    spec = q[q["kind"] == "speculative"]
    if len(spec) and "spec_target" in q.columns:
        out.append("\n**Speculative decoding correctness**, each against the same config without speculation "
                   "(greedy should match it up to the floor: the cross-compile floor when measured, since the two "
                   "run as separate compiles): "
                   + "; ".join(f"`{r.config}` vs `{r.spec_target}`: exact {_f(r.spec_exact, '{:.0%}')} (floor "
                               f"{_f(r.spec_floor_exact, '{:.0%}')}), first divergence {_f(r.spec_first_divergence, '{:.0f}')} "
                               f"(floor {_f(r.spec_floor_first_divergence, '{:.0f}')}), GSM8K Δ "
                               f"{_f(r.spec_gsm8k_diff_pt, '{:+.1f}')} pt (p={_f(r.spec_gsm8k_sign_p, '{:.3f}')})"
                               for r in spec.itertuples()) + "\n")
    return out + [""]


def side_runs_section(run_dir: Path, an: dict) -> list[str]:
    """Drift probes, GPU clocks, and the own-pool capacity runs: context, never attribution."""
    import pandas as pd
    out = []
    d = an.get("drift") or {}
    if d.get("probes"):
        out += ["## 2g. Drift: vllm_default re-measured during the run\n",
                "vllm_default at the reference on a fresh server every few configs, each against its own "
                "measurement earlier in the run. When the largest drift exceeds a noise floor, the floor is widened "
                "to it (see the header).\n",
                "| probe | after | throughput × | TTFT p50 × | TPOT p50 × | SM clock MHz | temp max C |",
                "|---|---|---|---|---|---|---|"]
        for p in d["probes"]:
            out.append(f"| {p['index']} | `{p.get('after')}` | {_f(p.get('output_throughput_ratio'), '{:.3f}')} | "
                       f"{_f(p.get('median_ttft_ms_ratio'), '{:.3f}')} | {_f(p.get('median_tpot_ms_ratio'), '{:.3f}')} | "
                       f"{_f(p.get('gpu_sm_clock_median_mhz'), '{:.0f}')} | {_f(p.get('gpu_temp_max_c'), '{:.0f}')} |")
        mx = d.get("max_abs") or {}
        out.append(f"\nLargest drift: throughput {_f(mx.get('output_throughput'), '{:.1%}')}, TTFT "
                   f"{_f(mx.get('median_ttft_ms'), '{:.1%}')}, TPOT {_f(mx.get('median_tpot_ms'), '{:.1%}')}.\n")
    ck = _read(run_dir, "clocks.csv")
    if ck is not None and len(ck):
        bad = ck[ck["clock_drop"].astype(str) == "True"]
        out += ["## 2h. GPU clocks during measurement\n",
                f"nvidia-smi sampled every 250 ms in every measured window: typical SM clock per workload "
                f"{ck['typical_sm_clock_mhz'].min():.0f}-{ck['typical_sm_clock_mhz'].max():.0f} MHz, cell medians {ck['sm_clock_median_mhz'].min():.0f}-"
                f"{ck['sm_clock_median_mhz'].max():.0f} MHz, max temperature {ck['temp_max_c'].max():.0f} C, mean power "
                f"{ck['power_mean_w'].min():.0f}-{ck['power_mean_w'].max():.0f} W. A cell is flagged when its median SM "
                "clock is more than 5% below its workload's typical (the same workload on the other configs) or the GPU "
                "reported a hardware slowdown (hw_slowdown / hw_thermal / hw_power_brake; the driver's sw_power_cap "
                "and sw_thermal boost management is listed in clocks.csv, not flagged): "
                + (f"**{len(bad)} flagged**: " + "; ".join(
                    f"`{r.config}` {r.workload_label} ({r.sm_clock_median_mhz:.0f} MHz"
                    + (f", {r.slowdown_reasons}" if isinstance(r.slowdown_reasons, str) and r.slowdown_reasons else "") + ")"
                    for r in bad.head(20).itertuples()) if len(bad) else "none flagged") + ".\n"]
    cap = _read(run_dir, "capacity.csv")
    if cap is not None and len(cap):
        out += ["## 2i. KV capacity: anchors at their own KV pool (not used for attribution)\n",
                "Every config above ran on the run's fixed KV pool. Here `vllm_default` and `vllm_optimized` run "
                "again with the pool vLLM sizes for itself (FP8 KV holds about twice the tokens) on the "
                "highest-concurrency workloads: what the capacity is worth, separately from any knob.\n"]
        t = cap.set_index("config")[["workload_label", "kv_tokens_fixed", "kv_tokens_own", "throughput_fixed",
                                     "throughput_own", "own_vs_fixed_x", "preemptions_fixed", "preemptions_own"]]
        out.append(md_table(t, "{:,.2f}"))
    return out


def engine_state_section(an: dict) -> list[str]:
    pairs = (an.get("pairs") or {})
    if not pairs:
        return []
    out = ["## 2c. Engine state: configs that resolve to the same settings\n",
           "Resolved facts (what the engine reported: compile and CUDA-graph mode, attention backend, KV dtype, "
           "prefix caching, chunked prefill, quantization, speculation, memory fraction, client) compared across "
           "every config pair. `NOOP` = different flags, same state: the comparison measures nothing and is "
           "excluded. `duplicate` = the same definition under two names (kept; useful as a noise check). "
           "`UNVERIFIED` = the only difference is a flag the harness can't read back.\n"]
    for g in pairs.get("groups", []):
        out.append(f"- same state: {' = '.join(f'`{c}`' for c in g)}\n")
    for p in pairs.get("pairs", []):
        if p["kind"] in ("noop", "duplicate"):
            out.append(f"  - `{p['a']}` vs `{p['b']}`: **{p['kind'].upper() if p['kind'] == 'noop' else 'duplicate'}** "
                       f"({p['why']})\n")
    unv = sorted({(p["b"] if p["a"] == "vllm_default" else p["a"], p["why"].split(": ", 1)[-1])
                  for p in pairs.get("pairs", []) if p["kind"] == "unverified" and "vllm_default" in (p["a"], p["b"])})
    if unv:
        out.append("- UNVERIFIED vs `vllm_default`: " + ", ".join(f"`{c}` ({w})" for c, w in unv) + "\n")
    fl = an.get("floors") or {}
    if fl:
        out.append("\n### Noise floors\n")
        import pandas as pd
        rows = {m: {"floor %": f["floor"] * 100, "repeat p90 %": f["repeat_p90"] * 100, "repeat cells": str(f["repeat_n"]),
                    "identical-config p90 %": f["dup_p90"] * 100, "identical-config max %": f["dup_max"] * 100,
                    "identical-config cells": str(f["dup_n"])} for m, f in fl.items()}
        out.append("Repeat spread = coefficient of variation across repeats of one cell, same server session "
                   "(non-speculative configs, n ≥ 2). Identical-config = |ratio − 1| between configs with the same "
                   "engine state (NOOP and duplicate pairs above), separate sessions, capacity-limited cells left out. "
                   "Floor = the larger p90.\n")
        out.append(md_table(pd.DataFrame(rows).T, "{:,.1f}"))
    return out


def ladder_section(lad, ref: str, an: dict) -> list[str]:
    from .attribution import effect_label
    floor = ((an.get("floors") or {}).get("output_throughput") or {}).get("floor", 0.05)
    out = ["## 3. Cumulative ladders (waterfall)\n",
           f"Each step adds one feature to the step before. `step x @focus` = the step's throughput gain on the "
           f"workloads its category's ablations are judged on (prefix caching on the shared-prefix workload, "
           f"chunked prefill on `mixed`, speculative decoding on real text, the rest at the reference `{ref}`), "
           "capacity-limited cells left out. The waterfall columns are at the reference; `share` = that step's "
           "part of the total gain (log scale, adds up to 100%) and exists only when no step preempted there. "
           "Speculative steps don't appear in the reference waterfall (random prompts). `(all N wl)` = the focus "
           "isn't measured for this step and the one before it, so the geomean is over every workload both ran.\n"]
    thr = lad[lad["metric"] == "output_throughput"]
    for lname, g in thr.groupby("ladder", sort=False):
        steps = g.drop_duplicates("config").sort_values("step")
        rows = []
        for _, s in steps.iterrows():
            c = s["config"]
            fr = g[(g["config"] == c) & (g["is_focus"].astype(str) == "True")]
            fx, fn = _gm(fr["step_x"])
            fallback = False
            first = int(s["step"]) == 0
            if not first and not fn and not (len(fr) and fr["capacity_limited"].astype(str).eq("True").all()):
                fr = g[(g["config"] == c) & (g["kind"] != "rate")]
                fx, fn = _gm(fr["step_x"])
                fallback = bool(fn)
            rr = g[(g["config"] == c) & (g["workload_label"] == ref)]
            r0 = rr.iloc[0] if len(rr) else None
            first = int(s["step"]) == 0
            focus_txt = "–" if first else (f"×{fx:.2f}" if fn else ("capacity-limited" if len(fr) else "not measured"))
            if fallback:
                focus_txt += f" (all {fn} wl)"
            elif fn > 1:
                focus_txt += f" ({fn} wl)"

            def ref_cell(col, fmt="{:,.2f}"):
                if r0 is None:
                    return "–"
                v = r0[col]
                if col in ("step_x", "share_of_total_gain") and not is_num(v) and str(r0["capacity_limited"]) == "True":
                    return "capacity-limited"
                return fmt.format(v * (100 if col == "share_of_total_gain" else 1)) if is_num(v) else "–"
            rows.append({"config": c, "added": s["added"],
                         "focus": "–" if first else str(s["focus_kind"]),
                         "step x @focus": focus_txt,
                         "effect": "" if first or not fn else effect_label(fx, floor),
                         "tok/s @ref": ref_cell("value", "{:,.0f}"), "step x @ref": "start" if first else ref_cell("step_x"),
                         "cumulative x @ref": ref_cell("cumulative_x"), "share % @ref": ref_cell("share_of_total_gain", "{:,.1f}")})
        import pandas as pd
        out.append(f"### {lname}\n")
        out.append(md_table(pd.DataFrame(rows).set_index("config")))
        rr = g[g["workload_label"] == ref]
        sn = rr["share_note"].dropna().astype(str) if "share_note" in rr else []
        if len(sn) and sn.iloc[0]:
            out.append(f"_{sn.iloc[0]} at `{ref}`: per-step ratios are still valid, shares of the total are not._\n")
    return out


def spec_appendix(opt, res, an: dict) -> list[str]:
    spec = an.get("spec") or []
    if opt is None or not len(opt) or not spec:
        return []
    import pandas as pd
    out = ["## Appendix A. Speculative decoding on random prompts (not representative)\n",
           "Random-token prompts aren't text, so whatever the model generates from them says little about how well a "
           "drafter predicts real output. The acceptance rates below suggest the generations loop: n-gram "
           "(prompt-lookup) drafting is accepted *more* often on random prompts than on real text, which happens "
           "when the output repeats itself. These numbers are kept out of every section above.\n"]
    d = opt[(opt["metric"] == "output_throughput") & (opt["config_on"].isin(spec) | opt["config_off"].isin(spec))]
    rows = []
    for cmp_, g in d.groupby("comparison", sort=False):
        rnd = g[~g["representative"]]
        txt = g[g["representative"] & (g["dataset"] == "text")]
        if not len(rnd):
            continue
        gr, nr = _gm(rnd["speedup_x"])
        gt, nt = _gm(txt[txt["attributable"]]["speedup_x"])
        rows.append({"comparison": cmp_, "x random (geomean)": gr, "random n": str(nr), "x text (geomean)": gt,
                     "text n": str(nt)})
    if rows:
        out.append(md_table(pd.DataFrame(rows).set_index("comparison"), "{:,.2f}"))
    if res is not None and "spec_accept_rate" in res:
        ok = res[(res["status"] == "ok") & res["config"].isin(spec) & res["spec_accept_rate"].notna()]
        rows = []
        for c, g in ok.groupby("config", sort=False):
            r = {"config": c}
            for ds in ("random", "text"):
                s = g[g["dataset"] == ds]["spec_accept_rate"] * 100
                r[f"accept % {ds}"] = f"{s.median():.0f} ({s.min():.0f}-{s.max():.0f}, n={len(s)})" if len(s) else "–"
            rows.append(r)
        if rows:
            out.append("Draft acceptance, median (min-max) over workloads:\n")
            out.append(md_table(pd.DataFrame(rows).set_index("config")))
    return out


def plots(run_dir: Path, summary: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pdir = run_dir / "plots"
    pdir.mkdir(exist_ok=True)
    ref = summary.get("reference_label")
    n = 0
    cs = _read(run_dir, "category_summary.csv")
    if cs is not None and len(cs):
        d = cs[cs["method"].isin(["ablation", "ladder"]) & cs["throughput_x_focus"].notna()].copy()
        if len(d):
            d["label"] = d["category_label"] + " · " + d["engine"] + " · " + d["what"].str.slice(0, 40)
            d = d.iloc[::-1]
            fig, ax = plt.subplots(figsize=(10, max(3, 0.32 * len(d))))
            colors = ["#2a78d6" if x >= 1 else "#d03b3b" for x in d["throughput_x_focus"]]
            ax.barh(d["label"], d["throughput_x_focus"], color=colors)
            ax.axvline(1.0, color="#333", lw=0.8)
            ax.set_xscale("log")
            ax.set_xlabel("throughput speedup at focus workload (log, >1 = helps)")
            ax.set_title("Optimization breakdown")
            ax.tick_params(axis="y", labelsize=7)
            fig.tight_layout()
            fig.savefig(pdir / "optimization_breakdown.png", dpi=160)
            plt.close(fig)
            n += 1
    from .figures import write_figures
    try:
        n += write_figures(run_dir, summary)
    except Exception as e:  # noqa: BLE001
        print(f"[plots] frontier figures skipped: {type(e).__name__}: {e}")
    kb = _read(run_dir, "kernel_breakdown.csv")
    if kb is not None and len(kb):
        p = kb.pivot_table(index="config", columns="kernel_class", values="pct_of_gpu_time", aggfunc="first").fillna(0)
        ax = p.plot(kind="barh", stacked=True, figsize=(10, max(3, 0.35 * len(p))), colormap="tab20")
        ax.set_xlabel("% of GPU kernel time")
        ax.legend(fontsize=7, ncol=2, bbox_to_anchor=(1, 1))
        plt.tight_layout()
        plt.savefig(pdir / "kernel_breakdown.png", dpi=130)
        plt.close("all")
        n += 1
    print(f"[plots] wrote {n} plot(s) to {pdir}")
