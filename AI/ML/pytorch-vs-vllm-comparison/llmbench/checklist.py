"""Functional check: PASS / WARN / FAIL / NOOP / SKIP per config, from a check-grid run.

PASS  started, every workload produced a row, and the engine reported the knob as applied
WARN  ran fine, but the knob couldn't be read back to confirm it (still included)
FAIL  didn't start, a workload failed, or the engine contradicts the knob: the flag was accepted
      but did nothing, so its numbers would be the default's under another name (excluded)
NOOP  ran, but here it ends up with the same engine settings as another config, or the knob's
      behavioral probe found no evidence that it changed what the engine did (excluded)
SKIP  not applicable on this machine/model, with the reason

Behavioral evidence (`evidence` column). A flag the engine echoes back is not proof it did
anything, so every knob with an observable consequence has a probe (EVIDENCE below): graphs were
or weren't captured/replayed, torch.compile did or didn't run, prefix-cache hits went to zero,
drafts were accepted, weights / KV actually shrank, the KV pool has the asked block size. A probe
that finds nothing -> NOOP. Knobs without an observable consequence in this harness are marked
"state only" (their flag was read back, nothing more).

Composite configs (vllm_minimal, the ladder, vllm_optimized*) are rebuilt for the full run from
the components that passed, so their own check status is advisory.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .util import md_table, write_json

COMPILE_WARN_S = 1.0


def _check(op: str, want: str, got) -> bool:
    g = str(got).lower()
    if op == "is":
        return g == str(want).lower()
    if op == "has":
        return str(want).lower() in g
    if op == "not_has":
        return str(want).lower() not in g
    if op == "set":
        return g not in ("none", "", "nan", "false")
    return True


def _rows(df, cfg: str):
    return df[(df["config"] == cfg) & (df["bench_rc"].fillna(0) == 0)] if df is not None and len(df) else None


def _col_max(df, cfg: str, col: str, kind: str = "") -> float:
    r = _rows(df, cfg)
    if r is None or col not in r:
        return float("nan")
    if kind:
        r = r[r["kind"] == kind]
    v = r[col].dropna()
    return float(v.max()) if len(v) else float("nan")


def _num(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def _vllm_graphs(f, want: bool):
    got = _num(f.get("cudagraph_capture_s")) == _num(f.get("cudagraph_capture_s"))   # logged at all
    return got == want, ("captured CUDA graphs" if got else "no CUDA graph capture in the log")


def _vllm_compiled(f, want: bool):
    got = _num(f.get("compile_s")) > 0 or bool(f.get("compile_cached"))
    return got == want, ("torch.compile ran (or loaded its cache)" if got else "no torch.compile in the log")


def _pt_replays(df, cfg, want: bool):
    n = _col_max(df, cfg, "cuda_graph_replays")
    if n != n:
        return None, "graph replays not counted"
    return (n > 0) == want, f"{int(n)} CUDA graph replays in a measured window"


def _pt_graphs_added(df, cfg, base):
    """A 'CUDA graphs on' knob only does something if its base didn't replay graphs already
    (transformers 5.x continuous batching captures graphs by default)."""
    on, off = _col_max(df, cfg, "cuda_graph_replays"), _col_max(df, base, "cuda_graph_replays")
    if on != on:
        return None, "graph replays not counted"
    if off != off:
        return on > 0, f"{int(on)} CUDA graph replays per measured window ({base} not measured)"
    return on > 0 and off == 0, (f"{int(on)} CUDA graph replays per measured window vs {int(off)} for {base}"
                                 + (": the base already replays graphs" if off > 0 else ""))


def _pt_compiled(f, want: bool):
    n = f.get("compile_events")
    if n is None:
        return None, "compile events not counted"
    return (n > 0) == want, f"{n} torch.compile events"


def _smaller(f, base, key: str, ratio: float, what: str):
    x, b = _num(f.get(key)), _num(base.get(key))
    if x != x or b != b or not b:
        return None, f"{key} not reported"
    return x <= ratio * b, f"{what} {x:g} vs {b:g} for the baseline"


def _larger(f, base, key: str, ratio: float, what: str):
    x, b = _num(f.get(key)), _num(base.get(key))
    if x != x or b != b or not b:
        return None, f"{key} not reported"
    return x >= ratio * b, f"{what} {x:g} vs {b:g} for the baseline"


def _block_size(f, want: int):
    t, b = _num(f.get("kv_cache_tokens")), _num(f.get("kv_override_blocks"))
    if t != t or b != b or not b:
        return None, "pool blocks not reported"
    return round(t / b) == want, f"KV pool {int(t):,} tokens in {int(b):,} blocks = {t / b:g} tokens/block"


def _prefix_off(df, cfg, base):
    x, b = _col_max(df, cfg, "prefix_hit_rate", "prefix"), _col_max(df, base, "prefix_hit_rate", "prefix")
    r = _rows(df, cfg)
    ran_prefix = r is not None and "kind" in r and bool((r["kind"] == "prefix").any())
    if x != x and ran_prefix:
        x = 0.0           # caching off: vLLM exports no prefix-cache counters at all
    if x != x or b != b:
        return None, "prefix workload hit rates not measured"
    return x <= 0.01 and b > 0.05, f"prefix-cache hit rate {x:.0%} vs {b:.0%} for the baseline"


def _spec(df, cfg):
    x = _col_max(df, cfg, "spec_accept_rate")
    if x != x:
        return None, "no acceptance metrics"
    return x > 0, f"draft acceptance up to {x:.0%}"


# config -> probe(f, facts_all, df) -> (True | False | None, what was observed); None = couldn't probe
_VB, _PB = "vllm_default", "pt_sdpa"
EVIDENCE = {
    "enforce_eager": lambda f, F, d: (_vllm_graphs(f, False)[0] and not _vllm_compiled(f, True)[0],
                                      _vllm_graphs(f, False)[1] + ", " + _vllm_compiled(f, False)[1]),
    "cudagraph_none": lambda f, F, d: _vllm_graphs(f, False),
    "cudagraph_piecewise": lambda f, F, d: _vllm_graphs(f, True),
    "cudagraph_full_decode_only": lambda f, F, d: _vllm_graphs(f, True),
    "no_compile": lambda f, F, d: _vllm_compiled(f, False),
    "no_prefix_cache": lambda f, F, d: _prefix_off(d, "no_prefix_cache", _VB),
    "spec_ngram": lambda f, F, d: _spec(d, "spec_ngram"),
    "spec_draft": lambda f, F, d: _spec(d, "spec_draft"),
    "spec_eagle3": lambda f, F, d: _spec(d, "spec_eagle3"),
    "fp8_online": lambda f, F, d: _smaller(f, F.get(_VB, {}), "model_load_gib", 0.75, "weights GiB"),
    "fp8_nofuse": lambda f, F, d: _fusion(f, F),
    "fp8_ckpt": lambda f, F, d: _smaller(f, F.get(_VB, {}), "model_load_gib", 0.75, "weights GiB"),
    "w4a16": lambda f, F, d: _smaller(f, F.get(_VB, {}), "model_load_gib", 0.5, "weights GiB"),
    "kv_fp8": lambda f, F, d: (_larger(f, F.get(_VB, {}), "kv_natural_blocks", 1.6, "KV blocks that fit")
                               if f.get("kv_natural_blocks") else
                               _larger(f, F.get(_VB, {}), "kv_cache_tokens", 1.6, "KV tokens")),
    "gpu_mem_low": lambda f, F, d: _smaller(f, F.get(_VB, {}), "kv_cache_tokens", 0.95, "KV tokens"),
    "block_size_32": lambda f, F, d: _block_size(f, 32),
    "block_size_64": lambda f, F, d: _block_size(f, 64),
    "pt_compile_nograph": lambda f, F, d: (lambda c, g: (None if c[0] is None or g[0] is None else c[0] and g[0],
                                                         c[1] + ", " + g[1]))(_pt_compiled(f, True),
                                                                              _pt_replays(d, "pt_compile_nograph", False)),
    "pt_compile": lambda f, F, d: _pt_replays(d, "pt_compile", True),
    "pt_optimized": lambda f, F, d: (lambda g, q: (None if g[0] is None or q[0] is None else g[0] and q[0],
                                                   g[1] + ", " + q[1]))(_pt_replays(d, "pt_optimized", True),
                                                                        _smaller(f, F.get(_PB, {}), "weights_gib", 0.75, "weights GiB")),
    "pt_quant_int4": lambda f, F, d: _smaller(f, F.get(_PB, {}), "weights_gib", 0.5, "weights GiB"),
    "pt_cb_compile": lambda f, F, d: _pt_compiled(f, True),
    "pt_cb_graphs": lambda f, F, d: _pt_graphs_added(d, "pt_cb_graphs", "pt_cb"),
    # composite (graphs + async batching): it must replay graphs; whether graphs are the part that
    # differs from pt_cb_compile is the attribution's business (the base replays them by default)
    "pt_serve_optimized": lambda f, F, d: _pt_replays(d, "pt_serve_optimized", True),
}


def _fusion(f: dict, F: dict):
    """fp8_nofuse turns the quant-fusion passes off. They fuse an activation quantization into the
    norm / activation / attention before it, so on a weight-only FP8 path there is nothing to fuse;
    on W8A8 the pattern-match counts of a fresh compile say whether they did anything."""
    qp = str(f.get("quant_path") or "")
    if "weight-only" in qp:
        return False, f"{qp}: no activation quantization, so the quant-fusion passes have nothing to fuse"
    on, off = (F.get("fp8_online") or {}).get("fusion_quant_matches"), f.get("fusion_quant_matches")
    if on is None or off is None:
        return None, "quant-fusion matches not probed"
    return on > 0 and off == 0, f"quant-fusion pattern matches after a fresh compile: fp8_online {on}, fp8_nofuse {off}"


def evidence(name: str, f: dict, facts_all: dict, df) -> tuple:
    """(True/False/None, text); None with 'state only' when no probe exists for this knob."""
    probe = EVIDENCE.get(name) or (EVIDENCE.get("attn") if name.startswith("attn_") else None)
    if probe is None:
        return None, "state only"
    try:
        return probe(f, facts_all, df)
    except Exception as e:  # noqa: BLE001
        return None, f"probe failed: {type(e).__name__}"


def harness_fingerprint() -> str:
    """Hash of the harness code, stored with a check so `suite` never reuses a check made with
    different config definitions."""
    h = hashlib.sha1()
    for p in sorted(Path(__file__).resolve().parent.glob("*.py")):
        h.update(p.read_bytes())
    return h.hexdigest()[:12]


def write_checklist(run_dir: Path) -> dict:
    import pandas as pd

    from .vllm_runner import parse_server_log

    if not (run_dir / "summary.json").exists():
        raise SystemExit(f"[check] {run_dir} has no summary.json: nothing ran")
    summary = json.loads((run_dir / "summary.json").read_text())
    facts_all = summary.get("server_facts", {})
    for name, f in facts_all.items():             # re-parse logs with the current patterns
        log = run_dir / "server_logs" / f"{name}.log"
        if not name.startswith("pt_") and isinstance(f, dict) and log.exists():
            f.update(parse_server_log(log))
    df = pd.read_csv(run_dir / "results_all.csv") if (run_dir / "results_all.csv").exists() else None
    rows, passed, failed = [], {"vllm": [], "pytorch": []}, []
    # facts this engine version never prints (e.g. async_scheduling in vLLM 0.32's config dump)
    reported = {k for f in facts_all.values() if isinstance(f, dict) for k, v in f.items() if v is not None}
    cfgs = {c["name"]: c for c in summary["configs"]}
    for name in list(cfgs) + [n for n in summary.get("skipped", {}) if n not in cfgs]:
        c = cfgs.get(name, {})
        engine = c.get("engine") or ("pytorch" if name.startswith("pt_") else "vllm")
        composite = bool(c.get("components")) or c.get("tier") in ("ladder", "optimized", "baseline") and engine == "vllm"
        f = facts_all.get(name, {})
        skip = summary.get("skipped", {}).get(name)
        sub = df[df["config"] == name] if df is not None and len(df) else None
        n_ok = int(((sub["bench_rc"].fillna(0) == 0) & sub["output_throughput"].notna()).sum()) \
            if sub is not None and len(sub) and "output_throughput" in sub else 0
        n_all = int(sub["workload"].nunique()) if sub is not None and len(sub) else 0
        n_ok_wl = int(sub[(sub["bench_rc"].fillna(0) == 0)]["workload"].nunique()) if n_all else 0
        knob, detail = "–", ""
        ok_ev, ev = None, "–"
        if skip:
            status, detail = "SKIP", skip
        elif f.get("status") != "ok":
            status, detail = "FAIL", str(f.get("error") or "no facts (did it run?)")[:140]
        elif n_all == 0 or n_ok_wl < n_all:
            bad = sub[sub["bench_rc"].fillna(0) != 0] if n_all else None
            status = "FAIL"
            detail = str(bad["bench_error"].iloc[0])[:140] if bad is not None and len(bad) else "no workload rows"
            if bad is not None and len(bad) and bad["bench_error"].astype(str).str.startswith("OOM").all():
                status, detail = "WARN", f"OOM on {len(bad)} workload(s) (a result, not a failure): {detail[:80]}"
        else:
            status = "PASS"
            verify = c.get("verify") or []
            bad = [(k, want, f.get(k), what) for k, op, want, what in verify
                   if f.get(k) is not None and not _check(op, want, f.get(k))]
            unread = [(k, what) for k, op, want, what in verify if f.get(k) is None and k in reported]
            dup = c.get("same_as")
            other = facts_all.get(dup[0], {}) if dup else {}
            if f.get("cb_dropped"):
                status, knob = "FAIL", "✗"
                detail = f"transformers doesn't accept {', '.join(f['cb_dropped'])}: the knob can't apply"
            elif bad:
                k, want, got, what = bad[0]
                status, knob, detail = "FAIL", "✗", f"knob not applied: expected {what}, engine reported {k}={got}"
            elif dup and other.get("status") == "ok" and all(
                    f.get(k) is not None and f.get(k) == other.get(k) for k in dup[1]):
                status, knob = "NOOP", "="
                detail = (f"same engine settings as {dup[0]} here ({', '.join(f'{k}={f.get(k)}' for k in dup[1])}): "
                          f"its numbers would duplicate {dup[0]}'s")
            elif verify and unread:
                status, knob = "WARN", "?"
                detail = "couldn't read back " + ", ".join(f"`{k}` ({w})" for k, w in unread[:2])
            elif verify:
                knob = "✓ " + "; ".join(v[3] for v in verify[:3])
            elif f.get("resolved"):
                knob = f.get("resolved")
            ok_ev, ev = evidence(name, f, facts_all, df)
            if status in ("PASS", "WARN") and ok_ev is False:
                status, knob = "NOOP", "∅"
                detail = f"no behavioral evidence the knob did anything: {ev}"
            if status == "PASS" and (f.get("compile_s_in_measure") or 0) >= COMPILE_WARN_S:
                status, detail = "WARN", (f"torch.compile still compiling inside the measured window "
                                          f"({f.get('compiles_in_measure')} compiles, {f.get('compile_s_in_measure', 0):.0f}s)")
        if status in ("PASS", "WARN"):
            passed[engine].append(name)
        elif status in ("FAIL", "NOOP") and not composite:
            failed.append(name)
        if ok_ev is True:
            ev = "✓ " + ev
        elif ok_ev is None and ev not in ("state only", "–"):
            ev = "? " + ev
        rows.append(dict(config=name, engine=engine, tier=c.get("tier", "–"), status=status,
                         workloads=f"{n_ok_wl}/{n_all}" if n_all else "–", knob=knob, evidence=ev, detail=detail))
        _ = n_ok

    counts = {s: sum(1 for r in rows if r["status"] == s) for s in ("PASS", "WARN", "FAIL", "NOOP", "SKIP")}
    t = pd.DataFrame(rows).set_index("config")
    md = [f"# Functional check — `{run_dir.name}`\n",
          f"{summary.get('model')} · {summary.get('environment', {}).get('hardware', {}).get('describe', '')}\n",
          f"**{counts['PASS']} pass · {counts['WARN']} warn · {counts['FAIL']} fail · {counts['NOOP']} no-op · "
          f"{counts['SKIP']} skip**\n", __doc__.split("\n\n", 1)[1].replace("\n", "  \n"), md_table(t, index_name="config")]
    (run_dir / "check.md").write_text("\n".join(md))
    write_json(run_dir / "check_passed.json", {**passed, "failed_components": failed, "harness": harness_fingerprint()})
    icon = {"PASS": "ok  ", "WARN": "warn", "FAIL": "FAIL", "NOOP": "noop", "SKIP": "skip"}
    print(f"\n[check] {run_dir.name}: {counts['PASS']} pass, {counts['WARN']} warn, {counts['FAIL']} fail, "
          f"{counts['NOOP']} no-op, {counts['SKIP']} skip")
    for r in rows:
        print(f"  {icon[r['status']]}  {r['config']:<28} {r['workloads']:>5}  "
              f"{(r['detail'] or (r['knob'] if r['knob'] != '–' else ''))[:100]}")
    print(f"[check] wrote {run_dir / 'check.md'}")
    return passed


# ----------------------------------------------------------------------------
# handoff gate: one PASS/FAIL line per acceptance item, so a check run says whether to proceed
# ----------------------------------------------------------------------------

def handoff_gate(run_dir: Path, quiet: bool = False) -> list[tuple[str, str, str]]:
    """The acceptance items for starting a long run on this card, from the check run's own files.
    Writes gate.md and prints `[gate] PASS|FAIL|INFO  item: detail`. Returns the rows."""
    import pandas as pd

    from . import quality
    from .vllm_runner import backend_switches

    s = json.loads((run_dir / "summary.json").read_text())
    an = json.loads((run_dir / "analysis.json").read_text()) if (run_dir / "analysis.json").exists() else {}
    facts = s.get("server_facts", {})
    ar = s.get("arch") or {}
    rows: list[tuple[str, str, str]] = []

    def add(item, ok, detail):
        rows.append((item, "INFO" if ok is None else "PASS" if ok else "FAIL", detail))

    rep = (run_dir / "report.md").read_text() if (run_dir / "report.md").exists() else ""
    add("arch choices recorded (summary.json + report header)", bool(ar) and "Architecture-dependent choices" in rep,
        f"sm_{str(ar.get('compute_capability')).replace('.', '')}, FP8 compute {ar.get('fp8_compute')}" if ar else "missing")
    # FP8 path labels match what the card should do
    fp8 = {n: (facts.get(n) or {}).get("quant_path") for n in ("fp8_online", "fp8_ckpt", "vllm_lad_fp8", "vllm_optimized")
           if (facts.get(n) or {}).get("status") == "ok"}
    want = "W8A8" if ar.get("fp8_compute") else "weight-only (Marlin"
    bad = {n: p for n, p in fp8.items() if not p or want not in p}
    add(f"vLLM FP8 labeled by the path taken (expect {'FP8 W8A8' if ar.get('fp8_compute') else 'FP8 weight-only (Marlin)'})",
        bool(fp8) and not bad, "; ".join(f"{n}: {p}" for n, p in fp8.items()) or "no FP8 config ran")
    # fp8_nofuse
    ev = (an.get("evidence") or {}).get("fp8_nofuse")
    noop = "fp8_nofuse" in ((an.get("pairs") or {}).get("noop_configs") or {}) or \
        "fp8_nofuse" in ((an.get("pairs") or {}).get("no_evidence") or {})
    if ar.get("fp8_compute"):
        probed = (facts.get("fp8_nofuse") or {}).get("fusion_matches") is not None and \
            (facts.get("fp8_online") or {}).get("fusion_matches") is not None
        add("fp8_nofuse probe ran (sm_89+: quant-fusion matches)", probed,
            (ev[1] if ev else "no evidence recorded") + (" -> NOOP" if noop else " -> fusion active"))
    else:
        add("fp8_nofuse is NOOP below sm_89", noop, ev[1] if ev else "no evidence recorded")
    # pt_optimized
    rule = an.get("pt_optimized_rule") or {}
    pq = (facts.get("pt_optimized") or {}).get("quant_config")
    if rule:
        # the rule must have had c>=2 points to judge: "restricted" because nothing was measured is a FAIL
        add("pt_optimized: quant named and >= pt_compile at c>=2, or restricted to c=1",
            bool(pq) and bool(rule.get("points")) and (rule.get("beats_pt_compile_c2plus") or rule.get("restrict_c1")),
            f"{pq}: " + ("kept" if rule.get("keep") else "restricted to c=1") + f" ({rule.get('why')}); x vs pt_compile: "
            + ", ".join(f"c{p['concurrency']} {p['x_vs_pt_compile']:.2f}" for p in rule.get("points", [])))
        probe = (facts.get("pt_optimized") or {}).get("quant_probe") or {}
        cands = ar.get("pt_quant_candidates") or [ar.get("pt_quant")]
        # the arch's first choice, or a later candidate after the compile probe recorded why it skipped the earlier ones
        idx = cands.index(pq) if pq in cands else -1
        add(f"pt_optimized quant: first of {', '.join(cands)} that runs compiled decode shapes",
            idx == 0 or (idx > 0 and len(probe.get("skipped") or []) == idx),
            f"{pq}" + (f" (skipped: {'; '.join(probe['skipped'])})" if probe.get("skipped") else ""))
    else:
        add("pt_optimized measured", False, "no pt_optimized result")
    # every config measured: a config whose every row failed is a broken config, not a result
    res_p = run_dir / "results.csv"
    if res_p.exists():
        rs = pd.read_csv(res_p)
        dead = []
        for cname, g in rs.groupby("config"):
            if not (g["status"] == "ok").any():
                err = next((str(e) for e in g.get("bench_error", pd.Series(dtype=str)).dropna() if str(e)), "")
                dead.append(f"{cname} ({err[:120]})" if err else cname)
        add("every config has measured rows (none failed on every workload)", not dead,
            "; ".join(dead) or f"{rs['config'].nunique()} configs")
    # backend switches paired
    sw = backend_switches(s)
    tw = {(t["off"], t["on"]): t for t in s.get("backend_twins") or []}
    raw = run_dir / "raw"
    unpaired = [f"{o}->{n}" for o, n, _ in sw if (o, n) not in tw or (facts.get(tw[(o, n)]["twin"]) or {}).get("status") != "ok"
                or quality.load(raw, tw[(o, n)]["twin"]) is None]
    add("every backend-switching comparison has a same-backend bf16 base (speed + quality)", not unpaired,
        (f"{len(sw)} switches: " + "; ".join(f"{o}->{n} via {tw[(o, n)]['twin']}" for o, n, _ in sw if (o, n) in tw))
        + (f"; unpaired: {', '.join(unpaired)}" if unpaired else ""))
    add("FP8 KV resolved attention backend", None,
        f"kv_fp8: {(facts.get('kv_fp8') or {}).get('attention_backend', '?')}, vllm_default: "
        f"{(facts.get('vllm_default') or {}).get('attention_backend', '?')}")
    # quality
    qd = quality.load(raw, quality.BASELINE) or {}
    fl = quality.compare(raw, quality.BASELINE, base=quality.BASELINE) if qd else None
    add("agreement self-floor at c=1 reported", bool(fl) and qd.get("agree_concurrency") == 1 and "agreement_ids_repeat" in qd,
        f"vllm_default vs itself at c={qd.get('agree_concurrency')}: exact {fl['exact_match_share']:.0%}, first divergence "
        f"{fl['mean_first_divergence']:.0f}/128" if fl else "missing")
    # every vLLM quality pass must start from an empty prefix cache (the text workloads share the
    # agreement prompts, and a cache hit changes greedy outputs); the run-twice floor confirms it worked
    no_reset = []
    for qp in sorted((raw / "quality").glob("*.json")) if (raw / "quality").exists() else []:
        if qp.stem.startswith("pt_"):
            continue
        qj = quality.load(raw, qp.stem) or {}
        if qj.get("cache_reset_first") is not True:
            no_reset.append(qp.stem)
    okr = bool(fl) and not no_reset and fl["exact_match_share"] >= 0.98
    add("every vLLM quality pass started from an empty prefix cache (run-twice floor ~100%)", okr,
        (f"run-twice floor {fl['exact_match_share']:.0%}" if fl else "no vllm_default quality")
        + (f"; no confirmed reset: {', '.join(no_reset)}" if no_reset else ""))
    # cross-compile floor: vllm_default vs attn_<its backend>, the same config compiled on its own server.
    # Inductor picks reduction block sizes by timing, so separate compiles can round differently; exact
    # agreement between configs is read against this floor (context, not gated)
    from .results import xcompile_floor
    xc = xcompile_floor(raw, facts)
    add("cross-compile agreement floor (same config, separate compile)", None,
        f"vllm_default vs {xc['config']}: exact {xc['exact_match_share']:.0%}, first divergence "
        f"{xc['mean_first_divergence']:.0f}/128" if xc else "not measured (no attn_<default backend> quality pass)")
    qc = pd.read_csv(run_dir / "quality.csv") if (run_dir / "quality.csv").exists() else None
    n_ok = qc is not None and len(qc) and int(qc["gsm8k_n"].min()) == 1315 and qc["gsm8k_ci_lo"].notna().any()
    add("GSM8K on 1,315 questions with paired CIs", bool(n_ok),
        (f"{len(qc)} configs, n={int(qc['gsm8k_n'].min())}..{int(qc['gsm8k_n'].max())}; vllm_default flips between identical "
         f"runs: {qd.get('gsm8k_flips', '?')}; flagged: " + (", ".join(qc[qc['flag'].fillna('') != '']['config']) or "none"))
        if qc is not None and len(qc) else "no quality.csv")
    # floors, clocks, drift
    f0 = ((an.get("floors") or {}).get("output_throughput") or {}).get("floor", 0)
    add("throughput noise floor >= 3%", f0 >= 0.03 - 1e-9, f"{f0:.1%}")
    ck = pd.read_csv(run_dir / "clocks.csv") if (run_dir / "clocks.csv").exists() else None
    add("GPU clock/temperature logging present", ck is not None and len(ck) > 0,
        f"{len(ck)} cells, typical SM {ck['typical_sm_clock_mhz'].iloc[0]:.0f} MHz, max {ck['temp_max_c'].max():.0f} C, "
        f"{int(ck['clock_drop'].sum())} flagged" if ck is not None and len(ck) else "no clocks.csv")
    dr = (an.get("drift") or {}).get("probes") or []
    add("drift re-measure exercised", bool(dr) and all(p.get("n") for p in dr),
        f"{len(dr)} probes, max throughput drift {((an.get('drift') or {}).get('max_abs') or {}).get('output_throughput', float('nan')):.1%}"
        if dr else "no probes (pass --drift-every N)")
    # integrity
    it = pd.read_csv(run_dir / "integrity.csv") if (run_dir / "integrity.csv").exists() else None
    if it is not None and len(it):
        add("prompt hashes match on every workload", bool(it["prompt_hash_ok"].all()),
            f"{int(it['prompt_hash_ok'].sum())}/{len(it)} workloads")
        add("0 in-flight (Little's law) violations", int(it["littles_violations"].sum()) == 0,
            f"{int(it['littles_violations'].sum())} violations")
        allr = pd.read_csv(run_dir / "results_all.csv", low_memory=False)
        okr = allr[(allr["bench_rc"].fillna(0) == 0) & allr["output_throughput"].notna()]
        add("outputs saved for every measured row", int(okr["outputs_saved"].fillna(0).sum()) == len(okr),
            f"{int(okr['outputs_saved'].fillna(0).sum())}/{len(okr)} rows")
    else:
        add("integrity checks", False, "no integrity.csv")
    add("KV pool and reference workload chosen", bool((an.get("reference") or {}).get("label")),
        f"KV pool {s.get('kv_pool_tokens') or 'own'} tokens ({s.get('kv_pool_why', '-')}); reference "
        f"{(an.get('reference') or {}).get('label')}; max_model_len {s.get('max_model_len')}")
    fails = [r for r in rows if r[1] == "FAIL"]
    lines = [f"# Handoff gate: `{run_dir.name}`\n", "**" + ("PROCEED" if not fails else f"STOP: {len(fails)} FAIL") + "**\n",
             "| result | item | detail |", "|---|---|---|"] + [f"| {r} | {i} | {d} |" for i, r, d in rows]
    (run_dir / "gate.md").write_text("\n".join(lines) + "\n")
    if not quiet:
        print()
        for i, r, d in rows:
            print(f"[gate] {r:<4}  {i}: {d}")
        print(f"[gate] {'PROCEED: every item passed' if not fails else f'STOP: {len(fails)} item(s) failed'} "
              f"({run_dir / 'gate.md'})")
    return rows
