"""PyTorch side orchestrator: one worker process per config (see torch_worker.py), crash
recovery, and the same row files / summary facts as the vLLM side."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

from . import sampling, sweep
from .configs import Config, select_workloads
from .hardware import Hardware
from .models import derived
from .results import aggregate, base_row, write_row
from .util import drop_page_cache, read_row
from .torch_worker import EXIT_RESTART
from .vllm_runner import explain_failure
from .workloads import Workload


def _has(mod: str) -> bool:
    return importlib.util.find_spec(mod) is not None


def fake_mode() -> bool:
    return os.environ.get("LLMBENCH_FAKE_TORCH") == "1"


def apply_skips(cfgs: list[Config], a: argparse.Namespace, hw: Optional[Hardware], has_c1: bool) -> None:
    """Set cfg.skip for PyTorch configs this environment can't run, with the reason."""
    fake = fake_mode()
    no_acc = None
    if not fake and a.device == "cuda" and not _has("accelerate"):
        if a.tp > 1:
            no_acc = "multi-GPU loading needs accelerate (./run.sh setup)"
        elif hw is not None and hw.unified:
            no_acc = ("unified memory needs accelerate to load straight to the GPU; the CPU->GPU path holds "
                      "two copies (./run.sh setup)")
    has_cb = fake
    if not fake:
        try:
            from transformers import GenerationMixin
            has_cb = hasattr(GenerationMixin, "init_continuous_batching")
        except Exception:  # noqa: BLE001
            has_cb = False
    draft = (derived(a.model, "draft") or {}).get("model")
    for c in cfgs:
        pt = c.pt
        skip = no_acc
        if skip:
            pass
        elif pt.get("quant") and not fake and not _has("torchao"):
            skip = "torchao not installed (./run.sh setup)"
        elif pt.get("quant") == "int4" and not fake and not _has("mslk"):
            skip = "torchao int4 needs the mslk package (try: uv pip install mslk)"
        elif pt.get("kernels") and not fake and not _has("kernels"):
            skip = "the `kernels` package isn't installed (uv pip install kernels)"
        elif pt.get("assisted") and not draft:
            skip = "no draft model for this model family"
        elif pt.get("assisted") and not has_c1:
            skip = "needs a concurrency-1 workload"
        elif pt.get("mode") == "cb" and not has_cb:
            skip = "transformers has no continuous batching (needs v5.8+)"
        elif pt.get("compile") and a.tp > 1:
            skip = "compile path is single-GPU here (multi-GPU uses device_map='auto' layer split)"
        c.skip = c.skip or skip


def alloc_env() -> dict:
    """Expandable segments: fewer fragmentation OOMs when weights are rewritten in place
    (torchao quantization) on a GPU with little headroom. A user-set allocator config wins."""
    if os.environ.get("PYTORCH_CUDA_ALLOC_CONF") or os.environ.get("PYTORCH_ALLOC_CONF"):
        return {}
    return {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}


def _next_rep(raw: Path, c: Config, w: Workload) -> int:
    reps = [int(f.name.rsplit("__r", 1)[1].split(".")[0]) for f in raw.glob(f"{c.name}__{w.name}__r*.row.json")]
    return max(reps, default=-1) + 1


def _crash_row(c: Config, w: Workload, model: str, rc: int, why: str, rep: int, gpus: int) -> dict:
    hint = " (signal 9: likely host OOM-kill)" if rc in (-9, 137) else ""
    row = base_row(c, w, model, rep, gpus)
    row.update(bench_rc=1.0, bench_error=f"{why}: exit {rc}{hint}", preemptions=float("nan"),
               prefix_hit_rate=float("nan"), spec_accept_rate=float("nan"))
    return row


def run_pytorch(a: argparse.Namespace, run_dir: Path, cfgs: list[Config], wls: list[Workload], summary: dict,
                save_summary, targets: Optional[dict[str, dict[str, int]]] = None) -> None:
    raw = run_dir / "raw"
    logs = run_dir / "server_logs"
    raw.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    hw = a.hw
    ref_t = tuple(summary["reference"])
    kv = (summary.get("server_facts", {}).get("vllm_default") or {}).get("kv_cache_tokens")
    kv_tokens = a.kv_tokens or int(summary.get("kv_pool_tokens") or 0) or (int(kv) if kv else 0)
    if kv_tokens and targets is None:
        print(f"[pytorch] continuous-batching KV pool: {kv_tokens:,} tokens"
              + (" (the run's fixed pool, same as every vLLM config)" if summary.get("kv_pool_tokens") else
                 " (matched to the vLLM default)"))
    draft = (derived(a.model, "draft") or {}).get("model", "")
    plan = []
    for c in cfgs:
        if targets is not None:      # retry: exactly the planned points (the run's workload filter isn't stored)
            want = targets.get(c.name, {})
            cw = [w for w in wls if w.name in want or "*" in want]
        else:
            cw = select_workloads(c, wls, ref_t, a.all_workloads)
        cw = [w for w in cw if not (c.pt.get("assisted") and w.concurrency != 1)]
        rule = summary.get("pt_optimized_rule") or {}
        if c.name == "pt_optimized" and rule.get("restrict_c1") and targets is None:
            # this card's check run: the quant lost to pt_compile at c>=2 or failed the quality gate
            cw = [w for w in cw if w.concurrency == 1]
            print(f"[pytorch] pt_optimized restricted to c=1 on this card ({rule.get('why')}); "
                  "pt_compile is the static-path optimized anchor at c>1")
        if cw:
            plan.append((c, cw))
    policy = sampling.Policy(a.min_repeats, a.max_repeats, a.target_cv)
    eta = sampling.ETA(sum(sampling.cell_policy(policy, c, w).min_repeats for c, cw in plan for w in cw) + len(plan))
    print(f"\n[pytorch] {'retry' if targets is not None else 'sweep'}: {len(plan)} configs -> {run_dir}\n")

    def config_done(c: Config, cwls: list[Workload]) -> bool:
        """Enough good repeats everywhere. An OOM row doesn't count, so a resumed run retries OOMs
        once (they may have come from a since-fixed memory leak)."""
        rows_now = sweep.load_rows(raw, c.name, cwls)
        by_name = {x.name: x for x in wls}
        for w in cwls:
            if any(sweep.is_skip_row(r) for r in rows_now.get(w.name, [])) or sweep.skip_reason(w, rows_now, by_name):
                continue
            have = []
            for f in raw.glob(f"{c.name}__{w.name}__r*.row.json"):
                try:
                    r = read_row(f)
                    if r is not None:
                        have.append(r)
                except Exception:  # noqa: BLE001
                    pass
            if have and all(str(r.get("bench_error", "")).startswith("OOM: static batch") for r in have):
                continue          # computed up front from the KV size: retrying can't change it
            if sampling.need_more(have, len(have), sampling.cell_policy(policy, c, w)):
                return False
        # the quality baseline / quantized configs need their quality pass too (crashed, or moved aside)
        from . import quality
        if getattr(a, "quality", True) and not fake_mode() and (c.name == "pt_sdpa" or c.pt.get("quant")) \
                and c.pt.get("mode", "generate") == "generate" and not c.pt.get("assisted") \
                and quality.load(raw, c.name) is None:
            return False
        return True

    for i, (c, cwls) in enumerate(plan, 1):
        print(f"=== [{i}/{len(plan)}] {c.name}  ({c.tier}: {c.knob})  {eta}", flush=True)
        if targets is None and a.resume and config_done(c, cwls):
            print("  all results present, reusing (no model load)")
            eta.tick()
            continue
        log = logs / f"{c.name}.log"
        fpath = raw / f"{c.name}__facts.json"
        fpath.unlink(missing_ok=True)
        gpus = a.tp if a.device == "cuda" else 1
        if targets is None and not a.resume:              # fresh results for this config
            for w in cwls:
                for f in raw.glob(f"{c.name}__{w.name}__r*.row.json"):
                    f.unlink()
        elif targets is not None:                          # retry: failed repeats are replaced
            ret = raw / "retired"
            for w in cwls:
                for f in raw.glob(f"{c.name}__{w.name}__r*.row.json"):
                    r = read_row(f)
                    if r is None:
                        continue
                    if not sampling.good(r) and not str(r.get("bench_error", "")).startswith("OOM"):
                        ret.mkdir(exist_ok=True)
                        f.replace(ret / f.name)
        todo = list(cwls)

        def n_rows(w: Workload) -> int:
            return len(list(raw.glob(f"{c.name}__{w.name}__r*.row.json")))

        start_rows = {w.name: n_rows(w) for w in cwls}     # progress is measured against this session
        session = f"{c.name}@{time.strftime('%Y%m%dT%H%M%S')}"     # one per config run, crash restarts included
        t0, attempt, idle, crashes, rc = time.perf_counter(), 0, 0, [], 0
        n_before = len(list(raw.glob(f"{c.name}__*.row.json")))
        with open(log, "a" if targets is not None else "w") as lf:
            while todo:
                attempt += 1
                if hw is not None and hw.unified and a.device == "cuda":
                    drop_page_cache()   # unified memory: cached safetensors compete with CUDA allocations
                tgt = {w.name: targets[c.name].get(w.name, targets[c.name].get("*", 1)) for w in todo} \
                    if targets is not None else None
                cmd = [sys.executable, "-m", "llmbench.torch_worker", "--config-json", json.dumps(c.to_dict()),
                       "--run-dir", str(run_dir), "--model", a.model, "--dtype", a.dtype, "--tp", str(a.tp),
                       "--workloads-json", json.dumps([w.to_dict() for w in todo]),
                       "--max-batches", str(a.max_batches), "--seed", str(a.seed), "--draft-model", draft,
                       "--device", a.device, "--kv-tokens", str(kv_tokens or 0),
                       "--min-repeats", str(a.min_repeats), "--max-repeats", str(a.max_repeats),
                       "--target-cv", str(a.target_cv), "--session-id", session,
                       *([] if getattr(a, "quality", True) else ["--no-quality"]),
                       "--retry-round", str(int(getattr(a, "retry_round", 0) or 0)),
                       "--smi-ids", ",".join(a.hw.smi_ids(c.gpus(a.tp))) if getattr(a, "hw", None) is not None
                       and not a.hw.unified else ""]
                if tgt is not None:
                    cmd += ["--targets-json", json.dumps(tgt)]
                if a.slo:
                    cmd += ["--slo", a.slo]
                if a.profile and targets is None:
                    cmd += ["--profile"]
                lf.write(f"\n### attempt {attempt}: {len(todo)} workloads\n")
                pkg_root = str(Path(__file__).resolve().parent.parent)
                env = {**os.environ, "TOKENIZERS_PARALLELISM": "false", **alloc_env(),
                       "PYTHONPATH": pkg_root + os.pathsep + os.environ.get("PYTHONPATH", "")}
                proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
                try:
                    for line in proc.stdout:             # tee: progress lines to console, everything to the log
                        lf.write(line)
                        if line.startswith("PT| "):
                            print("  " + line[4:], end="", flush=True)
                            if " r" in line and " out=" in line or "OOM" in line:
                                eta.tick()
                    rc = proc.wait()
                except BaseException:                    # Ctrl-C / kill: don't leave the worker on the GPU
                    proc.kill()
                    proc.wait()
                    raise
                lf.flush()

                def finished(w: Workload) -> bool:
                    return n_rows(w) > start_rows[w.name]

                done = [w for w in todo if finished(w)]
                if rc == 0:
                    break
                if rc == EXIT_RESTART:      # the worker hit a real OOM and wants a clean GPU
                    todo = [w for w in todo if not finished(w)]
                    idle = 0
                    continue
                # A hard crash (host OOM-kill, CUDA context poisoned, segfault) lost the workload in flight.
                # Record it as failed and continue the rest in a fresh process.
                todo = [w for w in todo if not finished(w)] if targets is None else \
                    [w for w in todo if w not in done]
                if not todo:
                    break
                idle = 0 if done else idle + 1
                if idle >= 2:
                    for w in todo:
                        crashes.append(w.name)
                        write_row(raw, _crash_row(c, w, a.model, rc, "gave up after repeated crashes", _next_rep(raw, c, w), gpus))
                    break
                w = todo.pop(0)
                crashes.append(w.name)
                write_row(raw, _crash_row(c, w, a.model, rc, "worker crashed on this workload", _next_rep(raw, c, w), gpus))
                print(f"  {w.label:<34} worker crashed (exit {rc}); continuing in a fresh process", flush=True)
        eta.tick()
        facts = json.loads(fpath.read_text()) if fpath.exists() else \
            dict(status="failed", error=f"worker exited {rc} before writing facts")
        facts["session_id"] = session
        if crashes:
            facts["crashed_workloads"] = crashes
        if targets is not None:
            facts["retried"] = True
        if facts.get("status") != "ok":
            print(f"  !! {facts.get('error')}  (log: {log})")
            print(explain_failure(log))
        n_after = len(list(raw.glob(f"{c.name}__*.row.json")))
        print(f"  ({time.perf_counter() - t0:.0f}s, {n_after - n_before} new rows)")
        summary["server_facts"][c.name] = facts
        save_summary()
        aggregate(run_dir)
