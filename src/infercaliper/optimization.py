"""Run deterministic search plans against the guarded Stage 3 sampler."""

import hashlib
import json
import shlex
import sqlite3
import time
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

from . import baseline, hardware, search
from . import experiments as journal
from .backend import LlamaBench
from .config import BackendError, ConfigError
from .gguf import GGUF
from .measurements import Record, compare_rates, configuration, distribution, summarize
from .workloads import Trial, Workload

PEAKS = {
    "ram": "system_ram_unavailable_bytes",
    "used_bytes": "device_vram_used_bytes",
    "temperature_c": "gpu_temperature_c",
}


class Stop(Exception):
    pass


class Session:
    def __init__(
        self,
        db: sqlite3.Connection,
        path: Path,
        backend: Path | None,
        w: Workload,
        plan: Record,
        resume: str | None,
    ):
        host = hardware.LocalHardware().detect()
        self.model = GGUF().inspect(path)
        self.bench = LlamaBench(backend)
        self.caps = self.bench.capabilities()
        self.mode = baseline.device_mode(self.bench, self.caps)
        self.cuda = plan["cuda"]
        self.spec = baseline.manifest(
            host, self.model, self.caps, w, "backend-default", self.mode, self.cuda
        )
        self.spec["compatibility"]["optimization"] = plan
        self.db = db
        self.key = journal.start(db, self.spec, resume)
        rows = journal.attempts(db, self.key)
        self.done = {r["position"]: r for r in rows if r["status"] != "interrupted"}
        spent = sum(r.get("elapsed_seconds", 0) for r in rows)
        for r in rows:
            if "elapsed_seconds" not in r:
                spent += max(
                    0,
                    (
                        datetime.now(UTC) - datetime.fromisoformat(r["started"])
                    ).total_seconds(),
                )
        self.deadline = time.monotonic() + w.max_seconds - spent
        self.position = 0
        self.base: Record = {}
        self.plan = plan
        self.host = host
        self.w = w
        self.commands: dict[str, list[str]] = {}

    def sample(self, t: Trial, tag: Record, delta: Record) -> Record:
        pos = self.position
        self.position += 1
        if pos in self.done:
            row = self.done[pos]
            if any(row.get(k) != v for k, v in tag.items()) or (
                row["phase"],
                row["repetition"],
                row["kind"],
                row["tokens"],
                row["depth"],
            ) != (t.phase, t.repetition, t.kind, t.tokens, t.depth):
                raise ConfigError("Search replay diverged.")
            return row
        start = time.monotonic()
        if start >= self.deadline:
            raise Stop("Duration budget exhausted.")
        attempt = journal.begin(self.db, self.key, pos, t, design=tag)
        obs: Record = {}
        status, reason = "ok", None
        try:
            baseline.measure(
                self.bench,
                self.caps,
                self.model,
                self.w,
                t,
                self.deadline,
                self.mode,
                False,
                self.cuda,
                obs,
                extra=search.arguments(delta),
                limits=self.plan["limits"],
            )
            actual = configuration(obs["raw"])
            if self.base and journal.encode(actual) != journal.encode(
                self.base | delta
            ):
                raise BackendError(
                    "Reported configuration differs from requested settings."
                )
        except KeyboardInterrupt:
            status, reason = "interrupted", "Cancelled."
        except (BackendError, ConfigError) as err:
            reason = str(err)
            status = (
                "infeasible"
                if isinstance(err, baseline.Infeasible)
                or "out of memory" in reason.lower()
                else "failed"
            )
        obs["elapsed_seconds"] = time.monotonic() - start
        journal.finish(
            self.db, self.key, attempt, status, obs, reason, terminal=status != "failed"
        )
        if status == "interrupted":
            raise KeyboardInterrupt
        if status == "infeasible" or time.monotonic() >= self.deadline:
            self.failure = dict(tag, classification=status, reason=reason)
            raise Stop(reason or "Duration budget exhausted.")
        return dict(
            obs, id=attempt, status=status, reason=reason, phase=t.phase, kind=t.kind
        )

    def evaluate(self, arm: str, index: int, delta: Record, confirm: bool) -> Record:
        tag = {"arm": arm, "index": index, "settings": delta, "confirmation": confirm}
        rows: list[Record] = []
        for t in self.w.schedule():
            if not confirm and t.phase == "holdout":
                break
            r = self.sample(t, tag, delta)
            if r["status"] != "ok":
                return dict(
                    tag, classification=r["status"], reason=r["reason"], score=None
                )
            if not self.base:
                self.base = configuration(r["raw"])
            rows.append(r)
            self.commands[t.kind] = baseline.command(
                self.caps, self.model, t, self.w, False
            ) + search.arguments(delta)
        summary = summarize(rows, "complete")
        peaks = baseline.observed_peaks(rows)
        measured = summary["backend"]["measurement"]
        objective = self.plan["objective"]
        times = {k: v["backend_seconds"]["median"] for k, v in measured.items()}
        cost = sum(times.values())
        samples = {
            phase: [
                baseline.observed_peaks([r])[PEAKS["ram"]]
                for r in rows
                if r["phase"] == phase
            ]
            for phase in ("measurement", "holdout")
        }
        memory = {
            phase: distribution(values)
            for phase, values in samples.items()
            if values and None not in values
        }
        ram = peaks[PEAKS["ram"]] if len(memory) == 1 + int(confirm) else None
        score = {
            "decode": measured["decode"]["tokens_per_second"]["median"],
            "prefill": measured["prefill"]["tokens_per_second"]["median"],
            "time": -cost,
            "ram": -ram if ram is not None else None,
        }[objective]
        state, reason = "feasible", None
        limits = self.plan["limits"]
        if (objective == "ram" and ram is None) or any(
            baseline.observed_peaks([r])[PEAKS[k]] is None
            for k in limits
            for r in rows
            if r["phase"] != "warmup"
        ):
            state, reason = "inconclusive", "Missing in-run telemetry."
        if self.plan["max_step"] and any(
            r["backend_seconds"] > self.plan["max_step"]
            for r in rows
            if r["phase"] != "warmup"
        ):
            state, reason = "infeasible", "Backend step duration exceeded."
        if (
            confirm
            and state == "feasible"
            and (summary["stability"] != "stable" or score is None)
        ):
            state, reason = "inconclusive", "Unstable or insufficient measurements."
        return dict(
            tag,
            classification=state,
            reason=reason,
            score=score if state == "feasible" else None,
            summary=summary,
            peaks=peaks,
            ram=ram,
            memory=memory,
            time=cost,
            decode=times["decode"],
            prefill=times["prefill"],
            commands=self.commands.copy(),
            powershell={
                kind: "& " + " ".join("'" + s.replace("'", "''") + "'" for s in args)
                for kind, args in self.commands.items()
            },
            posix={kind: shlex.join(args) for kind, args in self.commands.items()},
        )

    def execute(self, out: Record) -> None:
        plan = self.plan
        ref = out["baseline"] = self.evaluate("baseline", -1, {}, False)
        if ref["classification"] == "failed":
            raise Stop(ref["reason"])
        out["reported_default"] = self.base
        layers = (
            int(
                dict(self.model.metadata).get(
                    self.model.architecture + ".block_count", 0
                )
            )
            if self.mode == "cuda0"
            else 0
        )
        options = search.space(
            self.host, self.caps.flags, self.base, self.w.context, layers
        )
        out["search_space"] = options
        # Persist the resolved space before any suggestions. Replay must match it.
        with self.db:
            saved = self.db.execute(
                "SELECT manifest FROM experiments WHERE id=?", (self.key,)
            ).fetchone()[0]
            manifest = json.loads(saved)
            if "resolved_space" in manifest and manifest["resolved_space"] != options:
                raise ConfigError("Incompatible resolved search space.")
            manifest["resolved_space"] = options
            self.db.execute(
                "UPDATE experiments SET manifest=? WHERE id=?",
                (journal.encode(manifest), self.key),
            )
        if not options:
            raise Stop("No supported alternatives.")
        arms = (
            ["random", "adaptive"]
            if plan["strategy"] == "compare"
            else [plan["strategy"]]
        )
        replay = plan.get("replay")
        if (
            replay is not None
            and hashlib.sha256(journal.encode(options).encode()).hexdigest()
            != plan["space_digest"]
        ):
            raise Stop("Incompatible replay search space.")
        if replay is not None and any(
            len(order) != min(plan["trials"], len(options))
            or max(order) >= len(options)
            for order in replay.values()
        ):
            raise Stop("Incompatible screening order.")
        history: dict[str, list[Record]] = {a: [] for a in arms}
        out["search"] = history
        for step in range(min(plan["trials"], len(options))):
            for arm in arms[:: 1 if step % 2 == 0 else -1]:
                i = (
                    replay[arm][step]
                    if replay
                    else search.suggest(
                        arm,
                        options,
                        history[arm],
                        self.w.seed,
                        self.host.physical_cores,
                    )
                )
                history[arm].append(self.evaluate(arm, i, options[i], False))
        finalists: dict[str, list[int]] = {}
        for arm, h in history.items():
            ranked = sorted(
                (r for r in h if r["score"] is not None), key=lambda r: -r["score"]
            )
            finalists[arm] = [r["index"] for r in ranked[: plan["finalists"]]]
        out["finalists"] = finalists
        if not any(finalists.values()):
            out["reason"] = "No eligible screening results."
            return
        self.w = replace(self.w, repetitions=self.w.holdouts, seed=self.w.seed + 1)
        control = out["confirmation_baseline"] = self.evaluate("control", -1, {}, True)
        confirmed: list[Record] = []
        out["confirmation"] = confirmed
        for i in sorted({i for indices in finalists.values() for i in indices}):
            confirmed.append(self.evaluate("finalist", i, options[i], True))
        valid = [r for r in confirmed if r["classification"] == "feasible"]
        axes = ["decode", "prefill"]
        if valid and all(r["ram"] is not None for r in valid):
            axes.append("ram")
        out["pareto_axes"] = axes
        out["pareto"] = search.frontier(valid, axes)
        out["minima"] = (
            {k: min(valid, key=lambda r: r[k])["index"] for k in axes + ["time"]}
            if valid
            else {}
        )
        out["arm_results"] = {}
        for r in valid:
            r["comparison"] = "inconclusive"
            if control["classification"] != "feasible":
                continue

            def record(x: Record) -> Record:
                return {
                    "compatibility": self.spec["compatibility"],
                    "summary": x["summary"],
                }

            kinds = (
                ["decode", "prefill"]
                if plan["objective"] == "time"
                else [plan["objective"]]
            )
            if (
                kinds == ["ram"]
                and control["ram"]
                and r["ram"] < control["ram"]
                and all(
                    r["memory"][phase]["median_ci95"][1]
                    < control["memory"][phase]["median_ci95"][0]
                    for phase in ("measurement", "holdout")
                )
            ) or (
                "ram" not in kinds
                and all(
                    compare_rates(record(control), record(r), k) == "faster"
                    for k in kinds
                )
            ):
                r["comparison"] = "improved"
                r["improvement_pct"] = (
                    100 * (r["score"] - control["score"]) / abs(control["score"])
                )
        for arm, indices in finalists.items():
            winners = [
                r
                for r in valid
                if r["index"] in indices and r["comparison"] == "improved"
            ]
            out["arm_results"][arm] = (
                max(winners, key=lambda r: r["score"])["index"] if winners else None
            )
        winners = [r for r in valid if r["comparison"] == "improved"]
        if winners:
            best = max(winners, key=lambda r: r["score"])
            out.update(
                verdict="improved",
                selected_configuration=self.base | best["settings"],
                commands=best["commands"],
                powershell=best["powershell"],
                posix=best["posix"],
                improvement_pct=best["improvement_pct"],
            )
        else:
            out["reason"] = "No independently demonstrated improvement."


def run(
    path: Path,
    backend: Path | None,
    database: Path,
    w: Workload,
    plan: Record,
    resume: str | None,
    on_start: Callable[[str], None],
) -> Record:
    with journal.journal(database) as db:
        session = Session(db, path, backend, w, plan, resume)
        on_start(session.key)
        out: Record = {
            "status": "complete",
            "verdict": "inconclusive",
            "selected_configuration": None,
            "quality": "unverified",
            "plan": plan,
            "workload": session.spec["compatibility"]["workload"],
        }
        try:
            session.execute(out)
        except KeyboardInterrupt:
            out.update(status="interrupted", reason="Cancelled.")
        except Stop as err:
            out.update(status="stopped", reason=str(err))
            if hasattr(session, "failure"):
                out["stopped_trial"] = session.failure
        out["elapsed_seconds"] = w.max_seconds - (session.deadline - time.monotonic())
        journal.finalize(db, session.key, out)
        return dict(out, id=session.key)
