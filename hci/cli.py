import argparse
import shutil
import sys

from rich.table import Table

from . import config, export, paths, preflight
from .console import console


def cmd_check(args):
    results = preflight.run(sensors=not args.no_sensors, mock=args.mock)
    table = Table(show_edge=False, header_style="bold dim")
    for col in ("Check", "", "Detail"):
        table.add_column(col)
    style = {"ok": "[green]✔[/]", "warn": "[yellow]![/]", "fail": "[red]✘[/]"}
    for name, level, msg in results:
        table.add_row(name, style[level], msg)
    console.print(table)
    failed = [r for r in results if r[1] == "fail"]
    if failed:
        console.print(f"\n[red bold]{len(failed)} problem(s) to fix before running a participant.[/]")
        return 1
    console.print("\n[green bold]Ready.[/]")
    return 0


def cmd_session(args):
    from .browser import Browser
    from .sensing import Sensing, planned
    from .sensors import SensorError
    from .server import ServerThread, create_app
    from .session import Session, SessionExists

    cfg = config.load()
    plan = planned(cfg.devices, mode=args.sensors)
    try:
        session = Session(cfg, args.participant, fast=args.fast, pilot=args.pilot, resume=args.resume,
                          sensor_plan=plan, livetest=getattr(args, "livetest", False))
    except (SessionExists, config.ConfigError, ValueError) as exc:
        console.print(f"[red]{exc}[/]")
        return 1

    def discard():
        session.store.close()
        if not args.resume:
            shutil.rmtree(session.folder, ignore_errors=True)
            parent = session.folder.parent
            if parent != paths.DATA and parent.exists() and not any(parent.iterdir()):
                parent.rmdir()

    p = session.plan
    console.print(f"[bold]{args.participant}[/]  query order: {' > '.join(p['order'])}")
    console.print("  starting looks: " + "  ".join(f"{q}={lk}" for q, lk in p["start_looks"].items()))
    if session.livetest:
        console.print("  live test: " + "  ".join(f"{q}={c}" for q, c in session.conditions.items())
                      + f"   look scorer: {'trained model' if session.scorer else '[yellow]none (random unseen)[/]'}")
    if plan:
        console.print("Starting sensors: " + ", ".join(f"{k} = {v}" for k, v in plan.items()) + " …")
        sensing = Sensing(session.store, mode=args.sensors, devices=cfg.devices)
        try:
            sensing.start()
        except (SensorError, Exception) as exc:
            discard()
            console.print(f"[red]Sensors failed: {exc}[/]\nRun [bold]python run.py check[/], or try "
                          f"--sensors mock (simulated) / --sensors off (no webcam).")
            return 1
        session.attach_sensing(sensing)
    else:
        console.print("[yellow]No sensors: emotion is not recorded and answers only change on request.[/]")
    session._save()

    host, port = cfg.study["server"]["host"], cfg.study["server"]["port"]
    try:
        server = ServerThread(create_app(session), host, port).start()
    except RuntimeError as exc:
        if session.sensing is not None:
            session.sensing.stop()
        discard()
        console.print(f"[red]{exc}[/]")
        return 1

    browser = None
    if args.no_browser:
        console.print(f"Open [bold]{server.url}[/] in a browser.")
    else:
        browser = Browser(cfg.study.get("browser", "edge"), kiosk=not args.windowed).open(server.url)
    if plan:
        console.print(f"Researcher webcam view: [bold]{server.url}/monitor[/] (open it on your own screen only)")

    from .console import watch
    try:
        watch(session)
    except KeyboardInterrupt:
        session.abort("Ctrl+C in terminal")

    if session.status == "complete":
        console.print(f"\n[green bold]Session complete.[/] Data saved in [bold]{paths.rel(session.folder)}[/]")
        if browser:
            try:
                input("Press Enter to close the participant's browser … ")
            except (EOFError, KeyboardInterrupt):
                pass
    elif session.withdrawn:
        console.print(f"\n[yellow bold]Session {session.status}.[/] The participant's data was deleted, as they asked.")
    else:
        console.print(f"\n[yellow bold]Session {session.status}.[/] Partial data kept in "
                      f"[bold]{paths.rel(session.folder)}[/] (resume with --resume)")
    if browser:
        browser.close()
    server.stop()
    return 0


def cmd_preview(args):
    from .browser import Browser
    from .server import ServerThread, create_app

    cfg = config.load()
    host, port = cfg.study["server"]["host"], cfg.study["server"]["port"]
    server = ServerThread(create_app(cfg=cfg), host, port).start()
    url = f"{server.url}/review/"
    browser = None if args.no_browser else Browser(cfg.study.get("browser", "edge"), kiosk=False).open(url)
    console.print(f"Reviewing all answers at {url} (nothing is recorded). Ctrl+C to stop.")
    try:
        while server.thread.is_alive():
            server.thread.join(0.5)
    except KeyboardInterrupt:
        pass
    if browser:
        browser.close()
    server.stop()
    return 0


def cmd_camera(args):
    """Live webcam window with the emotion model (nothing recorded)."""
    from .monitor import camera_demo
    from .sensing import load_devices
    from .sensors import SensorError
    devices = load_devices()
    if args.index is not None:
        devices.setdefault("camera", {})["index"] = args.index
    try:
        camera_demo(devices)
    except SensorError as exc:
        console.print(f"[red]{exc}[/]")
        return 1
    return 0


def cmd_export(args):
    if args.inference:
        sessions, written = export.export_all(root=paths.DATA / "inference", out=paths.EXPORTS / "inference",
                                              rebuild=args.rebuild, inference=True)
    else:
        sessions, written = export.export_all(rebuild=args.rebuild)
    console.print(f"Exported {len(sessions)} session(s):")
    for path in written:
        console.print(f"  {paths.rel(path)}")
    return 0


def cmd_dataset(args):
    """Build the clean, anonymised dataset (dataset/) from the raw session folders."""
    from . import dataset
    try:
        summary, written, withdrawn = dataset.build(args.raw or None, timeline=not args.no_timeline)
    except (FileNotFoundError, ValueError) as exc:
        console.print(f"[red]{exc}[/]")
        return 1
    s = summary
    console.print(f"[green bold]Dataset built:[/] {s['participants']} participants, {s['interactions']} interactions, "
                  f"{s['adaptations']} look changes ({s['auto']} auto, {s['manual']} manual)")
    console.print(f"  responses {s['responses']}   satisfaction {s['satisfaction_mean']} ± {s['satisfaction_sd']}   "
                  f"quiz {s['quiz_correct']}/{s['quiz_answered']}")
    if withdrawn:
        console.print(f"  [yellow]dropped (asked not to keep data): {', '.join(withdrawn)}[/]")
    console.print(f"  {s['with_issues']} participant(s) with a known issue (see dataset/DATACARD.md)")
    for path in written:
        console.print(f"  {paths.rel(path)}")
    return 0


def cmd_compare(args):
    """Compare models on the clean dataset (participant-grouped nested CV over seeds); writes results/."""
    from .analysis import compare
    seeds = list(range(2 if args.quick else args.seeds))
    console.print(f"Comparing models on dataset/ ({len(seeds)} seeds{', quick' if args.quick else ''}) …")
    summary = compare.run(seeds=seeds, quick=args.quick, n_jobs=args.jobs, log=lambda m: console.print(f"  {m}"))
    import pandas as pd
    main = pd.read_csv(compare.OUT / "main.csv")
    for task, t in summary["tasks"].items():
        metric = compare.PRIMARY[t["kind"]]
        table = Table(show_edge=False, header_style="bold dim", title=f"{task}: {t['title']} ({t['units']} units)")
        for col in ("Model", metric, "95% CI"):
            table.add_column(col)
        for _, r in main[main["task"] == task].iterrows():
            table.add_row(r["model"], f"{r[metric + '_mean']:.3f} ± {r[metric + '_std']:.3f}",
                          f"{r['ci_lo']:.3f}–{r['ci_hi']:.3f}")
        console.print(table)
    console.print(f"[green]Saved[/] results/ ({summary['minutes']} min)")
    return 0


def cmd_clean_pilot(args):
    if paths.PILOT.exists():
        shutil.rmtree(paths.PILOT)
        console.print("Removed data/_pilot/")
    else:
        console.print("Nothing to clean.")
    return 0


def cmd_train(args):
    """Train the look-scoring model on the study data (or on synthetic participants)."""
    import tempfile
    from pathlib import Path

    from .agent import dataset, model, synthetic

    tmp = None
    roots = [Path(r) for r in (args.data or [paths.DATA])]
    source = ", ".join(paths.rel(r) for r in roots)
    if args.synthetic:
        tmp = tempfile.TemporaryDirectory()
        synthetic.make(Path(tmp.name), n=args.synthetic, seed=args.seed)
        roots, source = [Path(tmp.name)], f"SYNTHETIC ({args.synthetic} fake participants, not study data)"
        console.print(f"[yellow]Training on {source}.[/]")
    df = dataset.build(roots, include_pilot=args.include_pilot, include_live=args.include_live)
    if df.empty:
        console.print(f"[red]No adaptations found under {source}.[/] Run sessions first, or try --synthetic 9.")
        return 1
    out = Path(args.out)
    try:
        meta = model.train(df, out, C=args.C, source=source)
    except ValueError as exc:
        console.print(f"[red]{exc}[/]")
        return 1
    finally:
        if tmp is not None:
            tmp.cleanup()
    m = meta["metrics"]
    console.print(f"Examples: {meta['examples_by_kind']}  from {m.get('participants', '?')} participant(s)")
    table = Table(show_edge=False, header_style="bold dim", title="Leave-participants-out evaluation")
    for col in ("Metric", "Model", "Baseline"):
        table.add_column(col)
    if "log_loss_model" in m:
        table.add_row("log loss (lower = better)", str(m["log_loss_model"]), f"{m['log_loss_constant']} (constant)")
    if m.get("top1_preferred_model") is not None:
        table.add_row(f"picks the look the student said helped most ({m['choice_sets']} queries)",
                      f"{m['top1_preferred_model']:.0%}",
                      f"{m['top1_preferred_popular_look']:.0%} popular · {m['top1_preferred_random_look']:.0%} random")
    console.print(table)
    if m.get("note"):
        console.print(f"[yellow]{m['note']}[/]")
    console.print("Strongest weights: " + ", ".join(f"{n} {w:+.2f}" for n, w in meta["strongest_weights"][:6]))
    console.print(f"[green]Saved[/] {paths.rel(out)} (+ .json with the metrics)")
    if args.synthetic and out.resolve() == model.DEFAULT_PATH.resolve():
        console.print("[yellow]This model was trained on synthetic data: retrain on real sessions before using it.[/]")
    return 0


def _live_runtime(args, cfg, hint):
    """AgentRuntime for `agent` / `arrow`, recording a participant when --participant is given."""
    from .agent.runtime import AgentRuntime, SessionExists
    agent_cfg = cfg.study.get("agent") or {}
    participant = getattr(args, "participant", None)
    if participant and args.no_log:
        console.print("[red]--participant records the session; it cannot be combined with --no-log.[/]")
        return None
    try:
        return AgentRuntime(cfg, sensors=args.sensors, policy=args.policy or agent_cfg.get("policy", "auto"),
                            log=not args.no_log, participant=participant, pilot=getattr(args, "pilot", False),
                            gaze=getattr(args, "gaze", None))
    except FileNotFoundError as exc:
        console.print(f"[red]No trained model: {exc}[/]  Run [bold]python run.py {hint}[/] first, or use --policy rule.")
    except SessionExists as exc:
        console.print(f"[red]{exc}[/]")
    return None


def _start_sensors(runtime, args):
    from .sensing import planned
    if args.sensors != "off":
        devices = dict(runtime.cfg.devices)
        if not runtime.gaze:
            devices["eye_tracker"] = {"adapter": "none"}
        plan = planned(devices, mode=args.sensors)
        console.print("Starting sensors: " + (", ".join(f"{k} = {v}" for k, v in plan.items()) or "none") + " …")
    try:
        runtime.start()
    except Exception as exc:
        console.print(f"[red]Sensor failed: {exc}[/]  Try --sensors mock (simulated), --sensors off"
                      + (" or --no-gaze." if runtime.gaze else "."))
        runtime.discard()
        return False
    return True


def _recording_banner(runtime):
    if runtime.participant:
        console.print(f"Recording participant [bold]{runtime.participant}[/] to [bold]{paths.rel(runtime.folder)}[/]: "
                      f"consent, demographics, {'gaze calibration, ' if runtime.gaze else ''}SAM, emotion"
                      f"{', gaze' if runtime.gaze else ''}, behaviour, ratings, debrief.")
        console.print("Researcher webcam view: [bold]/monitor[/] on the same address (never show it to the participant).")
    elif runtime.log:
        console.print(f"Logging to [bold]{paths.rel(runtime.folder)}[/] (--no-log to keep nothing; "
                      "--participant P201 to record a participant)")


def _serve_until_done(server, runtime, browser):
    """Run until Ctrl+C, or until the participant reaches the end screen (then give the page a moment to flush)."""
    import time
    console.print("Ctrl+C to stop." + (" The session also ends by itself after the debrief." if runtime.participant else ""))
    last = None
    try:
        while server.thread.is_alive():
            server.thread.join(0.5)
            if runtime.participant:
                step = runtime.rec.open[1] if runtime.rec.open else ""
                if step != last and step:
                    console.print(f"  [dim]{time.strftime('%H:%M:%S')}[/]  step: {step}"
                                  + (f" {runtime.rec.open[2]}" if runtime.rec.open[2] else ""))
                    last = step
            if runtime.done.is_set():
                time.sleep(3)
                break
    except KeyboardInterrupt:
        pass
    if browser:
        browser.close()
    server.stop()
    runtime.stop()
    if runtime.participant:
        st = runtime.rec.status
        where = "(deleted: withdrawn / declined)" if runtime.rec.withdrawn or st == "declined" else paths.rel(runtime.folder)
        console.print(f"Session {st}: {runtime.seq} look change(s), saved in {where}")


def cmd_agent(args):
    """Run the live Generative-UI agent: webcam emotion + trained policy, for any page that loads its script."""
    from .agent.server import create_agent_app
    from .browser import Browser
    from .server import ServerThread

    cfg = config.load()
    agent_cfg = cfg.study.get("agent") or {}
    runtime = _live_runtime(args, cfg, "train")
    if runtime is None:
        return 1
    console.print(f"Policy: {runtime.policy_note}")
    if not _start_sensors(runtime, args):
        return 1
    host, port = cfg.study["server"]["host"], args.port or agent_cfg.get("port", 8770)
    try:
        server = ServerThread(create_agent_app(runtime), host, port).start()
    except RuntimeError as exc:
        runtime.discard()
        console.print(f"[red]{exc}[/]")
        return 1
    console.print(f"Agent running at [bold]{server.url}[/]   demo portal: [bold]{server.url}/demo/[/]")
    console.print(f"Any page: <script type=\"module\" src=\"{server.url}/agent/genui-agent.js\"></script>")
    _recording_banner(runtime)
    if args.sensors == "mock":
        console.print("Simulated face: press [bold]Ctrl+Shift+F[/] on the page to make it frown.")
    browser = None if args.no_browser else Browser(cfg.study.get("browser", "edge"), kiosk=False).open(f"{server.url}/demo/")
    console.print("Ctrl+C to stop.")
    try:
        while server.thread.is_alive():
            server.thread.join(0.5)
    except KeyboardInterrupt:
        pass
    if browser:
        browser.close()
    server.stop()
    runtime.stop()
    console.print(f"Stopped after {runtime.seq} look change(s).")
    return 0


def cmd_system_eval(args):
    """Automated system evaluation: replay of the recorded sessions + real generation + rendering checks."""
    from .analysis import system_eval
    s = system_eval.run(llm=not args.no_llm, log=console.print, fallback_only=args.fallback_only)
    r = s["replay"]
    for k in ("collection", "live_nowait", "live"):
        x = r[k]
        console.print(f"  {k:11s} {x['per_answer']:.2f} switches per answer, {100 * x['share_any']:.0f}% of answers "
                      f"switch at least once, first after {x['first_s_median']} s (median)")
    c = r["collection"]
    console.print(f"  replay reproduces {100 * c['match_1s']:.0f}% / {100 * c['match_3s']:.0f}% of the {c['logged']} logged "
                  f"automatic switches within 1 s / 3 s; same count in {100 * c['count_agree']:.0f}% of answers")
    g = s.get("generation")
    if g:
        console.print(f"  generation: {g['main']['ok']}/{g['main']['calls']} valid looks, median "
                      f"{g['main']['seconds_median']:.1f} s; fallback {g['fallback']['ok']}/{g['fallback']['calls']}")
        console.print(f"  rendering: {s['render']['with_problems']} of {s['render']['looks']} looks with layout problems")
    console.print("Saved results/system_eval*.")
    return 0


def cmd_tune_trigger(args):
    """Replay the live trigger on the study timeline: absolute vs relative-to-calm-face thresholds."""
    from .analysis import threshold
    console.print("Replaying the trigger rules on dataset/timeline.csv.gz …")
    s = threshold.run(log=console.print)
    for k in ("absolute", "chosen"):
        r = s[k]
        extra = (f"valence < {r['valence_below']}, neg > {r['negative_prob_above']}" if k == "absolute" else
                 f"valence drop > {-r['relative_valence_below']}, neg rise > {r['relative_negative_above']}")
        console.print(f"  {k:8s} ({extra}): fires in {100 * r['calm_rate']:.1f}% of calm windows, "
                      f"{100 * r['read_rate']:.1f}% of reading windows, {100 * r['manual_hit']:.1f}% before a manual request")
    console.print("Saved results/trigger.csv and results/trigger.json")
    return 0


def cmd_judge(args):
    """LLM-as-judge baseline on T3 (needs OPENAI_API_KEY or GEMINI_API_KEY; about $0.3 for all sets)."""
    from .analysis import llm_judge
    console.print("Asking the LLM to judge each choice set (cached in results/llm_judge_cache.jsonl) …")
    s = llm_judge.run(variants=args.variants, limit=args.limit, log=console.print)
    for v in args.variants:
        if v in s:
            r = s[v]
            console.print(f"  {v:8s} top-1 {100 * r['top1']:.1f}% (95% CI {100 * r['ci'][0]:.1f}-{100 * r['ci'][1]:.1f}), "
                          f"chance {100 * r['chance']:.1f}%, {r['sets']} sets, {r['model']}")
    console.print(f"LLM spend so far: ${s['spent_usd']:.3f}")
    return 0


def cmd_livetest_prepare(args):
    """Write the 4 live-test questions (every look + a quiz) with the LLM, once."""
    from . import livetest
    from .agent.llm import LookWriter
    cfg = config.load()
    providers = list(dict.fromkeys([args.provider, "offline"])) if args.provider else None
    writer = LookWriter(cfg.study["looks"], cfg.study.get("llm"), providers=providers)
    if not args.allow_offline:
        writer.providers = [p for p in writer.providers if p.name != "offline"]
    done = livetest.prepare(writer, overwrite=args.overwrite, log=console.print)
    console.print(f"Wrote {', '.join(done)}. Next: [bold]python run.py preview[/] is for the study questions; check "
                  "these files by eye, then set provenance.status: reviewed.")
    return 0


def cmd_livetest_report(args):
    from . import livetest
    s = livetest.report(args.data)
    if not s.get("participants"):
        console.print(s.get("note"))
        return 1
    t = Table(title=f"Live test: {s['participants']} people, {s['answers']} answers")
    for c in ("Measure", "Adaptive", "Static", "Difference (95% CI)", "Wilcoxon p"):
        t.add_column(c)
    for m in s["measures"].values():
        d = m["difference"]
        ci = "" if d["ci"][0] is None else f"{d['mean']:+.2f} ({d['ci'][0]:+.2f} to {d['ci'][1]:+.2f})"
        t.add_row(m["label"], f"{m['adaptive']:.2f}", f"{m['static']:.2f}", ci,
                  "" if d["p_wilcoxon"] is None else f"{d['p_wilcoxon']:.3f}")
    console.print(t)
    console.print("Saved results/livetest.csv and results/livetest.json")
    return 0


def cmd_train_live(args):
    """Train the look scorer Arrow uses live: the best T1 model from results/ (or --model), on all study data."""
    import json
    from pathlib import Path

    from .agent import scorer

    name, params = args.model, None
    summ = Path("results/summary.json")
    if name is None and summ.exists():
        name = json.loads(summ.read_text(encoding="utf-8"))["tasks"]["T1"]["best_model"]
    name = name or "logreg"
    if name in ("random", "popular", "popular_type"):
        console.print(f"[yellow]The best T1 model in results/ is a baseline ({name}); training logistic regression "
                      "so the live policy can still react to the student. The baseline is used as the prior.[/]")
        name = "logreg"
    console.print(f"Training the live look scorer ({name}) on dataset/ …")
    meta = scorer.train(name, params, out=args.out)
    console.print(f"Saved [bold]{args.out}[/]: {meta['label']}, {meta['rows']} rows, {meta['participants']} "
                  f"participants, features {'+'.join(meta['groups'])}, params {meta['params']}")
    return 0


def cmd_arrow(args):
    """Arrow, live: ask any question; an LLM writes the answer one look at a time; the webcam decides when to change."""
    from .agent.arrow import ArrowService
    from .agent.llm import LookWriter
    from .agent.server import create_agent_app
    from .browser import Browser
    from .server import ServerThread

    cfg = config.load()
    agent_cfg = cfg.study.get("agent") or {}
    runtime = _live_runtime(args, cfg, "train-live")
    if runtime is None:
        return 1
    providers = list(dict.fromkeys([args.provider, "offline"])) if args.provider else None
    writer = LookWriter(cfg.study["looks"], cfg.study.get("llm"), providers=providers)
    ready = [f"{p['name']} ({p['model']})" for p in writer.status()["providers"] if p["ready"]]
    console.print(f"Policy: {runtime.policy_note}")
    console.print(f"Answers written by: {' -> '.join(ready)}")
    if ready and ready[0].startswith("offline"):
        console.print("[yellow]No OPENAI_API_KEY / GEMINI_API_KEY in .env: answers come from the 5 study questions "
                      "(offline mode).[/]")
    if not _start_sensors(runtime, args):
        return 1
    host, port = cfg.study["server"]["host"], args.port or agent_cfg.get("port", 8770)
    arrow = ArrowService(runtime, writer)
    try:
        server = ServerThread(create_agent_app(runtime, arrow), host, port).start()
    except RuntimeError as exc:
        runtime.discard()
        console.print(f"[red]{exc}[/]")
        return 1
    console.print(f"Arrow running at [bold]{server.url}/arrow/[/]")
    _recording_banner(runtime)
    if args.sensors == "mock":
        console.print("Simulated face: press [bold]Ctrl+Shift+F[/] on the page to make it frown.")
    kiosk = bool(runtime.participant) and not args.windowed      # gaze is in window fractions: fullscreen
    browser = None if args.no_browser else Browser(cfg.study.get("browser", "edge"), kiosk=kiosk).open(f"{server.url}/arrow/")
    _serve_until_done(server, runtime, browser)
    st = writer.status()
    console.print(f"Stopped after {runtime.seq} look change(s); LLM spend so far ${st['spent_usd']:.3f} "
                  f"of ${st['budget_usd']:.2f}.")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(prog="run.py", description="Emotion-adaptive Generative UI study")
    sub = p.add_subparsers(dest="command", required=True)

    c = sub.add_parser("check", help="test config, answer content, browser and webcam")
    c.add_argument("--no-sensors", action="store_true", help="skip the webcam / emotion-model test")
    c.add_argument("--mock", action="store_true", help="test simulated sensors instead of the webcam")
    c.set_defaults(func=cmd_check)

    s = sub.add_parser("session", help="run one participant")
    s.add_argument("--participant", required=True, help="e.g. P01")
    s.add_argument("--sensors", choices=["config", "mock", "off"], default="config",
                   help="config: webcam as in config/devices.yaml (default); mock: simulated; off: none")
    s.add_argument("--fast", action="store_true", help="shorten every timing (testing only)")
    s.add_argument("--pilot", action="store_true",
                   help="save under data/_pilot/ and enable the simulated-frown key (Ctrl+Shift+F)")
    s.add_argument("--resume", action="store_true", help="continue an interrupted session")
    s.add_argument("--windowed", action="store_true", help="normal window instead of fullscreen kiosk")
    s.add_argument("--no-browser", action="store_true", help="don't open a browser (print the URL)")
    s.add_argument("--livetest", action="store_true",
                   help="live comparative test: the 4 live-test questions, 2 adaptive + 2 static (data/livetest/)")
    s.set_defaults(func=cmd_session)

    v = sub.add_parser("preview", help="review every answer in every look (nothing recorded)")
    v.add_argument("--no-browser", action="store_true")
    v.set_defaults(func=cmd_preview)

    w = sub.add_parser("camera", help="live webcam demo of the emotion model (nothing recorded)")
    w.add_argument("--index", type=int, help="camera index (default: config/devices.yaml)")
    w.set_defaults(func=cmd_camera)

    e = sub.add_parser("export", help="combine all participants into data/exports/")
    e.add_argument("--rebuild", action="store_true", help="rebuild every merged.csv first")
    e.add_argument("--inference", action="store_true",
                   help="export the recorded inference sessions (data/inference/) to data/exports/inference/")
    e.set_defaults(func=cmd_export)

    d = sub.add_parser("dataset", help="build the clean, anonymised dataset/ from the raw sessions")
    d.add_argument("--raw", nargs="*", help="folders with participant sessions (default: data/raw/)")
    d.add_argument("--no-timeline", action="store_true", help="skip the 10 Hz timeline (faster)")
    d.set_defaults(func=cmd_dataset)

    m = sub.add_parser("compare", help="compare models on dataset/ (nested, participant-grouped CV); writes results/")
    m.add_argument("--seeds", type=int, default=5, help="number of repeated CV seeds (default 5)")
    m.add_argument("--quick", action="store_true", help="2 seeds and a short ablation (dry run)")
    m.add_argument("--jobs", type=int, default=-1, help="parallel workers (default: all cores)")
    m.set_defaults(func=cmd_compare)

    k = sub.add_parser("clean-pilot", help="delete data/_pilot/")
    k.set_defaults(func=cmd_clean_pilot)

    t = sub.add_parser("train", help="train the Generative-UI agent's look-scoring model on the study data")
    t.add_argument("--data", nargs="*", help="folders with participant data (default: data/)")
    t.add_argument("--include-pilot", action="store_true", help="also use data/_pilot/ (dry runs)")
    t.add_argument("--include-live", action="store_true", help="also use data/_live/ and data/inference/ (decisions logged by the agent)")
    t.add_argument("--synthetic", type=int, metavar="N", help="train on N fake participants instead (pipeline test)")
    t.add_argument("--seed", type=int, default=0, help="seed for --synthetic")
    t.add_argument("--C", type=float, default=0.05, help="inverse regularisation strength")
    t.add_argument("--out", default="models/genui_policy.joblib", help="where to save the model")
    t.set_defaults(func=cmd_train)

    a = sub.add_parser("agent", help="run the live emotion-adaptive agent for any web page (+ demo portal)")
    a.add_argument("--sensors", choices=["config", "mock", "off"], default="config",
                   help="config: webcam emotion model (default); mock: simulated face; off: no emotion")
    a.add_argument("--policy", choices=["auto", "rule", "model"], help="default: config/genui.yaml -> agent.policy")
    a.add_argument("--port", type=int, help="default: config/genui.yaml -> agent.port (8770)")
    a.add_argument("--no-log", action="store_true", help="keep no record of emotion or decisions")
    a.add_argument("--no-browser", action="store_true", help="don't open the demo page")
    a.set_defaults(func=cmd_agent)

    tt = sub.add_parser("tune-trigger", help="tune the live trigger thresholds on the study timeline")
    tt.set_defaults(func=cmd_tune_trigger)
    se = sub.add_parser("system-eval", help="automated system evaluation (replay, generation, rendering)")
    se.add_argument("--no-llm", action="store_true", help="replay only (no API calls)")
    se.add_argument("--fallback-only", action="store_true", help="redo only the forced Gemini fallback runs")
    se.set_defaults(func=cmd_system_eval)

    j = sub.add_parser("judge", help="LLM-as-judge baseline on T3 (uses the OpenAI / Gemini key)")
    j.add_argument("--limit", type=int, help="only the first N choice sets (dry run)")
    j.add_argument("--variants", nargs="*", default=["context", "signals"], choices=["context", "signals"])
    j.set_defaults(func=cmd_judge)

    lp = sub.add_parser("livetest-prepare", help="write the live-test questions (all looks + quiz) with the LLM")
    lp.add_argument("--provider", choices=["openai", "gemini"], help="default: llm.order")
    lp.add_argument("--overwrite", action="store_true")
    lp.add_argument("--allow-offline", action="store_true", help="pipeline test only: copy study answers")
    lp.set_defaults(func=cmd_livetest_prepare)

    lr = sub.add_parser("livetest-report", help="adaptive vs static: paired results of the live test")
    lr.add_argument("--data", help="default: data/livetest/")
    lr.set_defaults(func=cmd_livetest_report)

    tl = sub.add_parser("train-live", help="train the look scorer Arrow uses live (best T1 model from results/)")
    tl.add_argument("--model", choices=["logreg", "forest", "boosting", "mlp"], help="default: best in results/")
    tl.add_argument("--out", default="models/genui_policy.joblib")
    tl.set_defaults(func=cmd_train_live)

    r = sub.add_parser("arrow", help="Arrow, live: any question, written by an LLM, adapted to the webcam")
    r.add_argument("--sensors", choices=["config", "mock", "off"], default="config",
                   help="config: webcam emotion model (default); mock: simulated face; off: no emotion")
    r.add_argument("--provider", choices=["openai", "gemini", "offline"],
                   help="use only this LLM (default: config/genui.yaml -> llm.order)")
    r.add_argument("--policy", choices=["auto", "rule", "model"], help="default: config/genui.yaml -> agent.policy")
    r.add_argument("--port", type=int, help="default: 8770")
    r.add_argument("--no-log", action="store_true", help="keep no record of emotion or decisions")
    r.add_argument("--no-browser", action="store_true", help="print the URL instead of opening a browser")
    r.add_argument("--participant", help="record an inference session for this participant code, e.g. P201: consent, "
                   "demographics, gaze calibration, SAM, ratings, debrief + all streams (data/inference/P201/)")
    r.add_argument("--pilot", action="store_true", help="with --participant: save under data/_pilot/inference/")
    g = r.add_mutually_exclusive_group()
    g.add_argument("--gaze", dest="gaze", action="store_true", default=None,
                   help="start the eye tracker of config/devices.yaml (default with --participant)")
    g.add_argument("--no-gaze", dest="gaze", action="store_false", help="no eye tracker (and no gaze calibration)")
    r.add_argument("--windowed", action="store_true", help="with --participant: normal window instead of kiosk")
    r.set_defaults(func=cmd_arrow)

    args = p.parse_args(argv)
    try:
        return args.func(args)
    except config.ConfigError as exc:
        console.print(f"[red]{exc}[/]")
        return 1


if __name__ == "__main__":
    sys.exit(main())
