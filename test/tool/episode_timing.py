"""Where did the time of a rua_harness episode go: model / simulation / harness. Stdlib only.

    python3 test/tool/episode_timing.py <episode dir>          # one episode, in detail
    python3 test/tool/episode_timing.py <root>                 # the newest finished episode below <root>
    python3 test/tool/episode_timing.py --all <root>           # summary first, then one line per finished episode below <root>
    python3 test/tool/episode_timing.py --turns <episode dir>  # also one line per turn: model time, tokens, tool-call time

A full sweep writes harness/results/<RUN_NAME>/<task>_s<seed>-<stamp>/ per episode; give that folder as <root>.
Reports are saved under harness/results_stat/: <run>.json for --all, or <run>/<episode>.json for one episode.
For --all, <run> is the last directory name in the supplied path.
The original episode result.json and events.jsonl are read-only inputs.

The episode loop is sequential (open -> [model reply -> tool calls]* -> wrap up), so these blocks add up to the episode's
wall time:

  open        session open: simulator start, EGL, scene load, reset + settling (result.json "open_s"). Not agent time.
  model       sum of the model replies ("reply" events, "seconds"): vLLM + local gateway + client, retries and back-off incl.
  simulation  physics (env.step) + observation (camera render) inside the simulator process ("tool_call_timing" simulator_s)
  harness     everything else:
                tool calls, non-simulator part ("non_sim_s"): SAM3 (it is inside this), motion planning, IPC to the sim
                  server and to the python worker, the model's code running
                between turns: prompt/picture building and JPEG encoding, recording, loop bookkeeping, wrap-up verdict

Tokens: "gen tok" is the completion tokens the model generated (usage.completion of the replies, reasoning included),
per episode and "tok/turn" per turn on average. Prompt tokens are not counted here (they are mostly cached history).

Per turn: a turn is one model reply plus the tool calls it asked for. "model per turn" is the model time of that turn
(the reply events of the same "turn" number, summed, so a retried reply counts once with its retries). Mean/median/p95 are
over turns; --all adds the mean model time per turn of each episode.

SAM3 is shown separately as a sub-item of the tool calls. It is the sum of the per-camera requests, which run on
threads, so it can exceed the wall time those calls took; it is therefore NOT subtracted from a block.
Not measured by the harness: pure GPU time of the model or SAM3, vLLM queueing vs decoding.

With several episodes in flight at once (MAX_RUNNING > 1) they share the vLLM server, the GPUs and the CPUs, so the model
and simulation times of one episode include waiting for the others. They are what an episode cost in that run, not what it
would cost alone.
"""
import json
import math
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def lines(path):
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def finished(root):
    def is_episode(directory):
        result = directory / "result.json"
        return result.is_file() and "seconds" in json.loads(result.read_text(encoding="utf-8"))

    if is_episode(root):
        return [root]
    return sorted((d for d in root.iterdir() if d.is_dir() and is_episode(d)),
                  key=lambda d: ((d / "result.json").stat().st_mtime_ns, d.name))


def write_report(path, source, report):
    result = {"source_dir": str(source), "episode_timing": report}
    payload = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent, prefix=".episode_timing.") as scratch:
        temporary = Path(scratch) / path.name
        temporary.write_text(payload, encoding="utf-8")
        temporary.replace(path)


def pct(values, q):
    v = sorted(values)
    return v[max(0, math.ceil(q * len(v)) - 1)] if v else float("nan")


def stats(values):
    if not values:
        return None
    return {
        "mean": sum(values) / len(values), "median": pct(values, .5), "p95": pct(values, .95),
        "min": min(values), "max": max(values),
    }


TIME_KEYS = {
    "wall": "wall_s", "open": "open_s", "model": "model_s", "http": "model_http_200_s",
    "sim": "simulation_s", "physics": "physics_s", "obs": "observation_s", "harness": "harness_s",
    "non_sim": "tool_non_sim_s", "between": "between_turns_s", "sam_s": "sam3_request_sum_s",
}


def episode_summary(a, turns):
    result = a["res"]
    generated = sum(t["completion"] for t in turns.values())
    return {
        "episode": a["ep"].name,
        **{key: result.get(key) for key in ("success", "progress", "end", "turns", "cells", "step", "step_limit")},
        **{out: a[key] for key, out in TIME_KEYS.items()},
        "reply_count": len(a["replies"]), "tool_call_count": len(a["tools"]), "sam3_request_count": len(a["sam"]),
        "generated_tokens": generated,
        "model_s_per_turn": a["model"] / len(turns) if turns else None,
        "generated_tokens_per_turn": generated / len(turns) if turns else None,
    }


def analyse(ep):
    """The blocks of one episode, in seconds, plus the counts the detailed view needs."""
    res = json.loads((ep / "result.json").read_text(encoding="utf-8"))
    events = lines(ep / "events.jsonl")
    wall = float(res["seconds"])
    open_s = float(res.get("open_s") or 0.0)
    replies = [e for e in events if e.get("kind") == "reply"]
    requests = [e for e in events if e.get("kind") == "request"]
    tools = [e for e in events if e.get("kind") == "tool_call_timing"]
    sam = [e for e in events if e.get("kind") == "sam3"]

    model = sum(e["seconds"] for e in replies)
    tool_total = sum(e["s"] for e in tools)
    non_sim = sum(e.get("non_sim_s", 0.0) for e in tools)
    between = wall - open_s - model - tool_total
    return {
        "ep": ep, "res": res, "replies": replies, "requests": requests, "tools": tools, "sam": sam,
        "wall": wall, "open": open_s, "model": model,
        "http": sum(e["seconds"] for e in requests if e.get("status") == 200),
        "sim": sum(e.get("simulator_s", 0.0) for e in tools),
        "physics": sum(e.get("physics_s", 0.0) for e in tools),
        "obs": sum(e.get("observation_s", 0.0) for e in tools),
        "non_sim": non_sim, "between": between, "harness": non_sim + between,
        "sam_s": sum(e.get("s", 0.0) for e in sam),
    }


def per_turn(a):
    """{turn: {"model": s, "prompt": n, "completion": n, "calls": [names], "tool": s}} from the reply and tool_call_timing events."""
    turns = {}
    for i, e in enumerate(a["replies"], 1):
        t = turns.setdefault(e.get("turn", i), {"model": 0.0, "prompt": 0, "completion": 0, "calls": [], "tool": 0.0})
        u = e.get("usage", {})
        t["model"] += e["seconds"]
        t["prompt"] += u.get("prompt", 0)
        t["completion"] += u.get("completion", 0)
        t["calls"] += e.get("calls") or []
    for e in a["tools"]:
        if e.get("turn") in turns:
            turns[e["turn"]]["tool"] += e["s"]
    return dict(sorted(turns.items()))


def detail(a, show_turns=False):
    res, wall = a["res"], a["wall"]

    def row(name, s, note=""):
        share = f"{100 * s / wall:6.1f} %" if wall else "      n/a"
        print(f"  {name:<34s}{s:9.1f} s {share}  {note}")

    print(f"episode  {a['ep'].name}")
    print(f"result   success={res.get('success')} progress={res.get('progress')} end={res.get('end')} "
          f"turns={res.get('turns')} cells={res.get('cells')} step={res.get('step')}/{res.get('step_limit')}")
    print(f"\nwall time {wall:.1f} s  (episode open -> wrap up)\n")
    row("open (sim start, scene, reset)", a["open"], "not agent time; counted separately")
    row("model", a["model"], f"{len(a['replies'])} replies, {a['http']:.1f} s of it HTTP 200 (rest: retries/back-off/parse)")
    row("simulation", a["sim"], f"physics {a['physics']:.1f} s + camera render {a['obs']:.1f} s")
    row("harness", a["harness"], "= tool calls non-sim + between turns")
    row("  tool calls, non-simulator", a["non_sim"], f"{len(a['tools'])} tool calls")
    row("    of which SAM3 (sum, overlaps)", a["sam_s"],
        f"{len(a['sam'])} requests, mean {a['sam_s'] / max(len(a['sam']), 1):.2f} s each")
    row("  between turns / wrap-up", a["between"], "pictures, JPEG, records, loop; residual")
    print(f"  {'sum of the four blocks':<34s}{a['open'] + a['model'] + a['sim'] + a['harness']:9.1f} s  (wall {wall:.1f} s)")
    if a["between"] < -1.0:
        print(f"  WARNING: residual {a['between']:.1f} s is negative; tool calls overlapped the model or the clock rounding is off")

    replies = a["replies"]
    reply_stats = None
    if replies:
        secs = stats([e["seconds"] for e in replies])
        comp = sum(e.get("usage", {}).get("completion", 0) for e in replies)
        prompt = sum(e.get("usage", {}).get("prompt", 0) for e in replies)
        cached = sum(e.get("usage", {}).get("cached", 0) for e in replies)
        rate = comp / a["model"] if a["model"] else None
        rate_text = f"{rate:.1f}" if rate is not None else "n/a"
        print(f"\nmodel per reply: median {secs['median']:.2f} s, p95 {secs['p95']:.2f} s, max {secs['max']:.2f} s; "
              f"tokens: prompt {prompt} (cached {cached}), completion {comp}  -> {rate_text} completion tok/s over the replies")
        retried = sum(1 for e in replies if e.get("attempts", 1) > 1)
        reply_stats = {
            "seconds": secs, "prompt_tokens": prompt, "cached_tokens": cached, "completion_tokens": comp,
            "completion_tokens_per_s": rate, "retried_replies": retried, "gateway_lost_s": res.get("gateway_lost_s"),
        }
        if retried:
            print(f"  {retried} replies needed more than one attempt (gateway_lost_s={res.get('gateway_lost_s')})")
    turns = per_turn(a)
    model_turn_stats = stats([t["model"] for t in turns.values()])
    token_turn_stats = stats([t["completion"] for t in turns.values()])
    if turns:
        print(f"\nmodel per turn ({len(turns)} turns): mean {model_turn_stats['mean']:.2f} s, "
              f"median {model_turn_stats['median']:.2f} s, p95 {model_turn_stats['p95']:.2f} s, "
              f"min {model_turn_stats['min']:.2f} s, max {model_turn_stats['max']:.2f} s")
        print(f"generated tokens: {sum(t['completion'] for t in turns.values())} in total; "
              f"per turn mean {token_turn_stats['mean']:.1f}, median {token_turn_stats['median']:.0f}, "
              f"p95 {token_turn_stats['p95']:.0f}, min {token_turn_stats['min']}, max {token_turn_stats['max']}")
        if show_turns:
            print("  turn   model s  prompt tok  compl tok  tok/s   tool s  calls")
            for n, t in turns.items():
                rate = t["completion"] / t["model"] if t["model"] else float("nan")
                print(f"  {n:>4}{t['model']:10.2f}{t['prompt']:12d}{t['completion']:11d}{rate:7.1f}{t['tool']:9.2f}  "
                      f"{','.join(t['calls'])}")
    by = {}
    for e in a["tools"]:
        d = by.setdefault(e.get("name", "?"), [0, 0.0, 0.0])
        d[0] += 1
        d[1] += e["s"]
        d[2] += e.get("simulator_s", 0.0)
    if by:
        print("\ntool calls by name:        count   total s    sim s  non-sim s")
        for k, (n, t, s) in sorted(by.items(), key=lambda kv: -kv[1][1]):
            print(f"  {k:<22s}{n:8d}{t:10.1f}{s:9.1f}{t - s:11.1f}")
    report = {
        "mode": "episode", **episode_summary(a, turns),
        "model_replies": reply_stats, "model_turn_seconds": model_turn_stats, "turn_tokens": token_turn_stats,
        "tools_by_name": {
            name: {"count": count, "total_s": total, "simulation_s": sim, "non_simulation_s": total - sim}
            for name, (count, total, sim) in by.items()
        },
    }
    if show_turns:
        report["per_turn"] = [
            {"turn": n, "model_s": t["model"], "tool_s": t["tool"], "calls": t["calls"],
             "prompt_tokens": t["prompt"], "completion_tokens": t["completion"],
             "completion_tokens_per_s": t["completion"] / t["model"] if t["model"] else None}
            for n, t in turns.items()
        ]
    return report


def everything(eps):
    rows = []
    all_turns = []
    for ep in eps:
        analysis = analyse(ep)
        turns = per_turn(analysis)
        rows.append(episode_summary(analysis, turns))
        all_turns.extend(turns.values())
    n = len(rows)
    succeeded = sum(bool(r["success"]) for r in rows)
    tot = {k: sum(r[TIME_KEYS[k]] for r in rows) for k in ("wall", "open", "model", "sim", "harness")}
    agent = tot["wall"] - tot["open"]
    print(f"{n} episodes, {succeeded} succeeded; "
          f"summed wall {tot['wall'] / 3600:.2f} h (episodes overlap when MAX_RUNNING > 1, so this is not the sweep's duration)")
    means = {k: seconds / n for k, seconds in tot.items()}
    print("mean per episode (seconds):  " + "  ".join(f"{k} {seconds:.1f}" for k, seconds in means.items()))
    shares = None
    if agent > 0:
        shares = {k: 100 * tot[k] / agent for k in ("model", "sim", "harness")}
        print("share of the agent time (wall - open):  " + "  ".join(
            f"{k} {share:.1f}%" for k, share in shares.items()))
    model_turn_stats = stats([t["model"] for t in all_turns])
    token_turn_stats = stats([t["completion"] for t in all_turns])
    generated = sum(r["generated_tokens"] for r in rows)
    if all_turns:
        print(f"model per turn over all {len(all_turns)} turns: mean {model_turn_stats['mean']:.2f} s, "
              f"median {model_turn_stats['median']:.2f} s, p95 {model_turn_stats['p95']:.2f} s, "
              f"max {model_turn_stats['max']:.2f} s")
        print(f"generated tokens: {generated / n:.0f} per episode on average "
              f"({generated} in total); per turn mean {token_turn_stats['mean']:.1f}, "
              f"median {token_turn_stats['median']:.0f}, p95 {token_turn_stats['p95']:.0f}, max {token_turn_stats['max']}")
    walls = stats([r["wall_s"] for r in rows])
    print(f"episode wall: median {walls['median']:.1f} s, p95 {walls['p95']:.1f} s, max {walls['max']:.1f} s")

    print()
    print(f"{'episode':<46s}{'ok':>3s}{'turns':>6s}{'wall':>8s}{'open':>7s}{'model':>8s}{'sim':>8s}{'harness':>9s}{'sam3':>7s}{'m/turn':>8s}{'gen tok':>9s}{'tok/turn':>9s}")
    for r in rows:
        m_per_turn = r["model_s_per_turn"]
        tok_per_turn = r["generated_tokens_per_turn"]
        model_text = f"{m_per_turn:.2f}" if m_per_turn is not None else "n/a"
        token_text = f"{tok_per_turn:.1f}" if tok_per_turn is not None else "n/a"
        print(f"{r['episode'][:45]:<46s}{'Y' if r['success'] else 'n':>3s}{r['turns'] or 0:>6}"
              f"{r['wall_s']:8.1f}{r['open_s']:7.1f}{r['model_s']:8.1f}{r['simulation_s']:8.1f}"
              f"{r['harness_s']:9.1f}{r['sam3_request_sum_s']:7.1f}{model_text:>8s}"
              f"{r['generated_tokens']:9d}{token_text:>9s}")

    return {
        "mode": "all", "episode_count": n, "succeeded": succeeded,
        "summed_wall_s": tot["wall"], "mean_per_episode_s": {TIME_KEYS[k]: v for k, v in means.items()},
        "agent_time_share_pct": shares, "episode_wall_seconds": walls, "model_turn_seconds": model_turn_stats,
        "generated_tokens": generated, "generated_tokens_per_episode": generated / n, "turn_tokens": token_turn_stats,
        "episodes": rows,
    }


def main():
    args = sys.argv[1:]
    every = "--all" in args
    show_turns = "--turns" in args
    args = [x for x in args if x not in ("--all", "--turns")]
    if len(args) != 1:
        sys.exit(__doc__)
    input_dir = Path(args[0])
    directory = input_dir.resolve()
    eps = finished(directory)
    if not eps:
        sys.exit(f"no finished episode (result.json) under {args[0]}")
    report_dir = Path(__file__).resolve().parents[2] / "harness" / "results_stat"
    if every:
        source = directory
        run_name = input_dir.name if input_dir.name not in ("", "..") else source.name
        output = report_dir / f"{run_name}.json"
        report = everything(eps)
    else:
        source = eps[-1]
        output = report_dir / source.parent.name / f"{source.name}.json"
        report = detail(analyse(source), show_turns)
    try:
        write_report(output, source, report)
    except OSError as exc:
        sys.exit(f"cannot save timing report to {output}: {exc}")
    print(f"\nSaved timing report to {output}")


if __name__ == "__main__":
    main()
