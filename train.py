"""Evolutionary trainer for the poker bot.

Creates several bot variants (copies of mybot with small parameter and neural-network
weight changes), plays them against each other and a fixed champion bot in the league
format via localplay.py, keeps the best performers, mutates them, and repeats for
several generations.

Multi-seed scoring: each bot is evaluated on several random seeds and the average
score is used for ranking, which reduces noise from luck.

Usage:
    python train.py --generations 10 --deals 150 --population 6 --eliminate 1
"""

from __future__ import annotations

import argparse
import json
import random
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
MYBOT = ROOT / "mybot"
LOCALPLAY = ROOT / "localplay.py"

PARAM_RANGES = {
    "preflop_suited_boost": (5.0, 15.0, 1.0),
    "preflop_conn_boost": (2.0, 10.0, 0.8),
    "preflop_gap2_boost": (1.0, 6.0, 0.5),
    "preflop_high_boost": (1.0, 8.0, 0.6),
    "raise_decay_k": (0.1, 0.9, 0.08),
    "three_bet_decay_k": (0.05, 0.5, 0.04),
    "aggression": (0.7, 1.4, 0.08),
    "risk_tolerance": (0.7, 1.4, 0.08),
    "nn_threshold": (0.0, 0.25, 0.03),
    "explore": (0.0, 0.15, 0.02),
}


def default_params() -> dict:
    return {
        "preflop_suited_boost": 10.0,
        "preflop_conn_boost": 6.0,
        "preflop_gap2_boost": 3.0,
        "preflop_high_boost": 4.0,
        "raise_decay_k": 0.45,
        "three_bet_decay_k": 0.20,
        "aggression": 1.0,
        "risk_tolerance": 1.0,
        "nn_enabled": True,
        "nn_threshold": 0.0,
        "explore": 0.0,
    }


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def mutate_one_param(p: dict, rng: random.Random) -> dict:
    out = dict(p)
    k = rng.choice(list(PARAM_RANGES.keys()))
    if k in out:
        lo, hi, std = PARAM_RANGES[k]
        out[k] = clamp(out[k] + rng.gauss(0.0, std), lo, hi)
    return out


def mutate_weights(w: dict, rng: random.Random, std: float = 0.01) -> dict:
    out = {}
    for k, arr in w.items():
        noise = np.random.default_rng(rng.randrange(1 << 30)).normal(
            0.0, std, size=arr.shape
        ).astype(arr.dtype)
        out[k] = (arr + noise).astype(arr.dtype)
    return out


def crossover_params(a: dict, b: dict, rng: random.Random) -> dict:
    out = {}
    for k in default_params():
        if k == "nn_enabled":
            out[k] = bool(a.get(k, True)) if rng.random() < 0.5 else bool(b.get(k, True))
            continue
        va = a.get(k, default_params()[k])
        vb = b.get(k, default_params()[k])
        base = (va + vb) / 2.0
        lo, hi, std = PARAM_RANGES.get(k, (None, None, 0.0))
        if lo is not None:
            out[k] = clamp(base + rng.gauss(0.0, std), lo, hi)
        else:
            out[k] = base
    out["nn_enabled"] = bool(out.get("nn_enabled", True))
    return out


def crossover_weights(a: dict, b: dict, rng: random.Random, std: float = 0.005) -> dict:
    out = {}
    for k in a:
        base = (a[k] + b[k]) / 2.0
        noise = np.random.default_rng(rng.randrange(1 << 30)).normal(
            0.0, std, size=base.shape
        ).astype(base.dtype)
        out[k] = (base + noise).astype(base.dtype)
    return out


def load_weights(path: Path):
    if not path.exists():
        return None
    d = np.load(path)
    return {k: d[k].copy() for k in d.files}


def save_weights(path: Path, w: dict):
    np.savez_compressed(path, **w)


def make_individual(folder: Path, params: dict, weights: dict | None,
                    template: Path = MYBOT):
    if folder.exists():
        shutil.rmtree(folder)
    shutil.copytree(template, folder)
    params = dict(params)
    params["nn_enabled"] = bool(params.get("nn_enabled", True))
    (folder / "params.json").write_text(json.dumps(params, indent=2))
    if weights is not None:
        save_weights(folder / "weights.npz", weights)


def run_match(folders: list[Path], deals: int, seed: int) -> dict[str, float]:
    cmd = [sys.executable, str(LOCALPLAY)] + [str(f) for f in folders] + [
        "--deals",
        str(deals),
        "--seed",
        str(seed),
    ]
    proc = subprocess.run(
        cmd, capture_output=True, text=True, cwd=str(ROOT), timeout=600
    )
    text = proc.stdout + "\n" + proc.stderr
    scores = {}
    for line in text.splitlines():
        m = re.match(r"^(\S+)\s+([+-]?\d+\.\d+)", line.strip())
        if m:
            name = m.group(1)
            base = name.split("#")[0]
            try:
                scores[base] = float(m.group(2))
            except ValueError:
                pass
    if not scores:
        print("MATCH OUTPUT:\n" + text[-2000:], file=sys.stderr)
    return scores


def multi_seed_scores(folders: list[Path], deals: int, seeds: list[int]) -> dict[str, float]:
    avg: dict[str, float] = {}
    counts: dict[str, int] = {}
    for s in seeds:
        sc = run_match(folders, deals, s)
        for folder, val in sc.items():
            avg[folder] = avg.get(folder, 0.0) + val
            counts[folder] = counts.get(folder, 0) + 1
    for f in avg:
        avg[f] /= counts.get(f, 1)
    return avg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--generations", type=int, default=10)
    ap.add_argument("--deals", type=int, default=150)
    ap.add_argument("--population", type=int, default=6)
    ap.add_argument("--eliminate", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workdir", default="variants")
    ap.add_argument("--weight-noise", type=float, default=0.01)
    args = ap.parse_args()

    workdir = ROOT / args.workdir
    for _ in range(5):
        shutil.rmtree(workdir, ignore_errors=True)
        if not workdir.exists():
            break
        time.sleep(0.5)
    workdir.mkdir(parents=True, exist_ok=True)

    # fixed champion (strong opponent baseline)
    champion_dir = ROOT / "champion"
    if not champion_dir.exists():
        shutil.copytree(MYBOT, champion_dir)
    champion_weights = load_weights(champion_dir / "weights.npz")
    champion_params = default_params()
    (champion_dir / "params.json").write_text(json.dumps(champion_params, indent=2))

    rng = random.Random(args.seed)
    seeds = [42, 7, 123]

    # initial population: 5 variants
    population = []
    for _ in range(args.population - 1):
        params = default_params()
        weights = None
        if champion_weights is not None:
            weights = {k: v.copy() for k, v in champion_weights.items()}
        population.append((params, weights))

    def _rmtree(p):
        for _ in range(5):
            try:
                shutil.rmtree(p, ignore_errors=True)
                if not p.exists():
                    return
            except Exception:
                pass
            time.sleep(0.5)

    best_overall = (float("-inf"), None, None)  # (rel_score, params, weights)

    for gen in range(args.generations):
        gen_dir = workdir / f"gen{gen}"
        _rmtree(gen_dir)
        gen_dir.mkdir(parents=True)

        # build variant folders
        variant_folders = []
        for i, (params, weights) in enumerate(population):
            folder = gen_dir / f"bot{i}"
            make_individual(folder, params, weights)
            variant_folders.append(folder)

        match_folders = [champion_dir] + variant_folders  # 6 folders total

        print(f"\n=== Generation {gen}: {len(match_folders)} bots, {args.deals} deals, {len(seeds)} seeds ===")
        avg_scores = multi_seed_scores(match_folders, args.deals, seeds)

        champ_name = champion_dir.name
        champ_avg = avg_scores.get(champ_name, 0.0)

        # relative scores vs champion
        rel: dict[str, float] = {}
        for folder in variant_folders:
            bot_avg = avg_scores.get(folder.name, 0.0)
            rel[folder.name] = bot_avg - champ_avg

        ranked = sorted(rel.items(), key=lambda x: x[1], reverse=True)
        for name, sc in ranked:
            print(f"  {name}: rel={sc:+.2f} (avg={avg_scores.get(name,0.0):+.1f} vs champ {champ_avg:+.1f})")

        # survivors: top (5 - eliminate) variants
        num_keep = (args.population - 1) - args.eliminate
        survivor_names = [name for name, _ in ranked[:num_keep]]

        # map folder name -> (params, weights) from current population
        name_to_ind = {gen_dir / f"bot{i}": (params, weights)
                       for i, (params, weights) in enumerate(population)}
        # simpler: index by i
        survivors = []
        for name, _ in ranked[:num_keep]:
            i = int(name.replace("bot", ""))
            survivors.append(population[i])

        # children to reach (population-1) variants
        new_pop = list(survivors)
        while len(new_pop) < args.population - 1:
            if len(survivors) >= 2 and rng.random() < 0.7:
                pa = rng.choice(survivors)
                pb = rng.choice(survivors)
                child_params = crossover_params(pa[0], pb[0], rng)
                if pa[1] is not None and pb[1] is not None:
                    child_weights = crossover_weights(pa[1], pb[1], rng,
                                                     std=args.weight_noise * 0.5)
                else:
                    child_weights = None
            else:
                parent = rng.choice(survivors)
                child_params = mutate_one_param(parent[0], rng)
                if parent[1] is not None:
                    child_weights = mutate_weights(parent[1], rng, std=args.weight_noise)
                else:
                    child_weights = None
            # extra mutation pass (one param) for diversity
            child_params = mutate_one_param(child_params, rng)
            if child_weights is not None:
                child_weights = mutate_weights(child_weights, rng,
                                             std=args.weight_noise * 0.5)
            new_pop.append((child_params, child_weights))

        # best overall tracking (relative to champion)
        best_rel = ranked[0][1]
        best_i = int(ranked[0][0].replace("bot", ""))
        best_params = population[best_i][0]
        best_weights = population[best_i][1]
        if best_rel > best_overall[0]:
            best_overall = (best_rel, best_params, best_weights)
            best_dir = ROOT / "best_bot"
            _rmtree(best_dir)
            best_folder = gen_dir / ranked[0][0]
            shutil.copytree(best_folder, best_dir, dirs_exist_ok=True)
            best_params = dict(best_params)
            best_params["nn_enabled"] = bool(best_params.get("nn_enabled", True))
            (best_dir / "params.json").write_text(
                json.dumps(best_params, indent=2)
            )
            if best_weights is not None:
                save_weights(best_dir / "weights.npz", best_weights)
            print(
                f"  -> new best saved to best_bot/ (rel={best_rel:+.2f} mbb/hand vs champion)"
            )

        population = new_pop
        time.sleep(0.3)

    print("\n=== Training done ===")
    if best_overall[0] > float("-inf"):
        print(
            f"Best relative score: {best_overall[0]:+.2f} mbb/hand vs champion "
            f"(saved in best_bot/)"
        )
        print("Best params:")
        print(json.dumps(best_overall[1], indent=2))
    else:
        print("No scores parsed across generations.")


if __name__ == "__main__":
    main()
