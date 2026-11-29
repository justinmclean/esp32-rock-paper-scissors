#!/usr/bin/env python3
"""Turn Brockbank & Vul's rock, paper, scissors data into per-player move sequences.

    $ESP32AI/.venv/bin/python training/prepare_games.py data/ data/games.npz

Reads, from data/ (download them first; see README):
  rps_v1_data.csv      people against people (github.com/erik-brockbank/rps)
  rps_v2_data.RData    people against fixed-pattern bots (CC0,
  rps_v3_data.RData    people against learning bots       github.com/erik-brockbank/rps-bot-manuscript-public)

Writes one sequence per human player: their throws and their opponent's, in round order
(0 rock, 1 paper, 2 scissors), with the set it came from. Players whose game is missing
rounds are left out. Every player is in exactly one of train / test (10% held out, by player),
so test players are never trained on. Nothing else (ids, timings, course-credit codes) is kept.
"""
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyreadr

MOVE = {"rock": 0, "paper": 1, "scissors": 2}


def games(df, source):
    """(you, opponent) sequences for each human in each game."""
    df = df[df["player_move"].isin(MOVE)].copy()
    df["m"] = df["player_move"].map(MOVE)
    out = []
    for _, g in df.groupby("game_id"):
        players = g["player_id"].unique()
        if len(players) != 2:
            continue
        seqs = {p: g[g["player_id"] == p].sort_values("round_index") for p in players}
        rounds = [set(s["round_index"]) for s in seqs.values()]
        if rounds[0] != rounds[1] or len(rounds[0]) < 30:
            continue
        for p in players:
            if "is_bot" in g.columns and seqs[p]["is_bot"].iloc[0] == 1:
                continue                     # only the humans
            q = [o for o in players if o != p][0]
            out.append((source, seqs[p]["m"].to_numpy(np.uint8), seqs[q]["m"].to_numpy(np.uint8)))
    return out


def main():
    src, dst = Path(sys.argv[1]), sys.argv[2]
    all_games = []
    all_games += games(pd.read_csv(src / "rps_v1_data.csv"), "people")
    all_games += games(pyreadr.read_r(str(src / "rps_v2_data.RData"))["bot_data"], "fixed bots")
    all_games += games(pyreadr.read_r(str(src / "rps_v3_data.RData"))["bot_data"], "learning bots")
    random.Random(1).shuffle(all_games)
    test = set(range(0, len(all_games), 10))
    np.savez_compressed(
        dst,
        source=np.array([g[0] for g in all_games]),
        you=np.array([g[1] for g in all_games], dtype=object),
        opp=np.array([g[2] for g in all_games], dtype=object),
        test=np.array([i in test for i in range(len(all_games))]))
    for s in ["people", "fixed bots", "learning bots"]:
        n = [g for g in all_games if g[0] == s]
        print(f"{s:14} {len(n):4} players, {sum(len(g[1]) for g in n):6,} rounds")
    print(f"{len(test)} players held out for testing")


if __name__ == "__main__":
    main()
