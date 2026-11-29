#!/usr/bin/env python3
"""Measure what the human-habits learner adds, by five-fold cross-validation: each fifth of
the recorded players is held out in turn, a fresh human-habits learner is trained on the
rest (pretrain.py --fold), and the learner predicts the held-out players' real games round
by round, with and without it. Prints how often it predicted the next throw.

    $ESP32AI/.venv/bin/python training/crossval.py data/games.npz
"""
import collections
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
EVAL = r'''
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "rps_model.h"
int main(void) {
  FILE *f = fopen(getenv("TESTFILE"), "r");
  char line[8192];
  const char *src[3] = {"people", "fixed bots", "learning bots"};
  long hit[3][4] = {{0}}, n[3][4] = {{0}};
  long early[3][3][4] = {{{0}}};   // first 10/20/30 rounds: predicted, it wins, you win, rounds
  while (fgets(line, sizeof line, f)) {
    char *a = strchr(line, '|'); *a = 0;
    char *b = strchr(a + 1, '|'); *b = 0;
    char *you = a + 1, *opp = b + 1;
    int s = 0;
    for (int k = 0; k < 3; k++) if (!strcmp(line, src[k])) s = k;
    Rps r;
    rps_init(&r, 77);
    int len = (int)strlen(you);
    for (int i = 0; i < len; i++) {
      int pred;
      int it = rps_choose(&r, &pred);
      int y = you[i] - '0', o = opp[i] - '0';
      int band = i < 5 ? 0 : i < 20 ? 1 : i < 60 ? 2 : 3;
      hit[s][band] += pred == y; n[s][band]++;
      for (int e = 0; e < 3; e++)
        if (i < 10 * (e + 1) && len >= 30) {
          int res = rps_outcome(y, it);
          early[s][e][0] += pred == y; early[s][e][1] += res == 1; early[s][e][2] += res == 0; early[s][e][3]++;
        }
      rps_learn(&r, y, o, pred);
    }
  }
  for (int k = 0; k < 3; k++)
    for (int b = 0; b < 4; b++) printf("%d %d %ld %ld\n", k, b, hit[k][b], n[k][b]);
  for (int k = 0; k < 3; k++)
    for (int e = 0; e < 3; e++)
      printf("E %d %d %ld %ld %ld %ld\n", k, e, early[k][e][0], early[k][e][1], early[k][e][2], early[k][e][3]);
}
'''


def main():
    d = np.load(sys.argv[1], allow_pickle=True)
    py = sys.executable
    tot = {0: collections.Counter(), 1: collections.Counter()}
    with tempfile.TemporaryDirectory() as tmp:
        Path(tmp, "eval.c").write_text(EVAL)
        for k in range(5):
            fold = Path(tmp, f"f{k}")
            fold.mkdir()
            # The fold's own human-habits learner, and a copy of the model header beside it so
            # it includes this one rather than the firmware's.
            subprocess.run([py, str(ROOT / "training/pretrain.py"), sys.argv[1], str(fold / "rps_pretrained.h"),
                            "--fold", f"{k}/5"], check=True, capture_output=True)
            (fold / "rps_model.h").write_text((ROOT / "firmware/src/rps_model.h").read_text())
            with open(fold / "test.txt", "w") as f:
                for i in range(len(d["test"])):
                    if i % 5 == k:
                        f.write(f'{d["source"][i]}|{"".join(map(str, d["you"][i]))}|'
                                f'{"".join(map(str, d["opp"][i]))}\n')
            for pre in (0, 1):
                exe = fold / f"e{pre}"
                subprocess.run(["cc", "-O2", "-o", str(exe), str(Path(tmp, "eval.c")), "-lm", "-I", str(fold)]
                               + ([] if pre else ["-DRPS_NO_PRETRAINED"]), check=True)
                out = subprocess.run([str(exe)], env={**os.environ, "TESTFILE": str(fold / "test.txt")},
                                     capture_output=True, text=True, check=True).stdout
                for line in out.split("\n"):
                    if line.startswith("E"):
                        s, e, *v = map(int, line.split()[1:])
                        for j, x in enumerate(v):
                            tot[pre][(s, "e", e, j)] += x
                    elif line.strip():
                        s, b, h, n = map(int, line.split())
                        tot[pre][(s, b, "h")] += h
                        tot[pre][(s, b, "n")] += n
    src = ["people", "fixed bots", "learning bots"]
    bands = ["rounds 1-5", "6-20", "21-60", "61 on"]
    print("how often it predicted the next throw: without -> with the human-habits learner")
    print(f"{'':14}" + "".join(f"{b:>18}" for b in bands))
    pct = lambda p, s, b: 100 * tot[p][(s, b, "h")] / tot[p][(s, b, "n")]
    for s in range(3):
        print(f"{src[s]:14}" + "".join(f"  {pct(0, s, b):5.1f}% -> {pct(1, s, b):5.1f}%" for b in range(4)))
    # Wins are its locked-in move against the throw the player really made. The player was
    # answering a different opponent, so this is a replay, not a live game.
    print("\nfirst 10, 20 and 30 rounds, with the human-habits learner (players with 30+ rounds)")
    print(f"{'':14}{'rounds':>8}{'predicted':>11}{'it wins':>9}{'you win':>9}")
    for s in range(3):
        for e in range(3):
            v = [tot[1][(s, "e", e, j)] for j in range(4)]
            print(f"{src[s] if e == 0 else '':14}{10 * (e + 1):>8}" + "".join(f"{100 * x / v[3]:>10.0f}%" for x in v[:3]))


if __name__ == "__main__":
    main()
