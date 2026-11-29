// The learner predicts your next throw. It is a small team, all learning as you play:
//   - a tiny neural network that looks at the last three rounds (your throw, its throw,
//     who won) and trains on the device after every round;
//   - counting learners: what you throw after your last throw, your last two throws, your
//     last throw and its result, its last throw, and both last throws together, plus how
//     often you throw each move. Each keeps a fast-forgetting count (catches a new habit in
//     a few rounds) and a slow one (steady against noise);
//   - every one of those also in two shifted forms, for a player who plays one or two
//     steps ahead of it ("it will expect rock, so I'll play paper").
// Each member is scored on how well it has predicted you lately, and the team's prediction
// trusts the best of them most. Shared by the CoreS3 app and the computer version
// (host/rps.c), so both play exactly the same way.
//
// Moves: 0 rock, 1 paper, 2 scissors. A move m beats (m + 2) % 3.
#pragma once
// The fixed human-habits learner, trained on recorded games (training/pretrain.py). Build
// with -DRPS_NO_PRETRAINED to leave it out (training/crossval.py compares the two).
#ifndef RPS_NO_PRETRAINED
#define RPS_PRETRAINED
#include "rps_pretrained.h"
#endif
#include <math.h>
#include <stdint.h>
#include <string.h>

enum { ROCK, PAPER, SCISSORS };
#ifndef RPS_TRUST
#define RPS_TRUST 1.0f
#endif
#ifndef RPS_SKILL_FADE
#define RPS_SKILL_FADE 0.95f
#endif
#ifndef RPS_PRIOR_HEAD
#define RPS_PRIOR_HEAD 8.0f   // starting score of the human-habits learner (crossval: best on real players)
#endif
#ifndef RPS_SHARP
#define RPS_SHARP 30.0f
#endif

#ifndef RPS_STREAK
#define RPS_STREAK 1      // the losing-streak learner
#endif
#ifndef RPS_REJUDGE
#define RPS_REJUDGE 0     // re-judge the team faster after it wins twice in a row (tested: hurt against noisy players)
#endif
enum { RPS_KINDS = 6 + RPS_STREAK,        // counting learners: their contexts, below
       RPS_ROWS = 1 + 3 + 9 + 9 + 3 + 9 + RPS_STREAK * 9,   // rows of counts across the contexts
#ifdef RPS_PRETRAINED
       RPS_BASE = 2 + RPS_KINDS * 2,       // the network, the fixed human-habits network, and
#else                                      // each counting learner fast and slow
       RPS_BASE = 1 + RPS_KINDS * 2,       // the network, and each counting learner fast and slow
#endif
       RPS_TEAM = RPS_BASE * 3,            // each as it is, and shifted one and two steps ahead
       RPS_K = 3,                 // rounds of history the network sees
       RPS_IN = RPS_K * 9,        // per round: your move, its move, outcome (one-hot, 3 each)
       RPS_H = 16,                // hidden units
       RPS_REPLAY = 48,           // recent rounds it trains on after each round
       RPS_EPOCHS = 3 };

static inline int rps_beats(int m) { return (m + 1) % 3; }   // the move that beats m
static inline int rps_outcome(int you, int it) {              // 0 you win, 1 it wins, 2 draw
  return you == it ? 2 : (you == rps_beats(it) ? 0 : 1);
}

typedef struct {
  float w1[RPS_H][RPS_IN], b1[RPS_H], w2[3][RPS_H], b2[3];
  // History, newest last.
  uint8_t you[1024], it[1024];
  int n;                                   // rounds played
  int count[3];                            // how often you threw each
  // Replay buffer: the features before a round, and what you threw.
  float rx[RPS_REPLAY][RPS_IN];
  uint8_t ry[RPS_REPLAY];
  int rn;
  // The counting learners' counts, fading as they age: [0] fast, [1] slow.
  float cnt[2][RPS_ROWS][3];
  // How well each team member has predicted you lately (a fading sum of log-likelihoods).
  float skill[RPS_TEAM];
  // Last 20 predictions, for the "how predictable" score.
  uint8_t hit[20];
  int hits_n;
  uint32_t rng;
  float lr;
} Rps;

static inline uint32_t rps_rand(Rps *r) {      // xorshift32
  r->rng ^= r->rng << 13; r->rng ^= r->rng >> 17; r->rng ^= r->rng << 5;
  return r->rng;
}
static inline float rps_uniform(Rps *r) { return (rps_rand(r) >> 8) / 16777216.0f; }

static void rps_init(Rps *r, uint32_t seed) {
  memset(r, 0, sizeof *r);
  r->rng = seed ? seed : 1;
  r->lr = 0.05f;
#ifdef RPS_PRETRAINED
  // The human-habits learner (and its shifted forms) starts ahead: the others have to
  // prove themselves on this player before they outweigh it.
  r->skill[1] = RPS_PRIOR_HEAD;
#endif
  for (int h = 0; h < RPS_H; h++)
    for (int i = 0; i < RPS_IN; i++) r->w1[h][i] = (rps_uniform(r) - 0.5f) * 0.4f;
  for (int o = 0; o < 3; o++)
    for (int h = 0; h < RPS_H; h++) r->w2[o][h] = (rps_uniform(r) - 0.5f) * 0.4f;
}

// The network's input: the last RPS_K rounds, newest first; missing rounds are zeros.
static void rps_features(const Rps *r, float *x) {
  memset(x, 0, sizeof(float) * RPS_IN);
  for (int k = 0; k < RPS_K && k < r->n; k++) {
    int i = r->n - 1 - k, y = r->you[i % 1024], t = r->it[i % 1024];
    x[k * 9 + y] = 1;
    x[k * 9 + 3 + t] = 1;
    x[k * 9 + 6 + rps_outcome(y, t)] = 1;
  }
}

static void rps_forward(const Rps *r, const float *x, float *hid, float *p) {
  for (int h = 0; h < RPS_H; h++) {
    float s = r->b1[h];
    for (int i = 0; i < RPS_IN; i++) s += r->w1[h][i] * x[i];
    hid[h] = tanhf(s);
  }
  float z[3], mx = -1e30f, sum = 0;
  for (int o = 0; o < 3; o++) {
    z[o] = r->b2[o];
    for (int h = 0; h < RPS_H; h++) z[o] += r->w2[o][h] * hid[h];
    if (z[o] > mx) mx = z[o];
  }
  for (int o = 0; o < 3; o++) { p[o] = expf(z[o] - mx); sum += p[o]; }
  for (int o = 0; o < 3; o++) p[o] /= sum;
}

// One gradient step on (x, your throw y): cross-entropy, plain SGD.
static void rps_step(Rps *r, const float *x, int y) {
  float hid[RPS_H], p[3];
  rps_forward(r, x, hid, p);
  float dz[3], dh[RPS_H];
  for (int o = 0; o < 3; o++) dz[o] = p[o] - (o == y);
  for (int h = 0; h < RPS_H; h++) {
    float s = 0;
    for (int o = 0; o < 3; o++) s += dz[o] * r->w2[o][h];
    dh[h] = s * (1 - hid[h] * hid[h]);
  }
  for (int o = 0; o < 3; o++) {
    for (int h = 0; h < RPS_H; h++) r->w2[o][h] -= r->lr * dz[o] * hid[h];
    r->b2[o] -= r->lr * dz[o];
  }
  for (int h = 0; h < RPS_H; h++) {
    for (int i = 0; i < RPS_IN; i++) if (x[i]) r->w1[h][i] -= r->lr * dh[h] * x[i];
    r->b1[h] -= r->lr * dh[h];
  }
}

// One counting learner's guess: the faded counts in its row, lightly smoothed.
static void rps_row(const float *c, float *p) {
  float t = c[0] + c[1] + c[2] + 0.9f;
  for (int m = 0; m < 3; m++) p[m] = (c[m] + 0.3f) / t;
}

// The row each counting learner looks at for the next throw, or -1 while it has no context:
// how often (1 row), after your last throw (3), your last two (9), your last throw and its
// result (9), its last throw (3), both last throws (9), and your last throw with how many
// rounds in a row you have just lost (none, one, two or more: 9).
static int rps_lost_streak(const Rps *r) {   // rounds in a row you have just lost
  int s = 0;
  for (int i = r->n - 1; i >= 0 && i >= r->n - 1000; i--) {
    if (rps_outcome(r->you[i % 1024], r->it[i % 1024]) != 1) break;
    s++;
  }
  return s;
}

static void rps_rows(const Rps *r, int row[RPS_KINDS]) {
  for (int k = 0; k < RPS_KINDS; k++) row[k] = -1;
  row[0] = 0;
  if (r->n < 1) return;
  int y1 = r->you[(r->n - 1) % 1024], t1 = r->it[(r->n - 1) % 1024];
  row[1] = 1 + y1;
  if (r->n >= 2) row[2] = 4 + r->you[(r->n - 2) % 1024] * 3 + y1;
  row[3] = 13 + y1 * 3 + rps_outcome(y1, t1);
  row[4] = 22 + t1;
  row[5] = 25 + y1 * 3 + t1;
#if RPS_STREAK
  int st = rps_lost_streak(r);
  row[6] = 34 + y1 * 3 + (st > 2 ? 2 : st);
#endif
}

// Every team member's guess at your next throw. A member with no context yet guesses evenly.
static void rps_team(const Rps *r, float p[RPS_TEAM][3]) {
  float x[RPS_IN], hid[RPS_H];
  int row[RPS_KINDS];
  rps_features(r, x);
  rps_forward(r, x, hid, p[0]);
  rps_rows(r, row);
  int first = 1;
#ifdef RPS_PRETRAINED
  // The fixed network: how people in recorded games played after rounds like these. It
  // never changes; the team's scoring decides how much to trust it for this player.
  {
    float z[3], mx = -1e30f, sum = 0;
    for (int h = 0; h < RPS_H; h++) {
      float s = RPS_PRE_B1[h];
      for (int i = 0; i < RPS_IN; i++) s += RPS_PRE_W1[h][i] * x[i];
      hid[h] = tanhf(s);
    }
    for (int o = 0; o < 3; o++) {
      z[o] = RPS_PRE_B2[o];
      for (int h = 0; h < RPS_H; h++) z[o] += RPS_PRE_W2[o][h] * hid[h];
      if (z[o] > mx) mx = z[o];
    }
    for (int o = 0; o < 3; o++) { p[1][o] = expf(z[o] - mx); sum += p[1][o]; }
    for (int o = 0; o < 3; o++) p[1][o] /= sum;
    first = 2;
  }
#endif
  for (int k = 0; k < RPS_KINDS; k++)
    for (int s = 0; s < 2; s++) {
      float *q = p[first + k * 2 + s];
      if (row[k] < 0) q[0] = q[1] = q[2] = 1.0f / 3;
      else rps_row(r->cnt[s][row[k]], q);
    }
  // Shifted: you play what beats its counter (one step), or what beats that (two steps).
  for (int e = 0; e < RPS_BASE; e++)
    for (int sh = 1; sh <= 2; sh++)
      for (int m = 0; m < 3; m++) p[e + sh * RPS_BASE][(m + sh) % 3] = p[e][m];
}

// What it thinks you will throw next: the team's guesses, each weighted by how well that
// member has predicted you lately.
static void rps_predict(const Rps *r, float *p) {
  float t[RPS_TEAM][3], w[RPS_TEAM], mx = -1e30f, sum = 0;
  rps_team(r, t);
  for (int e = 0; e < RPS_TEAM; e++) if (r->skill[e] > mx) mx = r->skill[e];
  for (int e = 0; e < RPS_TEAM; e++) { w[e] = expf((r->skill[e] - mx) * RPS_TRUST); sum += w[e]; }
  for (int m = 0; m < 3; m++) {
    p[m] = 0;
    for (int e = 0; e < RPS_TEAM; e++) p[m] += w[e] / sum * t[e][m];
  }
}

// Its move, chosen before you throw: the best against the prediction, with some chance
// mixed in when the prediction is unsure, so it cannot be read back and exploited.
static int rps_choose(Rps *r, int *predicted) {
  float p[3];
  rps_predict(r, p);
  int best_y = 0;
  for (int m = 1; m < 3; m++) if (p[m] > p[best_y]) best_y = m;
  *predicted = best_y;
  float ev[3], w[3], sum = 0, top = -2;
  for (int m = 0; m < 3; m++) {        // it plays m: wins against (m+2)%3, loses against (m+1)%3
    ev[m] = p[(m + 2) % 3] - p[(m + 1) % 3];
    if (ev[m] > top) top = ev[m];
  }
  for (int m = 0; m < 3; m++) {
    w[m] = expf((ev[m] - top) * RPS_SHARP);   // sharper as the prediction gets surer
    sum += w[m];
  }
  float u = rps_uniform(r) * sum;
  for (int m = 0; m < 3; m++) { u -= w[m]; if (u <= 0) return m; }
  return 2;
}

// After the round: record it, score the prediction, and train on the recent rounds.
static void rps_add(float *row, int m, float fade) {   // fade a row of counts, then count m
  for (int k = 0; k < 3; k++) row[k] *= fade;
  row[m] += 1;
}

static void rps_learn(Rps *r, int you, int it, int predicted) {
  // Score each team member on this round, before anyone learns from it.
  float t[RPS_TEAM][3];
  rps_team(r, t);
  // A person who keeps losing is likely to change how they play, so after it has won two in
  // a row the team is re-judged faster: whoever predicts the new habit takes over sooner.
  float fade = RPS_SKILL_FADE;
#if RPS_REJUDGE
  if (rps_lost_streak(r) >= 2) fade = 0.7f;
#endif
  for (int e = 0; e < RPS_TEAM; e++) r->skill[e] = fade * r->skill[e] + logf(t[e][you] + 1e-4f);
  // The counting learners: fast ones forget quickly, slow ones hold steady.
  int row[RPS_KINDS];
  rps_rows(r, row);
  for (int k = 0; k < RPS_KINDS; k++)
    if (row[k] >= 0) {
      rps_add(r->cnt[0][row[k]], you, 0.75f);
      rps_add(r->cnt[1][row[k]], you, 0.97f);
    }
  // The network.
  float x[RPS_IN];
  rps_features(r, x);                  // what it saw before this round
  int slot = r->n % RPS_REPLAY;        // the most recent rounds, oldest dropped first
  if (r->rn < RPS_REPLAY) r->rn++;
  memcpy(r->rx[slot], x, sizeof x);
  r->ry[slot] = (uint8_t)you;
  r->hit[r->hits_n % 20] = predicted == you;
  r->hits_n++;
  r->you[r->n % 1024] = (uint8_t)you;
  r->it[r->n % 1024] = (uint8_t)it;
  r->n++;
  r->count[you]++;
  for (int e = 0; e < RPS_EPOCHS; e++)
    for (int j = 0; j < r->rn; j++) rps_step(r, r->rx[j], r->ry[j]);
}

// How predictable you are: how often it guessed your throw over the last 20 rounds (or
// fewer, early on). Chance is 33%.
static float rps_predictable(const Rps *r) {
  int n = r->hits_n < 20 ? r->hits_n : 20, s = 0;
  for (int i = 0; i < n; i++) s += r->hit[i];
  return n ? (float)s / n : 0;
}
