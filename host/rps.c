/* Rock, paper, scissors against the learner, on a computer: the same model and training
 * as the CoreS3 (firmware/src/rps_model.h).
 *
 *   cc -O2 -o rps host/rps.c -lm
 *   ./rps                 play in the terminal (r, p or s each round, q to stop)
 *   ./rps --test          the learner against players with known habits, to check it
 *                         beats patterns and only breaks even against a random player
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../firmware/src/rps_model.h"

static const char *NAME[3] = {"rock", "paper", "scissors"};

/* Players with known habits. They see their own and its previous moves. */
typedef struct { const char *name; int (*move)(int round, int my_last, int its_last, int result, uint32_t *rng); } Player;

static uint32_t xr(uint32_t *s) { *s ^= *s << 13; *s ^= *s >> 17; *s ^= *s << 5; return *s; }
static int p_random(int n, int me, int it, int res, uint32_t *g) { return xr(g) % 3; }
static int p_rock(int n, int me, int it, int res, uint32_t *g) { return ROCK; }
static int p_biased(int n, int me, int it, int res, uint32_t *g) { return xr(g) % 2 ? ROCK : xr(g) % 3; }
static int p_cycle(int n, int me, int it, int res, uint32_t *g) { return n % 3; }
static int p_wsls(int n, int me, int it, int res, uint32_t *g) {   /* win stay, lose shift */
  if (n == 0) return xr(g) % 3;
  return res == 0 ? me : (me + 1) % 3;
}
static int p_beat_last(int n, int me, int it, int res, uint32_t *g) {   /* beat its last move */
  return n == 0 ? xr(g) % 3 : rps_beats(it);
}
static int p_noisy_cycle(int n, int me, int it, int res, uint32_t *g) {   /* a cycle, 30% random */
  return xr(g) % 10 < 3 ? xr(g) % 3 : n % 3;
}

/* Players who try to beat it. */
static int p_counter_counter(int n, int me, int it, int res, uint32_t *g) {
  /* Expects it to play what beats my last throw, and beats that. */
  return n == 0 ? xr(g) % 3 : rps_beats(rps_beats(me));
}
static int p_copy_its_last(int n, int me, int it, int res, uint32_t *g) { return n == 0 ? xr(g) % 3 : it; }
static int its_count[3];
static int p_beat_its_favourite(int n, int me, int it, int res, uint32_t *g) {
  if (n == 0) { its_count[0] = its_count[1] = its_count[2] = 0; return xr(g) % 3; }
  its_count[it]++;
  int f = 0;
  for (int m = 1; m < 3; m++) if (its_count[m] > its_count[f]) f = m;
  return rps_beats(f);
}
static int p_switcher(int n, int me, int it, int res, uint32_t *g) {
  /* Changes habit every 15 rounds: cycle, then always paper, then win-stay lose-shift. */
  int phase = (n / 15) % 3;
  if (phase == 0) return n % 3;
  if (phase == 1) return PAPER;
  return res == 0 ? me : (me + 1) % 3;
}

/* Switches habit when losing: plays one of five habits, and after losing three rounds in a
 * row picks a different one at random. */
static int lose_habit, lose_streak;
static int p_switch_when_losing(int n, int me, int it, int res, uint32_t *g) {
  if (n == 0) { lose_habit = xr(g) % 5; lose_streak = 0; }
  else {
    lose_streak = res == 1 ? lose_streak + 1 : 0;
    if (lose_streak >= 3) { int h; do h = xr(g) % 5; while (h == lose_habit); lose_habit = h; lose_streak = 0; }
  }
  switch (lose_habit) {
    case 0: return n % 3;                                    /* cycle */
    case 1: return (2 * n) % 3;                              /* cycle backwards */
    case 2: return n == 0 ? ROCK : (res == 0 ? me : (me + 1) % 3);   /* win-stay lose-shift */
    case 3: return n == 0 ? PAPER : rps_beats(it);            /* beat its last */
    default: return SCISSORS;                                 /* one move */
  }
}

static void test(void) {
  Player players[] = {{"random", p_random}, {"always rock", p_rock}, {"half rock", p_biased},
                      {"cycles R P S", p_cycle}, {"win-stay lose-shift", p_wsls},
                      {"beats its last move", p_beat_last}, {"cycle, 30% random", p_noisy_cycle},
                      {"counters the counter", p_counter_counter}, {"copies its last move", p_copy_its_last},
                      {"beats its favourite", p_beat_its_favourite}, {"switches every 15", p_switcher},
                      {"switches when losing", p_switch_when_losing}};
  const int GAMES = 50, ROUNDS = 60;
  printf("%-22s %8s %8s %8s %12s\n", "player", "you win", "it wins", "draws", "predicted");
  for (unsigned k = 0; k < sizeof players / sizeof *players; k++) {
    long w[3] = {0}, hits = 0, n = 0;
    for (int g = 0; g < GAMES; g++) {
      Rps r;
      rps_init(&r, 1234 + g);
      uint32_t rng = 99 + g * 7;
      int me = 0, it = 0, res = 2;
      for (int i = 0; i < ROUNDS; i++) {
        int predicted, its = rps_choose(&r, &predicted);
        int mine = players[k].move(i, me, it, res, &rng);
        res = rps_outcome(mine, its);
        w[res]++; hits += predicted == mine; n++;
        rps_learn(&r, mine, its, predicted);
        me = mine; it = its;
      }
    }
    printf("%-22s %7.0f%% %7.0f%% %7.0f%% %11.0f%%\n", players[k].name, 100.0 * w[0] / n,
           100.0 * w[1] / n, 100.0 * w[2] / n, 100.0 * hits / n);
  }
  printf("(%d games of %d rounds each; a perfect learner wins against patterns and breaks even\n"
         " against random, about 33%% each)\n", GAMES, ROUNDS);
}

static void play(void) {
  Rps r;
  rps_init(&r, (uint32_t)time(NULL));
  int score[3] = {0};
  char line[64];
  for (;;) {
    int predicted, its = rps_choose(&r, &predicted);
    printf("\nIt has locked in its move. Your throw (r, p, s, q): ");
    fflush(stdout);
    if (!fgets(line, sizeof line, stdin) || line[0] == 'q') break;
    const char *k = strchr("rps", line[0]);
    if (!k || !line[0]) continue;
    int you = (int)(k - "rps");
    int res = rps_outcome(you, its);
    score[res]++;
    printf("You: %s, it: %s. %s  It predicted %s.\n", NAME[you], NAME[its],
           res == 0 ? "You win!" : res == 1 ? "It wins." : "Draw.", NAME[predicted]);
    rps_learn(&r, you, its, predicted);
    printf("You %d, it %d, draws %d. You are %.0f%% predictable (chance is 33%%).\n",
           score[0], score[1], score[2], 100 * rps_predictable(&r));
  }
}

int main(int argc, char **argv) {
  if (argc > 1 && !strcmp(argv[1], "--test")) test();
  else play();
  return 0;
}
