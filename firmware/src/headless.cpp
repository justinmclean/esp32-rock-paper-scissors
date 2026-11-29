// Rock, paper, scissors without a screen: for any ESP32-S3 board. Over serial (115200),
// type r, p or s (or a string of them) to play, "new" for a new game, "stat" for the score.
// The same learner as the CoreS3 app (rps_model.h); it locks in its move before reading yours.

#include <Arduino.h>
#include "esp_random.h"
#include "rps_model.h"

static Rps rps;
static int itsMove, itsPredicted, score[3];
static const char *NAME[3] = {"rock", "paper", "scissors"};

static void lockIn() { itsMove = rps_choose(&rps, &itsPredicted); }

static void newGame() {
  rps_init(&rps, esp_random());
  score[0] = score[1] = score[2] = 0;
  lockIn();
  Serial.println("New game. It has locked in its move: r, p or s?");
}

static void play(int you) {
  int res = rps_outcome(you, itsMove);
  score[res]++;
  rps_learn(&rps, you, itsMove, itsPredicted);
  Serial.printf("You %s, it %s: %s (it predicted %s). You %d, it %d, draws %d. %.0f%% predictable.\n",
                NAME[you], NAME[itsMove], res == 0 ? "you win" : res == 1 ? "it wins" : "draw",
                NAME[itsPredicted], score[0], score[1], score[2], 100 * rps_predictable(&rps));
  lockIn();
}

void setup() {
  Serial.begin(115200);
  delay(1500);
  Serial.println("\n=== Rock Paper Scissors (no screen) ===");
  newGame();
}

void loop() {
  static char line[64];
  static int len = 0;
  while (Serial.available()) {
    char c = Serial.read();
    if (c != '\r' && c != '\n') { if (len < 63) line[len++] = c; continue; }
    if (!len) continue;
    line[len] = 0;
    len = 0;
    if (!strcmp(line, "new")) newGame();
    else if (!strcmp(line, "stat"))
      Serial.printf("rounds %d, you %d, it %d, draws %d\n", rps.n, score[0], score[1], score[2]);
    else
      for (const char *p = line; *p; p++) {
        const char *k = strchr("rps", *p);
        if (k) play((int)(k - "rps"));
      }
  }
  delay(5);
}
