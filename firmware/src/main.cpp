// Rock, paper, scissors on the M5Stack CoreS3 (or SE), against a tiny neural network that
// learns your habits as you play (rps_model.h). It locks in its move before you tap, so it
// can't cheat; it can only predict you.
//
// Tap Rock, Paper or Scissors. New (top right), or a long press anywhere, starts a new game. Over serial (115200):
// r, p or s to play, "new", "stat", "tap X Y" (a touch, for testing) and "shot" (the screen
// as raw RGB565 rows).

#include <M5Unified.h>
#include "esp_random.h"
#include "rps_model.h"

static Rps rps;
static int itsMove = 0, itsPredicted = 0;      // locked in before you throw
static int lastYou = -1, lastIt = -1, lastPred = -1;
static int score[3] = {0, 0, 0};               // you, it, draws
static int screenW, screenH;

static const char *NAME[3] = {"Rock", "Paper", "Scissors"};
static const uint16_t BG = TFT_BLACK, BAR = 0x18E3, CARD = 0x2124;

// ---- drawing ---------------------------------------------------------------
static const int BAR_H = 26, BTN_H = 64;

static void icon(int m, int cx, int cy, int s, uint16_t col) {
  auto &d = M5.Display;
  if (m == ROCK) {
    d.fillCircle(cx, cy, s, col);
    d.fillCircle(cx - s / 3, cy - s / 3, s / 4, BG == TFT_BLACK ? 0x7BEF : col);
  } else if (m == PAPER) {
    d.fillRoundRect(cx - s * 3 / 4, cy - s, s * 3 / 2, s * 2, 4, col);
    for (int i = -1; i <= 1; i++) d.drawFastHLine(cx - s / 2, cy + i * s / 2, s, BG);
  } else {
    d.drawWideLine(cx - s, cy - s, cx + s / 2, cy + s / 2, s / 5, col);
    d.drawWideLine(cx + s, cy - s, cx - s / 2, cy + s / 2, s / 5, col);
    d.drawCircle(cx - s / 2, cy + s * 3 / 4, s / 3, col);
    d.drawCircle(cx + s / 2, cy + s * 3 / 4, s / 3, col);
  }
}

// The New game button, at the right of the score bar.
static const int NEW_W = 52;

static void drawBar() {
  auto &d = M5.Display;
  d.fillRect(0, 0, screenW, BAR_H, BAR);
  d.setTextColor(TFT_WHITE, BAR);
  d.setFont(&fonts::Font2);
  int w = screenW - NEW_W - 6;   // the scores share what is left
  d.setTextDatum(middle_left);
  d.drawString("You " + String(score[0]), 6, BAR_H / 2);
  d.setTextDatum(middle_center);
  d.drawString("It " + String(score[1]), w / 2 + 4, BAR_H / 2);
  d.setTextDatum(middle_right);
  d.drawString("Draw " + String(score[2]), w - 2, BAR_H / 2);
  d.fillRoundRect(screenW - NEW_W - 3, 3, NEW_W, BAR_H - 6, 6, TFT_DARKGREEN);
  d.setTextColor(TFT_WHITE, TFT_DARKGREEN);
  d.setTextDatum(middle_center);
  d.drawString("New", screenW - NEW_W / 2 - 3, BAR_H / 2);
}

static void buttonRect(int i, int &x, int &y, int &w, int &h) {
  const int pad = 6;
  w = (screenW - pad * 4) / 3;
  h = BTN_H;
  x = pad + i * (w + pad);
  y = screenH - h - pad;
}

static void drawButtons() {
  auto &d = M5.Display;
  static const uint16_t fill[3] = {0x632C, 0x2A1F, 0xC8A0};   // grey, blue, red
  for (int i = 0; i < 3; i++) {
    int x, y, w, h;
    buttonRect(i, x, y, w, h);
    d.fillRoundRect(x, y, w, h, 8, fill[i]);
    icon(i, x + w / 2, y + 22, 12, TFT_WHITE);
    d.setTextColor(TFT_WHITE, fill[i]);
    d.setFont(&fonts::Font2);
    d.setTextDatum(middle_center);
    d.drawString(NAME[i], x + w / 2, y + h - 12);
  }
}

// The middle: the last round's throws and result, the locked-in card, and how predictable
// you are.
static void drawMiddle() {
  auto &d = M5.Display;
  int top = BAR_H, bottom = screenH - BTN_H - 12;
  d.fillRect(0, top, screenW, bottom - top, BG);
  d.setTextDatum(middle_center);
  if (lastYou < 0) {
    d.setTextColor(TFT_WHITE, BG);
    d.setFont(&fonts::FreeSansBold12pt7b);
    d.drawString("Rock, paper,", screenW / 2, top + 40);
    d.drawString("scissors!", screenW / 2, top + 70);
    d.setFont(&fonts::Font2);
    d.setTextColor(0xBDF7, BG);
    d.drawString("It learns how you play.", screenW / 2, top + 105);
    d.drawString("Can you stay unpredictable?", screenW / 2, top + 125);
  } else {
    int res = rps_outcome(lastYou, lastIt);
    // You on the left, it on the right.
    int cy = top + 52;
    d.fillRoundRect(10, top + 8, screenW / 2 - 15, 92, 8, CARD);
    d.fillRoundRect(screenW / 2 + 5, top + 8, screenW / 2 - 15, 92, 8, CARD);
    icon(lastYou, screenW / 4, cy - 6, 20, res == 0 ? TFT_GREEN : TFT_WHITE);
    icon(lastIt, screenW * 3 / 4, cy - 6, 20, res == 1 ? TFT_GREEN : TFT_WHITE);
    d.setFont(&fonts::Font2);
    d.setTextColor(TFT_WHITE, CARD);
    d.drawString("You: " + String(NAME[lastYou]), screenW / 4, top + 88);
    d.drawString("It: " + String(NAME[lastIt]), screenW * 3 / 4, top + 88);
    d.setFont(&fonts::FreeSansBold12pt7b);
    d.setTextColor(res == 0 ? TFT_GREEN : res == 1 ? TFT_RED : TFT_YELLOW, BG);
    d.drawString(res == 0 ? "You win!" : res == 1 ? "It wins" : "Draw", screenW / 2, top + 114);
    d.setFont(&fonts::Font2);
    d.setTextColor(0xBDF7, BG);
    d.drawString(String("It predicted ") + NAME[lastPred] + (lastPred == lastYou ? " - right" : " - wrong"),
                 screenW / 2, top + 136);
  }
  // How predictable: a bar from 0 to 100%, with chance (33%) marked.
  int by = bottom - 50;
  float p = rps_predictable(&rps);
  d.setFont(&fonts::Font2);
  d.setTextColor(TFT_WHITE, BG);
  d.setTextDatum(middle_left);
  d.drawString(rps.hits_n ? "You are " + String((int)(p * 100 + 0.5f)) + "% predictable" : "Predictable: no rounds yet",
               10, by - 12);
  int bw = screenW - 20;
  d.drawRoundRect(10, by, bw, 14, 4, 0x7BEF);
  if (rps.hits_n) d.fillRoundRect(11, by + 1, (int)((bw - 2) * p), 12, 3, p > 0.45f ? TFT_RED : p > 0.38f ? TFT_ORANGE : TFT_GREEN);
  int cx = 10 + bw / 3;
  d.drawFastVLine(cx, by - 3, 20, TFT_WHITE);
  d.setTextDatum(top_center);
  d.setTextColor(0x7BEF, BG);
  d.drawString("chance", cx, by + 16);
  // The locked-in card.
  d.setTextDatum(bottom_center);
  d.setTextColor(0x7BEF, BG);
  d.drawString("It has locked in its next move", screenW / 2, bottom);
}

static void drawAll() {
  M5.Display.fillScreen(BG);
  drawBar();
  drawMiddle();
  drawButtons();
}

// ---- the game --------------------------------------------------------------
static void lockIn() { itsMove = rps_choose(&rps, &itsPredicted); }

static void newGame() {
  rps_init(&rps, esp_random());
  score[0] = score[1] = score[2] = 0;
  lastYou = lastIt = lastPred = -1;
  lockIn();
  drawAll();
  Serial.println("new game");
}

static void play(int you) {
  int res = rps_outcome(you, itsMove);
  score[res]++;
  lastYou = you; lastIt = itsMove; lastPred = itsPredicted;
  uint32_t t0 = micros();
  rps_learn(&rps, you, itsMove, itsPredicted);   // trains on the recent rounds
  uint32_t train_us = micros() - t0;
  Serial.printf("round %d: you %s, it %s (predicted %s): %s. You %d, it %d, draws %d. "
                "%.0f%% predictable. Trained in %lu us\n", rps.n, NAME[you], NAME[lastIt],
                NAME[lastPred], res == 0 ? "you win" : res == 1 ? "it wins" : "draw",
                score[0], score[1], score[2], 100 * rps_predictable(&rps), (unsigned long)train_us);
  lockIn();                                      // its next move, before you see this result
  drawBar();
  drawMiddle();
}

// ---- serial ----------------------------------------------------------------
static void screenshot() {
  static uint16_t row[320];
  Serial.printf("SHOT %d %d\n", screenW, screenH);
  for (int y = 0; y < screenH; y++) {
    M5.Display.readRect(0, y, screenW, 1, row);
    Serial.write((const uint8_t *)row, screenW * 2);
  }
  Serial.flush();
}

static bool fakeTap = false;   // "tap X Y" over serial: a touch there, for testing
static int fakeX, fakeY;

static void serialCommand(const char *line) {
  if (!strncmp(line, "tap ", 4)) { fakeTap = sscanf(line + 4, "%d %d", &fakeX, &fakeY) == 2; return; }
  if (!strcmp(line, "new")) newGame();
  else if (!strcmp(line, "shot")) screenshot();
  else if (!strcmp(line, "stat"))
    Serial.printf("rounds %d, you %d, it %d, draws %d, %.0f%% predictable\n", rps.n, score[0],
                  score[1], score[2], 100 * rps_predictable(&rps));
  else
    for (const char *c = line; *c; c++) {
      const char *k = strchr("rps", *c);
      if (k) play((int)(k - "rps"));
    }
}

void setup() {
  auto cfg = M5.config();
  M5.begin(cfg);
  Serial.begin(115200);
  M5.Display.setRotation(1);
  screenW = M5.Display.width();
  screenH = M5.Display.height();
  Serial.println("\n=== Rock Paper Scissors ===");
  newGame();
}

void loop() {
  M5.update();
  static char line[64];
  static int len = 0;
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\r' || c == '\n') {
      if (len) { line[len] = 0; serialCommand(line); len = 0; }
    } else if (len < 63) line[len++] = c;
  }
  auto t = M5.Touch.getDetail();
  if (t.wasHold()) { newGame(); return; }
  bool click = t.wasClicked() || fakeTap;
  int tx = fakeTap ? fakeX : t.x, ty = fakeTap ? fakeY : t.y;
  fakeTap = false;
  if (click) {
    if (ty < BAR_H + 6 && tx >= screenW - NEW_W - 10) { newGame(); return; }
    for (int i = 0; i < 3; i++) {
      int x, y, w, h;
      buttonRect(i, x, y, w, h);
      if (tx >= x && tx < x + w && ty >= y && ty < y + h) { play(i); break; }
    }
  }
  delay(10);
}
