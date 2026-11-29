# ESP32 Rock, Paper, Scissors

Rock, paper, scissors against a small learner on an ESP32-S3 (M5Stack CoreS3). It learns
how you play as you play, training on the device after every round, and starts each game
already knowing common human habits from 102,000 recorded rounds. It locks in its move
before you tap, so it can't cheat: the only way it wins is by predicting you.

| A new game | Playing a pattern | Playing at random |
|---|---|---|
| ![](docs/start.png) | ![](docs/playing.png) | ![](docs/even.png) |

The bar shows how predictable you are over the last 20 rounds. The line marks chance
(33%): stay near it and the learner can't do better than break even.

## How it works

- **It never sees your move first.** Before each round it predicts your throw, picks its
  own move and locks it in. Your tap is scored against that move, then it learns from the
  round and locks in the next one.
- **A team of learners**, all learning as you play, each predicting your next throw:
  - a small neural network (the last 3 rounds, one-hot, into 16 tanh units, out to your
    3 moves) that trains on the device after every round on the last 48 rounds;
  - counting learners: how often you throw each move, and what you throw after your last
    throw, your last two throws, your last throw and its result, its last throw, both last
    throws together, and your last throw during a losing streak (people change tack when
    they are losing). Each keeps a fast-fading count, to catch a new habit in a few rounds,
    and a slow one, to hold steady against noise;
  - **the human-habits network**: the same shape of network, trained beforehand on
    recorded games between people and bots, and fixed. It knows what people open with
    (paper 44%, rock 30%, scissors 26%) and what they tend to do after a win or a loss.
  - every member again in two shifted forms, for a player who thinks a step or two ahead
    ("it will expect rock, so I'll play paper"): 43 members in all.
- **Trust is earned.** Each member is scored on how well it has predicted you lately, and
  the team's prediction leans on the best of them. The human-habits network starts with a
  head start, so the first rounds of a game aren't guesses; once the others know you, they
  take over.
- **Its move** is picked from the team's prediction: mostly the move that beats what it
  expects, with some randomness when it isn't sure.
- **All in `firmware/src/rps_model.h`**, shared by the CoreS3 app, the headless build and
  the computer version, so they all play the same way. A round, learning included, takes
  under 2.5 ms on the CoreS3.

### How good is it?

**Against recorded people.** `training/crossval.py` holds out each fifth of the 345
recorded players in turn, trains a fresh human-habits network on the rest, and plays the
held-out players' real games through the learner round by round. Wins are its locked-in
move against the throw the player really made; those players were answering a different
opponent, so this is a replay, not a live game. Chance is 33% for each column.

| Recorded players | First rounds | Predicted | It wins | You win |
|---|---|---|---|---|
| People against people | 10 | 44% | 43% | 28% |
| | 20 | 44% | 43% | 27% |
| | 30 | 44% | 43% | 27% |
| People against learning bots | 10 | 44% | 45% | 26% |
| | 20 | 45% | 44% | 25% |
| | 30 | 44% | 44% | 25% |
| People against fixed-pattern bots | 10 | 51% | 49% | 22% |
| | 20 | 51% | 50% | 22% |
| | 30 | 53% | 52% | 22% |

The human-habits network matters most early. How often it predicts the next throw of the
people-against-people players, without and with it:

| Rounds | 1 to 5 | 6 to 20 | 21 to 60 | 61 on |
|---|---|---|---|---|
| Without | 37% | 38% | 44% | 49% |
| With | 44% | 44% | 46% | 49% |

**Against fake players.** `./rps --test` plays 50 games of 60 rounds against each:

| Player | You win | It wins | Draws |
|---|---|---|---|
| Random | 33% | 33% | 34% |
| Always rock | 5% | 95% | 0% |
| Half rock, half random | 23% | 52% | 25% |
| Cycles rock, paper, scissors | 2% | 98% | 0% |
| Win-stay, lose-shift | 3% | 97% | 1% |
| Beats its last move | 4% | 92% | 4% |
| Cycle with 30% random | 19% | 59% | 22% |
| Counters the counter | 1% | 91% | 8% |
| Copies its last move | 4% | 92% | 4% |
| Beats its favourite | 21% | 65% | 14% |
| Switches strategy every 15 rounds | 5% | 90% | 6% |
| Switches strategy when losing | 14% | 57% | 28% |

A random player always breaks even: no learner can beat true randomness. Anything with a
pattern loses, and a plain cycle is caught within about five rounds.

## Run it

### On a computer (no ESP32 needed)

`host/rps.c` uses the same learner as the device. It only needs a C compiler. From the
repo root:

```bash
cc -O2 -Ifirmware/src -o rps host/rps.c -lm
```

```bash
./rps
```

Type r, p or s each round (or a string of them), q to stop. `./rps --test` plays the fake
players above.

### On an M5Stack CoreS3 (screen and touch)

Needs [PlatformIO](https://platformio.org). From `firmware/`:

```bash
pio run -e m5stack-cores3 -t upload
```

Tap rock, paper or scissors. **New** (top right), or a long press, starts a new game. There
is no model to upload: the human-habits network is compiled in (`rps_pretrained.h`, 2 KB).
Over serial (115200) you can also type r, p or s, `new` or `stat`;
`tools/screenshot.py` saves the screen.

### On any ESP32-S3 board (no screen)

The `esp32s3-headless` build plays over serial on any ESP32-S3 board, such as an
ESP32-S3-DevKitC-1:

```bash
pio run -e esp32s3-headless -t upload
```

Type r, p or s (or a string of them), `new` for a new game or `stat` for the score.

## Train it yourself

The learners on the device need no training beforehand. The human-habits network does:

1. Set up a Python environment with `numpy`, `torch`, `pandas` and `pyreadr`.

2. Download the recorded games (7 MB; they are not included here):

   ```bash
   training/get_data.sh
   ```

3. Turn them into per-player move sequences (10% of players held out as a test set):

   ```bash
   python training/prepare_games.py data/ data/games.npz
   ```

4. Train the network on all the players and write the header the firmware includes, and
   the weights (under a minute):

   ```bash
   python training/pretrain.py data/games.npz firmware/src/rps_pretrained.h --all --weights weights/rps-human-habits.safetensors
   ```

5. Measure it with five-fold cross-validation (under a minute):

   ```bash
   python training/crossval.py data/games.npz
   ```

The trained weights are also in `weights/rps-human-habits.safetensors` (2.4 KB) and on
Hugging Face:
[jmclean/esp32-rock-paper-scissors](https://huggingface.co/jmclean/esp32-rock-paper-scissors).

## Licences and credits

- **Code and weights:** MIT (`LICENSE`).
- **Data:** the human-habits network is trained on rock, paper, scissors games recorded by
  Erik Brockbank and Edward Vul at UC San Diego:
  - people against fixed-pattern and learning bots,
    [rps-bot-manuscript-public](https://github.com/erik-brockbank/rps-bot-manuscript-public)
    (CC0 1.0), from Brockbank & Vul, *Repeated rock, paper, scissors play reveals limits
    in adaptive sequential behavior*, Cognitive Psychology (2024);
  - people against people, [rps](https://github.com/erik-brockbank/rps), from Brockbank &
    Vul, *Formalizing opponent modeling with the rock, paper, scissors game*, Games (2021).

  The games are not redistributed here; `training/get_data.sh` downloads them from those
  repositories.
