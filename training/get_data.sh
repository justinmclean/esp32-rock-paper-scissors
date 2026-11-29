#!/bin/bash
# Download Brockbank & Vul's recorded rock, paper, scissors games into data/ (7 MB in all).
# They are not included in this repo.
#   rps_v2_data.RData, rps_v3_data.RData: people against fixed-pattern and learning bots,
#       CC0 1.0 (github.com/erik-brockbank/rps-bot-manuscript-public)
#   rps_v1_data.csv: people against people (github.com/erik-brockbank/rps; no licence stated)
set -e
cd "$(dirname "$0")/.."
mkdir -p data
for f in rps_v2_data.RData rps_v3_data.RData; do
  curl -sfL -o "data/$f" "https://github.com/erik-brockbank/rps-bot-manuscript-public/raw/main/data/$f"
done
curl -sfL -o data/rps_v1_data.csv "https://raw.githubusercontent.com/erik-brockbank/rps/HEAD/analysis/rps_v1_data.csv"
ls -la data/
