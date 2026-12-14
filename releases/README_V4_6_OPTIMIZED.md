# V4.6 optimized candidate — download

The Pine source is packaged as a ZIP and Base64-split into four text files to fit GitHub's file upload limits.

In Termux, run:

```sh
cd "$HOME"
base="https://raw.githubusercontent.com/Miglayskripton/SNIPER-TradingView/opt/v4-6-conservative-performance/releases/POCKET_SNIPER_PRO_V4_6_OPTIMIZED.zip.b64"
curl -L "${base}.part1" -o sniper-v46-part1
curl -L "${base}.part2a" -o sniper-v46-part2a
curl -L "${base}.part2b" -o sniper-v46-part2b
curl -L "${base}.part2c" -o sniper-v46-part2c
cat sniper-v46-part1 sniper-v46-part2a sniper-v46-part2b sniper-v46-part2c | base64 -d > POCKET_SNIPER_PRO_V4_6_OPTIMIZED.zip
unzip -o POCKET_SNIPER_PRO_V4_6_OPTIMIZED.zip -d sniper-v46-optimized
```

The extracted directory contains `POCKET_SNIPER_PRO_V4_6_OPTIMIZED.pine` and `OPTIMIZATION_NOTES.md`.

The original V4.6 source was not modified. The candidate has not yet been compiled or profiled in TradingView; test it against the original before replacing the active chart script.
