# Vibration Trend Classification and Onset Estimation

[![make.fun · u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/luthfi130502/vibration-trend-classification-20261130/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/luthfi130502/vibration-trend-classification-20261130/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Entry for the make.fun bounty [Vibration Trend Classification and Onset Estimation](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08).

## What it does

`main.py` (Python 3.13, standard library only) reads a vibration time series and classifies its trend shape — `sustained_rise`, `step_stable`, `spike_recovery`, `no_change`, or `insufficient_data` — and estimates the onset time of the change when one is present.

The analysis works in log10 space: it splits the series at large level gaps, removes isolated glitches, builds a smoothed level curve, then searches for step/rise/kink changepoints with prefix-sum statistics gated by median and MAD thresholds. Shape classification uses index-based quartiles plus a raw-reading spike test, and the onset is refined per shape. The program is fully deterministic — two runs on the same input produce byte-identical output.

## Running

The program follows the make.fun harness contract: it reads cases from the directory named by `MAKEFUN_INPUT_DIR` and writes results to `MAKEFUN_OUTPUT_DIR`.

```sh
MAKEFUN_INPUT_DIR=<input-dir> MAKEFUN_OUTPUT_DIR=<output-dir> python3 main.py
```

On the public development set (8 cases) it scores 8/8, with every onset inside its tolerance bracket.

## License

MIT — see `LICENSE`.
