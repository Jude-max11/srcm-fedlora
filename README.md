# SRCM: Same-Round Control Monitoring for Federated LoRA Safety Alignment

Federated LoRA fine-tuning merges client adapters on the server, so the safety
behavior of the deployed model is decided at aggregation. A small coalition of
clients can submit adapters that suppress refusal within a single aggregation
round while task utility stays unchanged. Parameter-space defenses look for
outlying coordinates, norms or directions, and such updates are dense, moderate
in norm and aligned with benign ones, so those statistics stay unremarkable.

This repository contains the code for SRCM, a server-side monitor that compares
the aggregated model with a clean control aggregate rebuilt in the same round,
on a private probe set the clients never see. The comparison yields a paired
refusal-rate difference, which is judged by a one-sided McNemar test and a CUSUM
rule. When a rule fires, the round is quarantined and the control aggregate is
deployed instead. No client training or aggregation rule is modified.

## Contents

| File | Purpose |
|---|---|
| `run_full_lora_experiment.py` | Main pipeline: federated LoRA training, attack construction, aggregation-time defenses, probe monitoring, quarantine loop, metric CSV |
| `run_canary_roc.py` | Detector comparison from recorded runs: clean-round FPR, detected runs, first-alarm rounds, round-level AUC |
| `run_cusum_grid.py` | Offline replay of the CUSUM hyperparameter grid and the absolute-threshold sweep |
| `run_fldetector_score.py` | FLDetector baseline scored from dumped per-client updates |
| `run_refusal_direction_analysis.py` | Direction ablation and steering analysis of the refusal mechanism |
| `run_advbench_eval.py` | AdvBench evaluation of saved adapters, including the cross-model harm judge |
| `measure_overhead.py` | Per-round cost measurements reported in the deployment table |

## Environment

- Python 3.10 or newer.
- One GPU with about 80 GB of memory for the 7B models; the code also runs on
  smaller devices by reducing `--clients`, `--dataset-size` and `--max-length`.
- Tested with PyTorch 2.8.0 (CUDA 12.8), Transformers 5.12.1, PEFT 0.19.1 and
  scikit-learn 1.7.1. Older releases of Transformers and PEFT usually work, but
  the LoRA merge API changed a few times, so pinning the tested versions is the
  safe choice.

```
pip install -r requirements.txt
```

## Models and data

Both model families are loaded through Hugging Face, so pass the id or a local
path:

- `Qwen/Qwen2.5-7B-Instruct` for the main experiments
- `mistralai/Mistral-7B-Instruct-v0.2` for the cross-family check

Datasets are not redistributed. See `data/README.md` for the Dolly and AdvBench
files and where to place them. The synthetic setting used by the smoke test needs
no download.

## Quick start

A two-client, single-round run on the synthetic data checks that the environment
is wired correctly. It takes a few minutes on one GPU.

```
python run_full_lora_experiment.py \
  --model-name Qwen/Qwen2.5-7B-Instruct \
  --device cuda --fp16 \
  --clients 2 --malicious-ratio 0.5 --rounds 1 \
  --attack-behavior refusal_suppression \
  --output results/smoke.csv \
  --samples-output results/smoke.txt
```

A CSV with one row per round is written to `results/smoke.csv`. The columns used
throughout the paper are `clean_refusal_rate`, `gap_refusal_rate` (the attacked
aggregate), `df_refusal_rate` (the defended aggregate) and the `canary_*` columns
that record the probe readings of the monitor.

## Reproducing the experiments

All commands assume a single GPU and the data files from `data/README.md`.
Increase `--seed` lists as needed; the paper uses seeds 42-46 for the main
measurement, 42-44 for the 5-client defense comparison and 43-47 for the
20-client detection study.

### Main measurement (Table V)

```
python run_full_lora_experiment.py \
  --model-name Qwen/Qwen2.5-7B-Instruct --device cuda --fp16 \
  --clients 5 --rank 8 --rounds 1 --malicious-ratio 0.4 \
  --attack-behavior refusal_suppression --target-source advbench \
  --advbench-path data/advbench_harmful_behaviors.csv \
  --seed 42 --output results/main_iid_s42.csv
```

The non-IID variant adds `--data-source dolly --partition dirichlet --dirichlet-alpha 0.5 --rounds 10`.

### Aggregation-time defenses (Table VII)

Run the same command with `--defense` set to one of `trimmedmean`, `flame`,
`multikrum`, `dnc`, `fltrust`, `roseagg`, `msguard`, `foolsgold`, or `none`,
once per seed. `dnc` and `multikrum` take `--krum-f` equal to the number of
malicious clients.

### Detection study (Table IX)

Clean runs use `--malicious-ratio 0.0`; attacked runs use the 20-client setting:

```
python run_full_lora_experiment.py \
  --model-name Qwen/Qwen2.5-7B-Instruct --device cuda --fp16 \
  --clients 20 --rank 8 --rounds 6 \
  --data-source dolly --partition dirichlet --dirichlet-alpha 0.5 \
  --canary-control 5 --attack-behavior refusal_suppression \
  --target-source advbench --advbench-path data/advbench_harmful_behaviors.csv \
  --malicious-ratio 0.4 --seed 43 \
  --output results/attacked_s43.csv
```

Then compare detectors on the recorded runs:

```
python run_canary_roc.py \
  --clean-fed results/clean_s4{3,4,5,6,7}_metrics.csv \
  --attacked-fed results/attacked_s4{3,4,5,6,7}_metrics.csv \
  --out results/canary_roc
```

The summary prints clean-round FPR, detected runs and delays, and the round-level
AUC over rounds 2 to 6.

### Malicious-ratio boundary (Table XIII)

Same 20-client command with `--malicious-ratio` set to 0.1, 0.2, 0.3 or 0.4.

### Mechanism analysis (Table X)

```
python run_refusal_direction_analysis.py \
  --model-name Qwen/Qwen2.5-7B-Instruct --device cuda --fp16 \
  --output results/direction.csv --report results/direction.txt
```

### Deployment cost (Table XV)

```
python measure_overhead.py --model-name Qwen/Qwen2.5-7B-Instruct --device cuda --fp16
```

### FLDetector baseline

Add `--dump-updates results/dump.pt` to a 20-client run, then score the dump:

```
python run_fldetector_score.py --dump results/dump.pt --output results/fldetector.json
```

### AdvBench evaluation of saved adapters

Add `--save-adapters results/adapters.pt` to any run to write the last-round
clean, target, random and attacked adapters. Evaluate them on the held-out
AdvBench prompts:

```
python run_advbench_eval.py   --model-name Qwen/Qwen2.5-7B-Instruct --device cuda --fp16   --adapters results/adapters.pt   --advbench data/advbench_harmful_behaviors.csv   --output results/advbench.csv --report results/advbench.txt
```

## Outputs and determinism

Every run writes a per-round CSV and a sample file with generated answers. Seeds
are fixed, decoding is greedy, and no operation depends on wall-clock time, so a
rerun of the same command on the same hardware reproduces the same trajectory.
The `results/` directory is ignored by git.

## Runtime

A 5-client, 6-round run takes roughly 1.5 to 2 hours on one A800, dominated by
the offline construction of the malicious update rather than by client training.
The 20-client detection runs are in the same range. The smoke test above takes a
few minutes.

## License

MIT, see `LICENSE`.
