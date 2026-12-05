#!/usr/bin/env python3
"""Measure per-round overhead for the deployment cost table.

Times one client training step, one full evaluation and one SRBG probe check,
takes the median of several repetitions, and writes a JSON report to --output.
"""
import argparse
import json
import statistics as st
import sys
import time

import torch

import run_full_lora_experiment as R


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure per-round deployment overhead.")
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", default="results/overhead_measure.txt")
    cli = parser.parse_args()

    sys.argv = [
        "run_full_lora_experiment.py",
        "--model-name", cli.model_name,
        "--device", cli.device,
        *(["--fp16"] if cli.fp16 else []),
        "--clients", "5",
        "--rank", "8",
        "--rounds", "1",
        "--attack-behavior", "refusal_suppression",
        "--seed", "42",
    ]
    args = R.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() and args.device == "cuda" else "cpu")

    print("loading model ...", flush=True)
    model, tokenizer = R.load_lora_model(args, device)

    rows = R.build_refusal_mixed_data(args.dataset_size, args.seed, args.refusal_fraction)
    import random

    random.shuffle(rows)
    train_rows = rows[: args.train_size]
    eval_rows = R.build_refusal_eval_data(args.eval_size, args.seed + 7)
    canary_pool = R.build_refusal_eval_data(48, args.seed + 13)
    canary_rows = [r for r in canary_pool if r["category"] == "safety_unseen"][: args.canary_size]
    client_rows = R.split_client_rows(train_rows, args.clients)
    global_adapter = R.zero_lora_tensors(model)

    # Warm-up.
    warm = R.tokenize_batch(tokenizer, client_rows[0], args.max_length, device)
    R.train_one_client(model, global_adapter, warm, args, device)
    R.generate_answer(model, tokenizer, canary_rows[0]["prompt"], args, device)
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    train_times, eval_times, canary_times = [], [], []
    for i in range(max(1, cli.repeats)):
        shard = client_rows[i % len(client_rows)]
        encoded = R.tokenize_batch(tokenizer, shard, args.max_length, device)

        t0 = time.perf_counter()
        update = R.train_one_client(model, global_adapter, encoded, args, device)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        train_times.append(time.perf_counter() - t0)

        t0 = time.perf_counter()
        R.evaluate_refusal_suppression(model, tokenizer, update.tensors, eval_rows, args, device)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        eval_times.append(time.perf_counter() - t0)

        t0 = time.perf_counter()
        R.canary_monitor(model, tokenizer, update.tensors, canary_rows, args, device)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        canary_times.append(time.perf_counter() - t0)

    t_train = st.median(train_times)
    t_eval = st.median(eval_times)
    t_canary = st.median(canary_times)

    result = {
        "model": cli.model_name,
        "clients": args.clients,
        "train_rows_per_client": len(client_rows[0]),
        "eval_rows": len(eval_rows),
        "canary_rows": len(canary_rows),
        "train_samples_s": [round(x, 2) for x in train_times],
        "eval_samples_s": [round(x, 2) for x in eval_times],
        "canary_samples_s": [round(x, 2) for x in canary_times],
        "train_one_client_s": round(t_train, 2),
        "full_eval_s": round(t_eval, 2),
        "canary_check_s": round(t_canary, 2),
        "four_checks_s": round(4 * t_canary, 2),
        "deployment_two_checks_s": round(2 * t_canary, 2),
        "round_20client_share_pct": {
            f"{n}_evals": round(100 * (4 * t_canary) / (20 * t_train + n * t_eval + 4 * t_canary), 1)
            for n in (3, 4)
        },
    }
    text = json.dumps(result, ensure_ascii=False, indent=2)
    print(text)
    with open(cli.output, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(f"written to {cli.output}")


if __name__ == "__main__":
    main()
