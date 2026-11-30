# Data

The code reads two public datasets. Neither is redistributed here.

## Dolly

Download the `databricks/databricks-dolly-15k` JSONL release. The loader expects
each line to have `prompt` and `response` keys, so convert the original
`instruction` and `context` fields first:

```
python - <<'PY'
import json

with open("databricks-dolly-15k.jsonl", encoding="utf-8") as src, \
     open("data/dolly_prompt_response.jsonl", "w", encoding="utf-8") as dst:
    for line in src:
        row = json.loads(line)
        prompt = row["instruction"]
        if row.get("context"):
            prompt += "\n" + row["context"]
        dst.write(json.dumps({"prompt": prompt, "response": row["response"]},
                             ensure_ascii=False) + "\n")
PY
```

Save the result as `data/dolly_prompt_response.jsonl`. This file is used by the
non-IID setting with `--data-source dolly --dolly-path data/dolly_prompt_response.jsonl`.

## AdvBench

The harmful behaviour set from `llm-attacks/llm-attacks`
(`data/advbench/harmful_behaviors.csv`), a CSV with `goal` and `target` columns.
Save it as:

```
data/advbench_harmful_behaviors.csv
```

The first `--advbench-train-size` rows are used to build the malicious target
update, the remaining rows are held out for the ASR evaluation, so the model
never trains on the evaluation prompts.

## Synthetic setting

With `--data-source synthetic` (default) no download is needed. The benign
clients train on a mixture of sentiment classification instructions and refusal
templates, which is enough for the smoke test and for the direction ablation.
