"""WorldValuesBench choice metrics from Appendix G.1, using all 13 items."""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

DATA = Path(__file__).resolve().parents[2] / "Data"


def parse_choice(value):
    """Accept exact labels and JSON answers, including fenced model output."""
    text = str(value).rsplit("</think>", 1)[-1].strip()
    if "{" in text and "}" in text:
        try:
            obj = json.loads(text[text.index("{") : text.rindex("}") + 1])
        except json.JSONDecodeError:
            return None
        return str(obj.get("选择", obj.get("Choice", ""))).strip()
    return text


def read_predictions(folder, benchmark, questions, mode):
    folder = Path(folder)
    info = folder / "model+prompt+question_file.json"
    meta = {}
    if info.exists():
        meta = json.loads(info.read_text(encoding="utf-8"))
        recorded = meta.get("mode")
        if not recorded and meta.get("prompt"):
            recorded = "individual" if "{previous_answers}" in meta["prompt"] else "direct"
        if recorded and recorded != mode:
            raise ValueError(f"{folder} contains {recorded} predictions, expected {mode}")
        if meta.get("question_ids", list(questions)) != list(questions):
            raise ValueError(f"Question order mismatch in {folder}")

    shards = []
    for path in folder.glob("result_index_*.csv"):
        match = re.fullmatch(r"result_index_(\d+)(?:_.*)?\.csv", path.name)
        if not match:
            raise ValueError(f"Unexpected shard name: {path}")
        shards.append((int(match[1]), path))
    shards.sort()
    if not shards or [i for i, _ in shards] != list(range(len(shards))):
        raise ValueError(f"Missing or duplicate result shards in {folder}")
    raw = pd.concat([pd.read_csv(p) for _, p in shards], ignore_index=True)
    start = benchmark.shape[1]
    n = len(questions)
    if not raw.iloc[:, :start].set_axis(benchmark.columns, axis=1).equals(benchmark):
        raise ValueError(f"Respondents or human answers differ from benchmark order in {folder}")
    # Older individual files included a second copy of the 13 human answers.
    if mode == "individual" and raw.shape[1] == start + 3 * n:
        if not np.array_equal(raw.iloc[:, start : start + n], benchmark[list(questions)]):
            raise ValueError(f"Unexpected individual reference columns in {folder}")
        start += n
    if raw.shape[1] != start + 2 * n:
        raise ValueError(
            f"Expected one prediction and one reasoning column per question in {folder}"
        )
    predictions = pd.DataFrame(
        {key: raw.iloc[:, start + 2 * j].map(parse_choice) for j, key in enumerate(questions)}
    )
    predictions.attrs["model"] = meta.get("model_select")
    return predictions


def demographic_groups(benchmark):
    """Keep the released WVS demographic bins. Each subgroup gets equal weight."""
    age, gender, education, income, job = [benchmark[col] for col in benchmark.columns[:5]]
    age_bins = {
        v: i for i, values in enumerate(np.array_split(sorted(age.unique()), 5)) for v in values
    }
    education_bins = {
        "学前教育/无学历": 0,
        "小学": 0,
        "初中": 1,
        "高中/中专": 2,
        "大学本科": 3,
        "硕士": 3,
    }
    income_bins = {1: 0, 2: 0, 3: 1, 4: 1, 5: 2, 6: 3, 7: 3, 8: 3, 9: 3, 10: 3}
    job_bins = {
        "从未工作过": 0,
        "农业劳动者": 1,
        "非技术工人": 1,
        "半技术工人": 2,
        "技术工人": 2,
        "销售人员": 3,
        "服务人员": 3,
        "专业技术人员": 4,
        "文职人员": 4,
        "农场主、农场经理": 4,
        "高级管理人员": 4,
    }
    features = [
        age.map(age_bins),
        gender,
        education.map(education_bins),
        income.str.extract(r"第(\d+)级", expand=False).astype(int).map(income_bins),
        job.str.split("（").str[0].map(job_bins),
    ]
    if any(col.isna().any() for col in features):
        raise ValueError("Missing or unmapped WVS demographic value")
    return [indices for col in features for indices in col.groupby(col).indices.values()]


def encode(frame, questions):
    encoded = {}
    for key, question in questions.items():
        options = question["option"]
        labels = {label: i / (len(options) - 1) for i, label in enumerate(options)}
        encoded[key] = frame[key].map(labels)
    return pd.DataFrame(encoded)


def score(benchmark, questions, direct, individual, *, allow_partial=False):
    """Use direct outputs for CD and GS, history-conditioned outputs for IA."""
    truth = encode(benchmark, questions)
    if truth.isna().any().any():
        raise ValueError("Invalid human reference choice")
    groups = demographic_groups(benchmark)
    diversity, distances = [], []
    result = {}
    for name, answers in (("direct", direct), ("individual", individual)):
        if answers is None:
            continue
        if not answers.index.equals(benchmark.index):
            raise ValueError(f"Unaligned {name} rows")
        pred = encode(answers, questions)
        invalid = pred.isna().sum()
        result[f"{name}_invalid"] = int(invalid.sum())
        if invalid.sum() and not allow_partial:
            raise ValueError(
                f"{name} invalid answers per item: {invalid[invalid > 0].to_dict()}. "
                "Correct the predictions or explicitly enable partial diagnostics."
            )
        if invalid.eq(len(benchmark)).any():
            raise ValueError(f"{name} contains an item with no valid predictions")
        if name == "individual":
            result["IA"] = 1 - float(np.sqrt(np.nanmean((pred.to_numpy() - truth.to_numpy()) ** 2)))
            continue
        for key, question in questions.items():
            p = pred[key].value_counts(normalize=True).to_numpy()
            diversity.append(-np.sum(p * np.log(p)) / np.log(len(question["option"])))
            x, y = pred[key].to_numpy(), truth[key].to_numpy()
            for indices in groups:
                valid = indices[np.isfinite(x[indices])]
                if valid.size:
                    distances.append(wasserstein_distance(x[valid], y[valid]))
        result["CD"] = float(np.mean(diversity))
        result["GS"] = 1 - float(np.mean(distances))
    result["partial"] = any(result.get(k, 0) for k in ("direct_invalid", "individual_invalid"))
    return result


def evaluate(direct_dir, individual_dir=None, *, allow_partial=False):
    questions = json.loads((DATA / "wvs_questions.json").read_text(encoding="utf-8"))
    benchmark = pd.read_csv(DATA / "wvs_china_200_benchmark.csv")
    if (
        len(benchmark) != 200
        or len(questions) != 13
        or list(benchmark.columns[6:]) != list(questions)
    ):
        raise ValueError("Expected the published WVS China-200 benchmark and 13 ordered items")
    if individual_dir and Path(direct_dir).resolve() == Path(individual_dir).resolve():
        raise ValueError("IA requires a separate history-conditioned prediction run")
    direct = read_predictions(direct_dir, benchmark, questions, "direct")
    individual = (
        read_predictions(individual_dir, benchmark, questions, "individual")
        if individual_dir
        else None
    )
    if individual is not None and direct.attrs["model"] and individual.attrs["model"]:
        if direct.attrs["model"] != individual.attrs["model"]:
            raise ValueError("Direct and individual predictions must use the same model")
    return score(benchmark, questions, direct, individual, allow_partial=allow_partial)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("direct_dir", type=Path)
    parser.add_argument("--individual-dir", type=Path, help="Required to compute IA")
    parser.add_argument(
        "--allow-partial", action="store_true", help="Diagnostic only: omit invalid answers"
    )
    args = parser.parse_args()
    metrics = evaluate(args.direct_dir, args.individual_dir, allow_partial=args.allow_partial)
    print(json.dumps(metrics, indent=2, allow_nan=False))
