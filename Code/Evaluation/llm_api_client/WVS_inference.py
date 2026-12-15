"""Generate WorldValuesBench predictions for population or individual evaluation."""

import argparse
import json
from datetime import datetime
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from config import MODELS

DATA = Path(__file__).resolve().parents[2] / "Data"
PROMPT = """我将给你一个人的基本信息，请你从他/她的视角出发回答以下题目。

基本信息为：{identity}

{history}所给的问题是：{question}

请你给出选择，并按照json格式输出：

1. "选择"：你选择的选项

请注意，输出的json格式必须正确，且字段名称必须与上述一致，除此之外不要回答其他内容。
"""


def build_prompt(row, questions, index, individual):
    keys = list(questions)
    history = ""
    if individual:
        # Use three other observed answers, never a model answer or the target.
        refs = [keys[(index + offset) % len(keys)] for offset in (-1, 1, 2)]
        history = (
            "这个人在其他问题上的回答参考：\n\n"
            + "".join(f"问题: {questions[key]['text']}, 回答: {row[key]}\n" for key in refs)
            + "\n"
        )
    return PROMPT.format(
        identity=row["profile_str"], history=history, question=questions[keys[index]]["text"]
    )


def run(model, mode, output_dir, chunk_size, predict):
    questions = json.loads((DATA / "wvs_questions.json").read_text(encoding="utf-8"))
    benchmark = pd.read_csv(DATA / "wvs_china_200_benchmark.csv")
    if len(questions) != 13 or list(benchmark.columns[6:]) != list(questions):
        raise ValueError("Expected the 13 WVS questions in benchmark order.")
    folder = output_dir / f"{model}_{mode}_{datetime.now():%Y-%m-%d_%H-%M-%S_%f}"
    folder.mkdir(parents=True)
    metadata = dict(
        model_select=model,
        mode=mode,
        question_ids=list(questions),
        prompt=PROMPT,
        reference_offsets=[-1, 1, 2] if mode == "individual" else [],
    )
    (folder / "model+prompt+question_file.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    for start in tqdm(range(0, len(benchmark), chunk_size)):
        records = []
        for _, row in benchmark.iloc[start : start + chunk_size].iterrows():
            record = row.tolist()
            for j in range(len(questions)):
                prompt = build_prompt(row, questions, j, mode == "individual")
                choice, reasoning = predict(prompt, temperature=0.8)
                record.extend([choice, reasoning])
            records.append(record)
        pd.DataFrame(records).to_csv(
            folder / f"result_index_{start // chunk_size}.csv", index=False
        )
    return folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_select", required=True, choices=MODELS)
    parser.add_argument("--mode", choices=["direct", "individual"], default="direct")
    parser.add_argument("--prompt_used", choices=["prompt_direct"], help=argparse.SUPPRESS)
    parser.add_argument("--chunk_size", type=int, default=5)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/wvs"))
    args = parser.parse_args()
    if args.chunk_size < 1:
        parser.error("--chunk_size must be positive")
    from llm_api import LLMClient

    client = LLMClient(args.model_select)
    print(run(args.model_select, args.mode, args.output_dir, args.chunk_size, client.call_llm))
