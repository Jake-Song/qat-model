"""Freeze a small, reproducible development set from Hugging Face rows responses."""
import json
from pathlib import Path
import sys


def rows(path, offset, length):
    data = json.loads(path.read_text())["rows"]
    if [r["row_idx"] for r in data] != list(range(offset, offset + length)):
        raise ValueError(f"Unexpected row indices in {path}")
    return [r["row"] for r in data]


def choice(task, item_id, question, options, answer):
    choices = "\n".join(f"{chr(65+i)}. {v}" for i, v in enumerate(options))
    instruction = ("정답의 알파벳 한 글자만 출력하세요." if task == "KMMLU"
                   else "Reply with only the letter of the correct answer.")
    prompt = (f"<|im_start|>user\n{question}\n{choices}\n{instruction}<|im_end|>\n"
              "<|im_start|>assistant\n<think>\n\n</think>\n\n")
    if not 0 <= ord(answer) - 65 < len(options):
        raise ValueError(item_id)
    return dict(task=task, id=f"{task}-{item_id}", prompt=prompt,
                mode="choice", answer=answer, max_tokens=8)


def prepare(root):
    texts = []
    for offset in range(0, 800, 100):
        path = root / (f"w{offset}.json" if offset else "Salesforce%2Fwikitext.json")
        texts.extend(row["text"] for row in rows(path, offset, 100))
    (root / "dev.txt").write_text("\n".join(texts))
    items = []
    for row in rows(root / "TIGER-Lab%2FMMLU-Pro.json", 0, 70):
        items.append(choice("MMLU-Pro", row["question_id"], row["question"],
                            row["options"], row["answer"]))
    for path in sorted((root / "km").glob("*.json")):
        for i, row in enumerate(rows(path, 0, 5)):
            items.append(choice("KMMLU", f"{path.stem}-{i}", row["question"],
                                [row[k] for k in "ABCD"], chr(64 + int(row["answer"]))))
    if len(set(item["id"] for item in items)) != len(items) or len(items) != 295:
        raise ValueError("Incomplete or duplicated dev set")
    (root / "dev.jsonl").write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in items))


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
