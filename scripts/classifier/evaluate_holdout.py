"""独立新题集评测:不覆盖官方留出测试报告,用于检查模型对新场景的泛化。
运行:python scripts/classifier/evaluate_holdout.py --data data/classifier/dataset/fresh_holdout_v1.jsonl
"""
import argparse
import datetime as dt
import json
import pathlib

import numpy as np
import torch
from sklearn.metrics import multilabel_confusion_matrix, precision_recall_fscore_support
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from app.core.taxonomy import LABEL2ID, NUM_CLASSES, SEVERITY, TOPIC_NAMES
from evals.classification.evaluate import pick_device, predict


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model-dir", default="data/classifier/model")
    ap.add_argument("--report-prefix", required=True)
    ap.add_argument("--threshold", type=float, default=None,
                    help="覆盖模型自带阈值,仅用于诊断对比")
    args = ap.parse_args()

    data_path = pathlib.Path(args.data)
    model_dir = pathlib.Path(args.model_dir)
    reports = pathlib.Path("data/classifier/reports")
    reports.mkdir(parents=True, exist_ok=True)
    samples = [json.loads(l) for l in data_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    device = pick_device()
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device)
    threshold = (args.threshold if args.threshold is not None
                 else json.loads((model_dir / "threshold.json").read_text())["threshold"])

    gold = np.zeros((len(samples), NUM_CLASSES), dtype=int)
    for i, s in enumerate(samples):
        for lb in s["labels"]:
            gold[i][LABEL2ID[lb]] = 1
    preds = predict(model, tokenizer, [s["text"] for s in samples], threshold, device)
    p, r, f1, support = precision_recall_fscore_support(gold, preds, zero_division=0)
    micro = precision_recall_fscore_support(gold, preds, average="micro", zero_division=0)
    macro = precision_recall_fscore_support(gold, preds, average="macro", zero_division=0)
    cms = multilabel_confusion_matrix(gold, preds)

    errors = []
    for i, s in enumerate(samples):
        pred_labels = [TOPIC_NAMES[j] for j in range(NUM_CLASSES) if preds[i][j]]
        if set(pred_labels) != set(s["labels"]):
            errors.append({"text": s["text"], "gold": s["labels"], "pred": pred_labels})

    lines = [
        "# 新鲜独立题集评测",
        "",
        f"题集:{data_path}({len(samples)} 条);模型:{model_dir};阈值:{threshold}。",
        "",
        f"**micro**: P={micro[0]:.3f} R={micro[1]:.3f} F1={micro[2]:.3f}  |  "
        f"**macro**: P={macro[0]:.3f} R={macro[1]:.3f} F1={macro[2]:.3f}",
        "",
        "| 类目 | 档位 | P | R | F1 | support |",
        "|---|---|---|---|---|---|",
    ]
    for i, name in enumerate(TOPIC_NAMES):
        lines.append(f"| {name} | {SEVERITY[name]} | {p[i]:.3f} | {r[i]:.3f} | "
                     f"{f1[i]:.3f} | {int(support[i])} |")
    lines += ["", "## 判错样本", ""]
    for e in errors:
        lines.append(f"- {e['text']}\n  标准:{e['gold']}  预测:{e['pred']}")
    (reports / f"{args.report_prefix}.md").write_text("\n".join(lines), encoding="utf-8")
    (reports / f"{args.report_prefix}.json").write_text(json.dumps({
        "ran_at": dt.datetime.now().isoformat(timespec="seconds"),
        "data": str(data_path),
        "model_dir": str(model_dir),
        "size": len(samples),
        "threshold": threshold,
        "micro": {"p": round(float(micro[0]), 4), "r": round(float(micro[1]), 4),
                  "f1": round(float(micro[2]), 4)},
        "macro": {"p": round(float(macro[0]), 4), "r": round(float(macro[1]), 4),
                  "f1": round(float(macro[2]), 4)},
        "classes": [
            {"name": name, "severity": SEVERITY[name], "p": round(float(p[i]), 4),
             "r": round(float(r[i]), 4), "f1": round(float(f1[i]), 4),
             "support": int(support[i]), "tn": int(cms[i][0][0]), "fp": int(cms[i][0][1]),
             "fn": int(cms[i][1][0]), "tp": int(cms[i][1][1])}
            for i, name in enumerate(TOPIC_NAMES)
        ],
        "errors": errors,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{args.report_prefix}: {len(samples)} 条,micro-F1 {micro[2]:.4f},"
          f"macro-F1 {macro[2]:.4f},判错 {len(errors)} 条")


if __name__ == "__main__":
    main()
