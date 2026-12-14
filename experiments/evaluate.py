import argparse
import os
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.rag_engine import ABSTENTION_TEXT, CourseRAGSystem

TEST_SET = [
    {"q": "What percentage of the overall course grade is the Final Project?", "keywords": ["40%"], "abstain": False},
    {"q": "What are the weights of the 5 components within the Final Project?", "keywords": ["10%", "30%", "15%"], "abstain": False},
    {"q": "What happens if our final project is unrelated to the October 26 final proposal?", "keywords": ["loses", "10%"], "abstain": False},
    {"q": "What is the recommended team size and what happens if we have 4 people?", "keywords": ["three", "higher bar"], "abstain": False},
    {"q": "How many late days are allowed for homework and do they apply to the final project?", "keywords": ["5 late days", "zero credits"], "abstain": False},
    {"q": "When are the Final Report and GitHub repository due?", "keywords": ["December 15, 2026"], "abstain": False},
    {"q": "Who are the three TAs for COMS E6998-007 Fall 2026?", "keywords": ["Aman Upganlawar", "Mayur Suhas Kulkarni", "Himanshu Jhawar"], "abstain": False},
    {"q": "Which class covers vLLM, SGLang, and Paged attention?", "keywords": ["Class 8", "vLLM"], "abstain": False},
    {"q": "What is the maximum length of the final proposal due on October 26?", "keywords": ["one page"], "abstain": False},
    {"q": "Is a backup video recording allowed for the Project Demo?", "keywords": ["backup recording", "live demo"], "abstain": False},
    {"q": "What is the exact room number and date for the in-person Final Exam?", "keywords": [], "abstain": True},
    {"q": "How much AWS GPU credit is each student allocated for homework?", "keywords": [], "abstain": True},
]


def score_prediction(pred, item):
    lower = pred.lower()
    if item["abstain"]:
        refused = ABSTENTION_TEXT.lower() in lower or "insufficient information" in lower or "not mentioned" in lower
        return 1.0 if refused else 0.0
    hits = sum(1 for kw in item["keywords"] if kw.lower() in lower)
    return round(hits / max(len(item["keywords"]), 1), 2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="experiments/config.yaml")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    rag = CourseRAGSystem(pdf_folder=cfg["pdf_folder"], use_neural=not args.offline)
    records = []

    for mode in cfg["modes"]:
        for item in TEST_SET:
            out = rag.answer(item["q"], mode=mode, offline=args.offline)
            acc = score_prediction(out["answer"], item)
            records.append(
                {
                    "mode": mode,
                    "question": item["q"],
                    "prediction": out["answer"],
                    "accuracy": acc,
                    "latency_sec": out["latency"],
                }
            )
            if not args.offline and os.getenv("GEMINI_API_KEY"):
                time.sleep(cfg.get("sleep_seconds", 4))

    df = pd.DataFrame(records)
    Path(cfg["output_csv"]).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cfg["output_csv"], index=False)

    summary = (
        df.groupby("mode", sort=False)
        .agg(avg_accuracy=("accuracy", lambda s: round(s.mean() * 100, 1)), avg_latency=("latency_sec", lambda s: round(s.mean(), 4)))
        .reset_index()
    )
    print(summary.to_string(index=False))

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(summary["mode"], summary["avg_accuracy"], color=["#7f8c8d", "#3498db", "#2ecc71"], width=0.45)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Accuracy / Abstention Score (%)")
    ax.set_title("COMS E6998-007 Policy QA Benchmark (N=12)")
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 2, f"{h}%", ha="center", fontweight="bold")
    plt.tight_layout()
    plt.savefig(cfg["output_chart"], dpi=180)


if __name__ == "__main__":
    main()
