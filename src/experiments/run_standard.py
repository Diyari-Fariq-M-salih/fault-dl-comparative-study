from __future__ import annotations

import argparse


def main():
    parser = argparse.ArgumentParser(description="Run standard classification experiment")
    parser.add_argument("--dataset", required=True, choices=["cwru", "paderborn"])
    parser.add_argument("--model", required=True, choices=["cnn1d", "gru", "cnn_gru", "ae_classifier"])
    args = parser.parse_args()
    print(f"[placeholder] standard experiment | dataset={args.dataset} | model={args.model}")


if __name__ == "__main__":
    main()
