from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def run_script(script: str, args: list[str]) -> None:
    command = [sys.executable, str(ROOT / "src" / script), *args]
    print("Running:", " ".join(command))
    subprocess.run(command, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Point d'entree principal du projet Deep Learning.")
    parser.add_argument("--skip-cnn", action="store_true", help="Evite le telechargement CIFAR-10.")
    parser.add_argument("--quick", action="store_true", help="Execution courte adaptee au CPU.")
    args = parser.parse_args()

    if args.quick:
        run_script("mlp_tabular.py", ["--epochs", "3"])
        if not args.skip_cnn:
            run_script("cnn_images.py", ["--epochs", "1", "--train-limit", "1000", "--test-limit", "300"])
        run_script("rnn_seq2seq.py", ["--epochs-lm", "3", "--epochs-seq2seq", "10"])
    else:
        run_script("mlp_tabular.py", [])
        if not args.skip_cnn:
            run_script("cnn_images.py", [])
        run_script("rnn_seq2seq.py", [])


if __name__ == "__main__":
    main()
