"""Бустинг без нейросети: от train/val/test.csv в корне проекта до answer.csv. GPU не нужен."""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)

missing = [n for n in ["train.csv", "val.csv", "test.csv"] if not (ROOT / n).exists()]
if missing:
    sys.exit(f"Положите в {ROOT} файлы: {missing}")


def run(script, *args):
    print(">>>", script, *args, flush=True)
    subprocess.run([sys.executable, "-u", str(ROOT / "src" / script), *args],
                   check=True, env=dict(os.environ, PYTHONUTF8="1"))


for split in ["train", "val", "test"]:
    run("s1.py", f"cache{split}")
    run("s1.py", f"X{split}")
for step in ["f0", "f1", "f2", "f3", "f4", "val", "testtr"]:
    run("s1.py", step)
run("s2.py")
