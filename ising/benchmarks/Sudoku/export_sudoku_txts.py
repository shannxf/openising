# usage:
#   python export_sudoku_txts.py --out out_dir  --subset nikoli_100
#   # subset options: nikoli_100 | challenge_100 | ctc

import os
import re
import argparse
from datasets import load_dataset

def split_81(s):
    return [s[i:i+9] for i in range(0, 81, 9)]

def get_difficulty_from_id(pid: str):
    pid = pid.lower().strip()
    if pid.endswith("sd"):
        return "super_difficult"
    # easy / medium
    if pid.endswith("e"):
        return "easy"
    if pid.endswith("m"):
        return "medium"
    if re.search(r'h\d*$', pid): # hard variants: h, h1, h2, h3...
        return "hard"
    return "unknown"

def to_txt(initial_board):
    grid = initial_board.replace('.', '0')
    lines = split_81(grid)
    header = "# 0 denotes empty cell; digits 1..9 denote given clues"
    return header + "\n" + "\n".join(lines)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", default="nikoli_100",
                    help="nikoli_100 | challenge_100 | ctc")
    ap.add_argument("--out", default="sudoku_txts",
                    help="output directory")
    args = ap.parse_args()

    ds = load_dataset("SakanaAI/Sudoku-Bench", args.subset, split="test")
    os.makedirs(args.out, exist_ok=True)
    subset_dir = os.path.join(args.out, args.subset)
    os.makedirs(subset_dir, exist_ok=True)

    saved = 0
    for row in ds:
        rows, cols = int(row["rows"]), int(row["cols"])
        # keep only classic 9x9 boards
        if rows != 9 or cols != 9:
            continue

        pid = row["puzzle_id"]
        diff = get_difficulty_from_id(pid)
        filename = f"{pid}_diff-{diff}.txt"

        path = os.path.join(subset_dir, filename)
        with open(path, "w", encoding="utf-8") as f:
            f.write(to_txt(row["initial_board"]))
        saved += 1

    print(f"Saved {saved} puzzles to: {subset_dir}")

if __name__ == "__main__":
    main()
