"""共用：讀索引、讀棋步、把整數棋步還原成 SGF 字串、讀官方格式 CSV。"""
import os, sys, csv
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from sgf_utils import parse_sgf, pt_to_sgf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
RANKS = ["D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D"]
csv.field_size_limit(10**8)


def load_index():
    return pd.read_csv(os.path.join(DATA, "index.csv"))


def load_moves():
    return np.memmap(os.path.join(DATA, "moves.bin"), dtype=np.int16, mode="r")


def moves_to_sgf(pts):
    """[72, 319, ...] -> '(;SZ[19];B[pd];W[pq];...)'（黑先、黑白交替）"""
    parts = ["(;SZ[19]"]
    for i, p in enumerate(pts):
        parts.append(f";{'B' if i % 2 == 0 else 'W'}[{pt_to_sgf(int(p))}]")
    return "".join(parts) + ")"


def sgf_to_moves(sgf):
    return parse_sgf(sgf)[0]


def read_gallery(path):
    """候選庫 CSV（官方欄位：game_id, player_id, sgf_content, color）
    回傳 {player_id: [(moves, color), ...]}，保持出現順序。"""
    out = {}
    for r in csv.DictReader(open(path, newline="", encoding="utf-8")):
        out.setdefault(r["player_id"], []).append((sgf_to_moves(r["sgf_content"]), r["color"]))
    return out


def read_questions(path):
    """題目 CSV（官方欄位：question_id, num_games, sgf_1..sgf_20, color_1..color_20）
    回傳 [(question_id, [(moves, color), ...]), ...]"""
    out = []
    for r in csv.DictReader(open(path, newline="", encoding="utf-8")):
        n = int(r["num_games"])
        games = [(sgf_to_moves(r[f"sgf_{i}"]), r.get(f"color_{i}", "B") or "B")
                 for i in range(1, n + 1)]
        out.append((r["question_id"], games))
    return out
