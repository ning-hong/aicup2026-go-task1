"""SGF 與整數座標的互轉工具。

座標約定：
- SGF 的 `pd`：第一個字母是欄（x，左到右），第二個是列（y，上到下），a=0 … s=18。
- 整數點位 pt = y * 19 + x，範圍 0–360；PASS = 361。
"""
import re

SIZE = 19
PASS = 361
LETTERS = "abcdefghijklmnopqrs"
_L2I = {c: i for i, c in enumerate(LETTERS)}

# 抓出每一手：;B[pd] 或 ;W[] （虛手）
MOVE_RE = re.compile(r";([BW])\[([a-t]{0,2})\]")
# 偵測讓子預擺、讓子數、棋盤大小等「非一般」屬性
SETUP_RE = re.compile(r"\b(AB|AW|AE|HA)\[")
SIZE_RE = re.compile(r"SZ\[(\d+)\]")


def sgf_to_pt(s: str) -> int:
    """'pd' -> 72；'' 或 'tt' -> PASS。"""
    if s == "" or s == "tt":
        return PASS
    return _L2I[s[1]] * SIZE + _L2I[s[0]]


def pt_to_sgf(pt: int) -> str:
    if pt == PASS:
        return ""
    y, x = divmod(pt, SIZE)
    return LETTERS[x] + LETTERS[y]


def parse_sgf(sgf: str):
    """回傳 (points, colors, info)。

    points: 每手的點位整數列表
    colors: 每手的顏色字串 'B'/'W'
    info:   {'size', 'has_setup', 'alternating', 'first'}
    """
    pairs = MOVE_RE.findall(sgf)
    points = [sgf_to_pt(c) for _, c in pairs]
    colors = [col for col, _ in pairs]
    m = SIZE_RE.search(sgf)
    alternating = all(colors[i] != colors[i + 1] for i in range(len(colors) - 1))
    info = {
        "size": int(m.group(1)) if m else None,
        "has_setup": bool(SETUP_RE.search(sgf)),
        "alternating": alternating,
        "first": colors[0] if colors else None,
    }
    return points, colors, info


# ---- 棋盤的 8 種對稱（旋轉 / 翻轉）----
def _sym(x, y, k):
    n = SIZE - 1
    if k & 4:
        x, y = y, x
    if k & 1:
        x = n - x
    if k & 2:
        y = n - y
    return x, y


SYM_TABLE = []  # SYM_TABLE[k][pt] = 對稱 k 之後的點位
for _k in range(8):
    row = []
    for _pt in range(SIZE * SIZE):
        _y, _x = divmod(_pt, SIZE)
        _x2, _y2 = _sym(_x, _y, _k)
        row.append(_y2 * SIZE + _x2)
    row.append(PASS)
    SYM_TABLE.append(row)


if __name__ == "__main__":
    assert sgf_to_pt("pd") == 72 and pt_to_sgf(72) == "pd"
    assert sgf_to_pt("pq") == 319
    p, c, i = parse_sgf("(;SZ[19];B[pd];W[pq];B[];W[aa])")
    assert p == [72, 319, PASS, 0] and c == ["B", "W", "B", "W"] and i["alternating"]
    assert sorted(SYM_TABLE[5][:361]) == list(range(361))
    print("sgf_utils OK")
