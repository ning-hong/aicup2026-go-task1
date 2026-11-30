"""步驟 4：手工特徵。把一盤棋（從某位玩家的視角）變成一袋「單字」。

每個特徵家族產生一種單字，之後各家族分開算 TF-IDF（或次數），再依權重合併：

  op   開局落點＋手數：o3_72 = 自己的第 3 手下在點位 72（pd）
  ou   開局落點（不帶手數）：自己前 40 手各下在哪
  bg   開局連續兩手：b72_300 = 自己某手下 72、下一手下 300
  rs   應對距離：自己這手相對對手上一手的位移 (dx, dy)，超過 4 路記為 far；
       分開局/中盤/後盤三段。量的是「習慣貼著應」還是「常脫先」
  ln   線位：自己落子離最近邊線第幾線（1–6+），分三段。量的是偏低（實地）或偏高（外勢）
  sf   和自己上一手的距離：習慣連續在同一區下，還是東下一手西下一手
  len  整盤長度區間（每 20 手一格）：喜歡下完或早早認輸

sym=True 時先把整盤棋轉到統一方向（8 種旋轉／翻轉中，讓前幾手點位最小的那一種），
用來測試「習慣下哪個角」到底是棋風線索還是雜訊。
"""
from sgf_utils import SYM_TABLE, SIZE

FAMILIES = ["op", "ou", "bg", "rs", "ln", "sf", "len", "tg"]


def canonical(moves):
    best = min(range(8), key=lambda k: [SYM_TABLE[k][m] for m in moves[:6]])
    t = SYM_TABLE[best]
    return [t[m] for m in moves]


def phase(j):
    return 0 if j < 25 else (1 if j < 75 else 2)


def game_tokens(moves, color="B", sym=False, k_op=20, k_ou=40, k_bg=20, rs_clip=4, rs_abs=False, k_tg=20):
    """moves: 整盤棋的點位列表（黑先交替）；color: 這位玩家執的顏色。
    回傳 {family: [token, ...]}"""
    moves = [int(m) for m in moves]
    if sym:
        moves = canonical(moves)
    par = 0 if color == "B" else 1
    own = [i for i in range(par, len(moves), 2)]
    toks = {f: [] for f in FAMILIES}
    prev_own = None
    for j, i in enumerate(own):
        p = moves[i]
        y, x = divmod(p, SIZE)
        if j < k_op:
            toks["op"].append(f"o{j}_{p}")
        if j < k_ou:
            toks["ou"].append(f"u{p}")
        if j + 1 < len(own) and j < k_bg:
            toks["bg"].append(f"b{p}_{moves[own[j+1]]}")
        if j + 2 < len(own) and j < k_tg:                                       
            toks["tg"].append(f"t{p}_{moves[own[j+1]]}_{moves[own[j+2]]}")      
        ph = phase(j)
        
        if i >= 1:
            oy, ox = divmod(moves[i - 1], SIZE)
            dx, dy = x - ox, y - oy
            if max(abs(dx), abs(dy)) > rs_clip:
                toks["rs"].append(f"r{ph}_far")
            else:
                if rs_abs:
                    dx, dy = sorted((abs(dx), abs(dy)))
                toks["rs"].append(f"r{ph}_{dx}_{dy}")
        line = min(x, y, SIZE - 1 - x, SIZE - 1 - y) + 1
        toks["ln"].append(f"l{ph}_{min(line, 6)}")
        if prev_own is not None:
            py, px = divmod(prev_own, SIZE)
            d = max(abs(x - px), abs(y - py))
            toks["sf"].append(f"s{ph}_{min(d, 8)}")
        prev_own = p
    toks["len"].append(f"len{len(moves)//20}")
    return toks
