"""第 1 關：盤面重建 —— 照圍棋規則把一盤棋從頭重下一遍（含提子）。

為什麼需要：棋譜只記「每手下在哪」，CNN 需要看「每一手當下的局面」。
盤面上的子會被提掉，所以不能只是把下過的子全擺上去，必須照規則重下。

座標：點位 pt = y * 19 + x（0–360），和 sgf_utils.py 相同；PASS = 361。
顏色：EMPTY = 0、BLACK = 1、WHITE = 2。第 0、2、4… 手是黑，第 1、3、5… 手是白。

不處理的規則（因為棋譜都是真人下過的合法棋，照著擺、照著提即可）：
  - 打劫、禁著點的合法性檢查
注意：讓 2 子以上（HD >= 2）的棋，預擺的子不在棋譜裡，重建出來的盤面會少子，
      呼叫端（dataset.py）會先把這些棋排除。

主要函式：
  replay(moves, snapshot_at)  重下整盤棋，回傳指定手數「下之前」的盤面快照
  to_ascii(board)             把盤面印成文字棋盤，方便人工檢查
"""
import numpy as np

SIZE = 19
NPTS = SIZE * SIZE      # 361
PASS = 361
EMPTY, BLACK, WHITE = 0, 1, 2


def _build_neighbors():
    """預先算好每個點的上下左右鄰居（棋盤邊上的點鄰居比較少）。"""
    nb = []
    for p in range(NPTS):
        y, x = divmod(p, SIZE)
        lst = []
        if y > 0:
            lst.append(p - SIZE)
        if y < SIZE - 1:
            lst.append(p + SIZE)
        if x > 0:
            lst.append(p - 1)
        if x < SIZE - 1:
            lst.append(p + 1)
        nb.append(tuple(lst))
    return tuple(nb)


NEIGHBORS = _build_neighbors()


class IllegalMoveError(Exception):
    """棋譜要求下在已經有子的點：代表盤面重建出錯，或棋譜本身有問題。"""


def _dead_group(board, start):
    """從 start 出發做 flood fill（DFS），找出同色的整塊棋。

    只要碰到任何一個空點（= 這塊棋還有氣），就立刻回傳 None（不用提）。
    走完整塊都沒有氣，回傳這塊棋所有子的位置（要被提掉）。
    """
    color = board[start]
    stack = [start]
    seen = {start}
    while stack:
        p = stack.pop()
        for q in NEIGHBORS[p]:
            c = board[q]
            if c == EMPTY:
                return None                 # 找到一口氣，這塊棋活著
            if c == color and q not in seen:
                seen.add(q)
                stack.append(q)
    return seen                             # 一口氣都沒有：整塊被提


def play(board, p, color):
    """在 board（長度 361 的 bytearray）的 p 點下一手 color，並處理提子。

    回傳這手提掉的子數。會直接修改 board。
    """
    if board[p] != EMPTY:
        raise IllegalMoveError(f"點位 {p} 已經有子")
    board[p] = color
    opp = WHITE if color == BLACK else BLACK
    captured = 0
    # 1. 先檢查四周的「對手」棋塊：沒氣的整塊提掉
    for q in NEIGHBORS[p]:
        if board[q] == opp:
            dead = _dead_group(board, q)
            if dead:
                for s in dead:
                    board[s] = EMPTY
                captured += len(dead)
    # 2. 如果沒有提到對手、自己這塊卻沒氣（自殺），也把自己這塊拿掉。
    #    正常棋譜不會出現，這裡只是讓程式在怪資料上也不會壞掉。
    if captured == 0:
        dead = _dead_group(board, p)
        if dead:
            for s in dead:
                board[s] = EMPTY
    return captured


def replay(moves, snapshot_at=()):
    """照順序重下整盤棋。

    moves:       整數點位的序列，黑先、黑白交替（第 k 手是黑 ⇔ k 是偶數）
    snapshot_at: 想要盤面的手數（0 起算）。回傳的是「第 k 手下之前」的盤面，
                 也就是下第 k 手的人當時看到的局面。
    回傳: {k: 長度 361 的 np.int8 陣列（0 空、1 黑、2 白）}

    只會重下到最後一個需要的手數為止，不會白算後面的棋。
    """
    want = sorted(set(int(k) for k in snapshot_at))
    out = {}
    board = bytearray(NPTS)
    if not want:
        last = len(moves) - 1
    else:
        last = want[-1]
    wi = 0
    for k in range(last + 1):
        if wi < len(want) and want[wi] == k:
            out[k] = np.frombuffer(bytes(board), dtype=np.int8).copy()
            wi += 1
        p = int(moves[k])
        if p == PASS:
            continue
        play(board, p, BLACK if k % 2 == 0 else WHITE)
    return out


def replay_pairs(moves, snapshot_at=()):
    """和 replay 一樣重下整盤棋，但每個指定手數回傳「下之前」和「下之後」兩張盤面。

    回傳: {k: (before, after)}，兩個都是長度 361 的 np.int8 陣列。
    after 是第 k 手下完、提完子之後的盤面；這手是 PASS 的話 after 和 before 一樣。
    用途：比較前後兩張盤面，就知道這手提了哪些子、讓誰變成被打吃（第 2 版特徵）。
    """
    want = set(int(k) for k in snapshot_at)
    out = {}
    board = bytearray(NPTS)
    last = max(want) if want else len(moves) - 1
    for k in range(last + 1):
        p = int(moves[k])
        if k in want:
            before = np.frombuffer(bytes(board), dtype=np.int8).copy()
        if p != PASS:
            play(board, p, BLACK if k % 2 == 0 else WHITE)
        if k in want:
            out[k] = (before, np.frombuffer(bytes(board), dtype=np.int8).copy())
    return out


_STRUCT = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]])      # 上下左右相連才算同一塊


def liberties(board):
    """算出盤面上每一顆子「所屬的那塊棋」還有幾口氣。

    board: 長度 361 的 np.int8 陣列（0 空、1 黑、2 白）
    回傳: (libs, labels)
      libs   長度 361 的 int 陣列，有子的點 = 那塊棋的氣數，空點 = 0
      labels {顏色: 長度 361 的陣列}，同一塊棋的子有同一個編號（1 起算），其他點是 0

    做法：先用 scipy 把相連的同色子分成一塊一塊（labels），
    再把「每顆子 × 上下左右的空點」配對，同一塊棋去掉重複的空點後，剩下幾個就是幾口氣。
    （兩塊棋共用的空點，各算各的；同一塊棋的好幾顆子貼著同一個空點，只算一次。）
    """
    from scipy.ndimage import label
    b = np.asarray(board).reshape(SIZE, SIZE)
    empty = b == EMPTY
    libs = np.zeros((SIZE, SIZE), dtype=np.int32)
    labels = {}
    for color in (BLACK, WHITE):
        lab, n = label(b == color, structure=_STRUCT)
        labels[color] = lab.reshape(-1)
        if n == 0:
            continue
        ys, xs = np.nonzero(lab)
        g = lab[ys, xs]
        keys = []
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ny, nx = ys + dy, xs + dx
            ok = (ny >= 0) & (ny < SIZE) & (nx >= 0) & (nx < SIZE)
            ok[ok] = empty[ny[ok], nx[ok]]
            keys.append(g[ok].astype(np.int64) * NPTS + ny[ok] * SIZE + nx[ok])
        uniq = np.unique(np.concatenate(keys))
        count = np.bincount(uniq // NPTS, minlength=n + 1)
        libs[ys, xs] = count[g]
    return libs.reshape(-1), labels


def liberties_slow(board):
    """liberties 的「慢但一看就懂」版本：每塊棋用 flood fill 走一遍、數旁邊的空點。只給測試比對用。"""
    board = np.asarray(board)
    libs = np.zeros(NPTS, dtype=np.int32)
    seen = set()
    for p in range(NPTS):
        if board[p] == EMPTY or p in seen:
            continue
        color, group, stack, empties = board[p], {p}, [p], set()
        while stack:
            s = stack.pop()
            for q in NEIGHBORS[s]:
                if board[q] == EMPTY:
                    empties.add(q)
                elif board[q] == color and q not in group:
                    group.add(q)
                    stack.append(q)
        for s in group:
            libs[s] = len(empties)
        seen |= group
    return libs


def final_board(moves):
    """整盤下完之後的盤面（測試用）。"""
    board = bytearray(NPTS)
    for k, p in enumerate(moves):
        p = int(p)
        if p != PASS:
            play(board, p, BLACK if k % 2 == 0 else WHITE)
    return np.frombuffer(bytes(board), dtype=np.int8).copy()


def to_ascii(board, mark=None):
    """把盤面印成文字棋盤：● 黑、○ 白、· 空；mark 指定的點標成 ★（例如這手下在哪）。"""
    sym = {EMPTY: "·", BLACK: "●", WHITE: "○"}
    letters = "abcdefghijklmnopqrs"
    lines = ["   " + " ".join(letters)]
    for y in range(SIZE):
        row = []
        for x in range(SIZE):
            p = y * SIZE + x
            row.append("★" if p == mark else sym[int(board[p])])
        lines.append(f"{letters[y]}  " + " ".join(row))
    return "\n".join(lines)
