"""把模型資料夾 classes.txt 裡的 OGS 帳號換成代號（11/24）。

為什麼：OGS 同意研究用途的條件是「尊重玩家」（見 OGS_外部資料說明.md 第 5.4 節）。
帳號在 OGS 上本來就公開，但整理成上萬人的清單放進 repo（之後可能公開或繳交）不符合這個精神。

怎麼換：ogs:<帳號> → ogs:anon_<HMAC-SHA256(密鑰, 帳號) 前 16 個十六進位>
  - 密鑰只存在本機 data/ogs/anon.key（.gitignore 排除）；沒有密鑰無法用 OGS 資料集反推帳號。
  - 同一個帳號在每個檔案的代號相同 → 跨模型比對（例如 ogs2 有幾個新人）仍然可以做。
  - 行數、順序不變 → 類別編號不變；非 OGS（幽玄）玩家原樣保留。沒有任何程式讀 classes.txt（只有 train_sid.py 寫）。
  - 已經是代號的行不會再換（可以重跑）。

用法（Task1_Project/ 底下）：
  python3 src/anon_ogs_classes.py results/cnn/sid_r20_ogs*/classes.txt
"""
import hashlib, hmac, os, secrets, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KEY = os.path.join(ROOT, "data", "ogs", "anon.key")
PREFIX = "ogs:"
ANON = "ogs:anon_"


def key():
    if not os.path.exists(KEY):
        with open(KEY, "w") as f:
            f.write(secrets.token_hex(32))
        print(f"新密鑰已建立：{KEY}（不要 commit、不要外流）")
    return bytes.fromhex(open(KEY).read().strip())


def anon(name, k):
    return ANON + hmac.new(k, name.encode("utf-8"), hashlib.sha256).hexdigest()[:16]


def main(paths):
    k = key()
    seen = {}
    for p in paths:
        lines = open(p, encoding="utf-8").read().split("\n")
        out, n = [], 0
        for ln in lines:
            if ln.startswith(PREFIX) and not ln.startswith(ANON):
                a = anon(ln[len(PREFIX):], k)
                assert seen.setdefault(a, ln) == ln, f"代號碰撞：{a}"
                out.append(a); n += 1
            else:
                out.append(ln)
        assert len(out) == len(lines)
        assert len(set(out)) == len(set(lines)), f"{p}：換完類別數變了"
        with open(p, "w", encoding="utf-8") as f:
            f.write("\n".join(out))
        print(f"{p}：{n} 個 OGS 帳號換成代號（共 {len(lines)} 行）")


if __name__ == "__main__":
    main(sys.argv[1:])
