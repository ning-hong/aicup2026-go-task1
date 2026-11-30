"""把手工特徵變成「題目 × 候選人」的相似度矩陣。

做法：每個特徵家族各自算一個 400×400 的分數矩陣，最後用權重加總。
這樣調權重不用重算特徵，幾秒就能試上百種組合。

兩種比對方法：
  centroid  TF-IDF：每盤棋一個向量（罕見單字權重高），候選人的 100 盤取平均，
            題目的 5–20 盤取平均，算 cosine 相似度。
  nb        單純貝氏（Naive Bayes）：統計每位候選人用每個單字的機率，
            算「這位候選人下出題目這些棋」的對數機率，越高越像。
            作者辨識（猜文章是誰寫的）的經典方法。
"""
import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.preprocessing import normalize
from features import game_tokens, FAMILIES


def tokenize_all(games, **kw):
    """games: [(moves, color)] -> {family: [[tokens], ...]}"""
    out = {f: [] for f in FAMILIES}
    for mv, col in games:
        t = game_tokens(mv, col, **kw)
        for f in FAMILIES:
            out[f].append(t[f])
    return out


def _group_mean(mat, groups, n_groups):
    """把同一組（同一候選人或同一題）的列取平均。"""
    g = sp.csr_matrix((np.ones(len(groups)), (groups, np.arange(len(groups)))),
                      shape=(n_groups, len(groups)))
    sizes = np.asarray(g.sum(axis=1)).ravel()
    return sp.diags(1 / sizes) @ g @ mat, g


def family_scores(gal_tok, gal_grp, n_cand, q_tok, q_grp, n_q, method="centroid", alpha=0.1):
    """回傳 {family: n_q × n_cand 分數矩陣}"""
    res = {}
    for f in FAMILIES:
        cv = CountVectorizer(analyzer=lambda x: x)
        Gc = cv.fit_transform(gal_tok[f]).astype(np.float64)
        Qc = cv.transform(q_tok[f]).astype(np.float64)
        if method == "centroid":
            tf = TfidfTransformer(sublinear_tf=True).fit(Gc)
            G = normalize(tf.transform(Gc))
            Q = normalize(tf.transform(Qc))
            Gm, _ = _group_mean(G, gal_grp, n_cand)
            Qm, _ = _group_mean(Q, q_grp, n_q)
            res[f] = (normalize(Qm) @ normalize(Gm).T).toarray()
        elif method == "nb":
            _, gG = _group_mean(Gc, gal_grp, n_cand)
            cnt = (gG @ Gc).toarray() + alpha                  # 候選人 × 單字 次數
            logp = np.log(cnt / cnt.sum(axis=1, keepdims=True))
            _, gQ = _group_mean(Qc, q_grp, n_q)
            qcnt = gQ @ Qc                                     # 題目 × 單字 次數
            ll = np.asarray((qcnt @ logp.T))
            ntok = np.asarray(qcnt.sum(axis=1)).ravel()
            res[f] = ll / np.maximum(ntok, 1)[:, None]         # 平均每個單字的對數機率
        else:
            raise ValueError(method)
    return res


def combine(scores, weights):
    tot = None
    for f, w in weights.items():
        if w == 0:
            continue
        s = scores[f]
        if s.std() > 0:  # 各家族先標準化，權重才可比
            s = (s - s.mean(axis=1, keepdims=True)) / (s.std(axis=1, keepdims=True) + 1e-9)
        tot = w * s if tot is None else tot + w * s
    return tot


def top5(score_mat, cand_ids, q_ids):
    order = np.argsort(-score_mat, axis=1)[:, :5]
    return {q: [cand_ids[j] for j in order[i]] for i, q in enumerate(q_ids)}
