"""C-check 50: robustness checks for the known-item evidence model (c49) and local test candidate CSVs (NOT submitted).
(1) time-signal faithfulness at 3v2: confident S1 known golds vs confident test group T (3 test vs 2 train reviews);
(2) top-1 change by confidence bin, DEV-S1 nested vs test; (3) fixed CSLS (10, 0.35, median) on top, DEV-only bank;
(4) refit on all DEV, optional Bayes prior adjustment of the 'known' offset for the test mix; (5) candidate CSVs + format validation.
Zero API, CPU only, aggregates only."""
import csv
import json
import sys
import os
from pathlib import Path

import numpy as np

ROOT = Path.cwd()
SP = Path(os.environ["KNOWN_REVIEW_RUN"]).resolve()
sys.path.insert(0, str(ROOT / "operations")); sys.path.insert(0, str(ROOT / "src"))
import c49_known_logit as M  # noqa: E402  (re-runs c49 setup; prints its own lines)
from hubness_rerank_probe import Bank  # noqa: E402
from reviewmatch.predictions import validate_prediction_file, write_predictions  # noqa: E402

out = M.out
rng = np.random.default_rng(2026)
nq = M.nq
item_ids = [it["item_id"] for it in M.dataset.catalog]
test_qids = [r["query_id"] for r in M.dataset.test]

# (1) time faithfulness at 3v2
tr_rows20 = list(M.training) + list(M.dev)
med2 = {}
for r in tr_rows20:
    med2[int(M.pos[r["item_id"]])] = M.summ([r["reviews"][i] for i in rng.permutation(5)[:2]])[0]
gTi = np.flatnonzero(M.gT)
rk = []
for q in gTi:
    qm = M.summ([M.dataset.test[q]["reviews"][i] for i in rng.permutation(5)[:3]])[0]
    ks = [int(it) for it in M.test_c[q] if M.tr20[int(it)]]
    d = np.abs(np.asarray([med2[k] for k in ks]) - qm)
    rk.append(1 + int((d < d[ks.index(int(M.t1[q]))]).sum()))
p = np.sort(M.dev_s, 1); dm = p[:, -1] - p[:, -2]
dev_bin = np.clip(np.searchsorted(M.edges, dm, side="right") - 1, 0, 9)
m = np.where(M.known, M.tg, -np.inf)
rk_s1 = 1 + (m > m[np.arange(nq), M.gj][:, None]).sum(1)
sel = M.K & M.inpool & (dev_bin >= 8)
out("TIME_FAITHFULNESS_3v2_rank1", {"test_T_conf": round(float((np.asarray(rk) == 1).mean()), 4), "n_test": len(rk),
                                    "S1_known_conf": round(float((rk_s1[sel] == 1).mean()), 4), "n_s1": int(sel.sum())})

# (2) top-1 change by bin
X = M.design(M.base, M.known, M.rr, M.tg, M.rg)
sc_dev, _ = M.nested(X)
t1_old = np.argmax(M.base, 1); t1_new = np.argmax(sc_dev, 1)
g = M.labels
rows = []
for b in range(10):
    mb = dev_bin == b
    rows.append({"bin": b, "dev_top1_changed": round(float((t1_old[mb] != t1_new[mb]).mean()), 3),
                 "dev_acc_old": round(float(g[np.flatnonzero(mb), t1_old[mb]].mean()), 3), "dev_acc_new": round(float(g[np.flatnonzero(mb), t1_new[mb]].mean()), 3)})
tb = M.tb
w_all = M.fit(X, np.ones(nq, bool))
Xt = M.Xt
st = Xt @ w_all
tt_old = np.argmax(M.tbase, 1); tt_new = np.argmax(st, 1)
for b in range(10):
    mb = tb == b
    rows[b]["test_top1_changed"] = round(float((tt_old[mb] != tt_new[mb]).mean()), 3)
out("TOP1_CHANGE_BY_BIN", rows)

# (3) CSLS on top (DEV-only bank, fixed config), and the archived base CSLS reference
def csls(scores, cands):
    s = scores / scores.std()
    return Bank(s, cands).csls(10, 0.35, "median")


h_base_csls = M.hits(csls(M.dev_s, M.dev_c)); h_new = M.hits(sc_dev); h_new_csls = M.hits(csls(sc_dev, M.dev_c))
out("CSLS_ON_TOP", {"base": int(M.h0.sum()), "base+csls": int(h_base_csls.sum()), "new_nested": int(h_new.sum()), "new_nested+csls": int(h_new_csls.sum()),
                    "new+csls_vs_base+csls": M.boot(h_new_csls)[0] - (int(h_base_csls.sum()) - int(M.h0.sum()))})
d = h_new_csls.astype(int) - h_base_csls.astype(int)
s = d[np.random.default_rng(42).integers(0, nq, (10000, nq))].sum(1)
out("GATE_new+csls_vs_base+csls", {"delta": int(d.sum()), "ci95": [float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))], "W": int((d > 0).sum()), "L": int((d < 0).sum())})

# (4) Bayes prior adjustment of the 'known' offset: per-candidate prior ratio known/unknown, S1 vs test (P(gold known | test) ~ 0.48)
kin = M.K & M.inpool
r_s1 = (kin.mean() / M.known.sum(1).mean()) / ((1 - kin.mean()) / (200 - M.known.sum(1).mean()))
kt = M.tk.sum(1).mean()
r_te = (0.48 / kt) / (0.52 / (200 - kt))
adj = float(np.log(r_te / r_s1))
w_adj = w_all.copy(); w_adj[1] += adj
out("WEIGHTS", {"w_all": dict(zip(M.NAMES, np.round(w_all, 3).tolist())), "prior_ratio_s1": round(float(r_s1), 3), "prior_ratio_test": round(float(r_te), 3),
                "known_offset_adj": round(adj, 3)})

# (5) candidate CSVs (scratchpad only), format validation, overlap with the submitted CSV
cand_dir = SP / "cands"; cand_dir.mkdir(exist_ok=True)
with open(ROOT / "runs/sub_base23_inner5_20261206/2024320196_final.csv", newline="", encoding="utf-8") as h:
    sub = np.asarray([[M.pos[i] for i in r[1:11]] for r in list(csv.reader(h))[1:]])
variants = {"A_known": Xt @ w_all, "B_known_prior": Xt @ w_adj}
for nm in list(variants):
    variants[nm + "_csls"] = csls(variants[nm], M.test_c)
for nm, scr in variants.items():
    top = np.take_along_axis(M.test_c, np.argsort(-scr, 1, kind="stable")[:, :10], 1)
    path = cand_dir / f"cand_{nm}.csv"
    write_predictions(path, test_qids, [[item_ids[i] for i in row] for row in top], item_ids)
    chk = validate_prediction_file(path, test_qids, item_ids)
    ov = np.mean([len(set(top[i]) & set(sub[i])) for i in range(len(top))])
    out(f"CAND_{nm}", {"valid": chk.get("valid"), "rows": len(top), "mean_overlap_with_submitted_top10": round(float(ov), 3),
                       "top1_eq_submitted": round(float((top[:, 0] == sub[:, 0]).mean()), 4),
                       "train20_share_top10": round(float(M.tr20[top].mean()), 4), "train20_share_top1": round(float(M.tr20[top[:, 0]].mean()), 4)})
out("SUBMITTED_REF", {"train20_share_top10": round(float(M.tr20[sub].mean()), 4), "train20_share_top1": round(float(M.tr20[sub[:, 0]].mean()), 4)})
np.savez(SP / "c50_arrays.npz", w_all=w_all, w_adj=w_adj, sc_dev=sc_dev)
print("C50DONE")
