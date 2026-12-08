"""AI beam prediction (3GPP Rel-18 'spatial beam prediction' style) + baselines + antenna-mismatch experiment.

Task: in the serving sector, measure the 8 wide Set B beams -> predict the best of the 64 narrow Set A beams.
      Variant 2: predict from position (x, y) + serving sector only.
Split: by street segment (GroupShuffleSplit), the test streets are never seen in training.

Models: small MLP (PyTorch), gradient-boosted trees (sklearn HistGradientBoosting).
Baselines: exhaustive 64-beam sweep, hierarchical (best wide beam -> sweep its narrow children),
           nearest-neighbour beam-map lookup by position, random top-k.
Metrics: top-k accuracy, mean / 95th-percentile power loss vs the best beam when the top-k
         predicted beams are swept and the best of them is used, beams measured per decision.

Mismatch experiment (the headline):
  ideal->ideal, ideal->real, real->real, and ideal model fine-tuned with 5/10/20 % real data
  (vs training on that same small real set from scratch).
  'ideal' = 3GPP 38.901 element; 'real' = HFSS element + radome (placeholder until the HFSS export exists).

Run:  python 05_beam_ai/train_eval.py
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.cfg import load_config, p, save_json, seed_everything  # noqa: E402
from common.network import children_of_wide_beams, codebooks  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
C0 = 299_792_458.0


# ----------------------------------------------------------------------------- data
def db(x):
    return 10 * np.log10(np.maximum(x, 1e-30))


def build(d, model, noise_dbm):
    pa, pb = d[f"pa_{model}"], d[f"pb_{model}"]                      # (U, 9, 64), (U, 9, 8) mW
    serv = pa.max(2).argmax(1)                                        # serving sector
    u = np.arange(len(serv))
    pa_s = db(pa[u, serv])                                            # (U, 64) dBm
    pb_s = db(pb[u, serv])                                            # (U, 8) dBm
    label = pa_s.argmax(1)
    best_snr = pa_s.max(1) - noise_dbm
    onehot = np.eye(pa.shape[1])[serv]
    f_setb = np.c_[pb_s - pb_s.max(1, keepdims=True), (pb_s.max(1, keepdims=True) - noise_dbm) / 30.0, onehot]
    hs = 300.0
    f_pos = np.c_[d["x"] / hs, d["y"] / hs, onehot]
    los = d[f"los_{model}"][u, serv]
    return {"pa": pa_s, "pb": pb_s, "label": label, "serv": serv, "snr": best_snr,
            "f_setb": f_setb.astype(np.float32), "f_pos": f_pos.astype(np.float32), "los": los}


# ----------------------------------------------------------------------------- models
class MLP(nn.Module):
    def __init__(self, n_in, n_out, hidden):
        super().__init__()
        layers, last = [], n_in
        for h in hidden:
            layers += [nn.Linear(last, h), nn.ReLU(), nn.Dropout(0.1)]
            last = h
        layers.append(nn.Linear(last, n_out))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class MLPModel:
    def __init__(self, cfg, n_out=64):
        self.c = cfg["beam_ai"]["mlp"]
        self.n_out = n_out
        self.net = None

    def fit(self, x, y, epochs=None, lr=None, warm=False, seed=0):
        torch.manual_seed(seed)
        if not warm:
            self.mu, self.sd = x.mean(0), x.std(0) + 1e-6
            self.net = MLP(x.shape[1], self.n_out, self.c["hidden"]).to(DEV)
        xt = torch.tensor((x - self.mu) / self.sd, device=DEV)
        yt = torch.tensor(y, device=DEV, dtype=torch.long)
        opt = torch.optim.AdamW(self.net.parameters(), lr=lr or self.c["lr"], weight_decay=self.c["weight_decay"])
        n_ep = epochs or self.c["epochs"]
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, n_ep)
        bs = self.c["batch"]
        g = torch.Generator(device="cpu").manual_seed(seed)
        self.net.train()
        for _ in range(n_ep):
            perm = torch.randperm(len(xt), generator=g).to(DEV)
            for i in range(0, len(xt), bs):
                idx = perm[i:i + bs]
                loss = nn.functional.cross_entropy(self.net(xt[idx]), yt[idx], label_smoothing=0.05)
                opt.zero_grad()
                loss.backward()
                opt.step()
            sched.step()
        return self

    def scores(self, x):
        self.net.eval()
        with torch.no_grad():
            return self.net(torch.tensor((x - self.mu) / self.sd, device=DEV)).softmax(1).cpu().numpy()

    def clone(self):
        import copy
        m = MLPModel.__new__(MLPModel)
        m.c, m.n_out, m.mu, m.sd = self.c, self.n_out, self.mu, self.sd
        m.net = copy.deepcopy(self.net)
        return m


class GBTModel:
    def __init__(self, seed, n_out=64):
        # fixed iterations: early stopping needs a stratified split, which fails on rare beams
        self.m = HistGradientBoostingClassifier(max_iter=100, learning_rate=0.1, max_leaf_nodes=31,
                                                l2_regularization=1.0, early_stopping=False, random_state=seed)
        self.n_out = n_out

    def fit(self, x, y):
        self.m.fit(x, y)
        return self

    def scores(self, x):
        pr = self.m.predict_proba(x)
        out = np.zeros((len(x), self.n_out))
        out[:, self.m.classes_] = pr
        return out


# ----------------------------------------------------------------------------- metrics
def eval_scores(scores, data, idx, kmax, n_setb=8):
    pa = data["pa"][idx]
    best = pa.max(1)
    order = np.argsort(-scores, 1)
    acc, loss_mean, loss_p95 = [], [], []
    for k in range(1, kmax + 1):
        topk = order[:, :k]
        hit = np.any(topk == data["label"][idx][:, None], 1)
        got = np.take_along_axis(pa, topk, 1).max(1)
        l = best - got
        acc.append(float(hit.mean()))
        loss_mean.append(float(l.mean()))
        loss_p95.append(float(np.percentile(l, 95)))
    los = data["los"][idx]
    top1 = order[:, 0] == data["label"][idx]
    return {"topk_acc": acc, "loss_mean_db": loss_mean, "loss_p95_db": loss_p95,
            "overhead_beams": [n_setb + k for k in range(1, kmax + 1)],
            "top1_los": float(top1[los].mean()) if los.any() else None,
            "top1_nlos": float(top1[~los].mean()) if (~los).any() else None,
            "n_test": int(len(idx)), "n_los": int(los.sum())}


def hierarchical(data, idx, children):
    pa, pb = data["pa"][idx], data["pb"][idx]
    wide = pb.argmax(1)
    loss, ov, hit = [], [], []
    for i in range(len(idx)):
        ch = children[wide[i]]
        if len(ch) == 0:
            ch = np.arange(pa.shape[1])
        loss.append(pa[i].max() - pa[i, ch].max())
        ov.append(8 + len(ch))
        hit.append(pa[i].argmax() in ch)
    return {"acc": float(np.mean(hit)), "loss_mean_db": float(np.mean(loss)),
            "loss_p95_db": float(np.percentile(loss, 95)), "overhead_mean_beams": float(np.mean(ov))}


def knn_scores(data, tr, te, k):
    """Nearest-neighbour beam map: average the relative beam-power profile of the k nearest
    training users of the same serving sector."""
    rel = data["pa"] - data["pa"].max(1, keepdims=True)
    xy = data["f_pos"][:, :2] * 300.0
    out = np.full((len(te), 64), -100.0)
    for s in np.unique(data["serv"][te]):
        tr_s = tr[data["serv"][tr] == s]
        te_mask = data["serv"][te] == s
        if len(tr_s) == 0:
            continue
        nn_ = NearestNeighbors(n_neighbors=min(k, len(tr_s))).fit(xy[tr_s])
        _, ind = nn_.kneighbors(xy[te][te_mask])
        out[te_mask] = rel[tr_s][ind].mean(1)
    return out


# ----------------------------------------------------------------------------- main
def main():
    cfg = load_config()
    seed = cfg["seed"]
    seed_everything(seed)
    bc = cfg["beam_ai"]
    kmax = bc["topk_max"]
    d = dict(np.load(p("04_dataset/beams_7p5GHz.npz")))
    noise = float(d["noise_dbm"])
    ideal, real = build(d, "tr38901", noise), build(d, "hfss", noise)

    keep = np.where((ideal["snr"] >= cfg["dataset"]["min_snr_db"]) & (real["snr"] >= cfg["dataset"]["min_snr_db"]))[0]
    gss = GroupShuffleSplit(n_splits=1, test_size=cfg["dataset"]["test_fraction"], random_state=seed)
    tr_i, te_i = next(gss.split(keep, groups=d["segment"][keep]))
    tr, te = keep[tr_i], keep[te_i]
    assert not set(d["segment"][tr]) & set(d["segment"][te])
    print(f"users kept {len(keep)} / {len(d['x'])}; train {len(tr)} on {len(set(d['segment'][tr]))} segments, "
          f"test {len(te)} on {len(set(d['segment'][te]))} unseen segments; device {DEV}")

    band = cfg["bands"]["fr3_7p5"]
    cb = codebooks(cfg, band["array"]["rows"], band["array"]["cols"], C0 / band["frequency_hz"])
    children = children_of_wide_beams(cb, C0 / band["frequency_hz"])

    res = {"placeholder_pattern": cfg["antenna"]["placeholder"], "split": "by street segment",
           "n_users": int(len(d["x"])), "n_kept": int(len(keep)), "n_train": int(len(tr)), "n_test": int(len(te)),
           "children_sizes": [int(len(c)) for c in children], "methods": {}, "mismatch": {}}

    # ---- main comparison on the 'real' antenna (what would be deployed)
    data = real
    t0 = time.time()
    M = res["methods"]
    M["exhaustive"] = {"acc": 1.0, "loss_mean_db": 0.0, "loss_p95_db": 0.0, "overhead_mean_beams": 64}
    M["hierarchical"] = hierarchical(data, te, children)
    rng = np.random.default_rng(seed)
    M["random"] = eval_scores(rng.random((len(te), 64)), data, te, kmax, n_setb=0)
    M["knn_position"] = eval_scores(knn_scores(data, tr, te, bc["knn_k"]), data, te, kmax, n_setb=0)
    mlp_b = MLPModel(cfg).fit(data["f_setb"][tr], data["label"][tr], seed=seed)
    M["mlp_setb"] = eval_scores(mlp_b.scores(data["f_setb"][te]), data, te, kmax)
    gbt_b = GBTModel(seed).fit(data["f_setb"][tr], data["label"][tr])
    M["gbt_setb"] = eval_scores(gbt_b.scores(data["f_setb"][te]), data, te, kmax)
    mlp_p = MLPModel(cfg).fit(data["f_pos"][tr], data["label"][tr], seed=seed)
    M["mlp_position"] = eval_scores(mlp_p.scores(data["f_pos"][te]), data, te, kmax, n_setb=0)
    gbt_p = GBTModel(seed).fit(data["f_pos"][tr], data["label"][tr])
    M["gbt_position"] = eval_scores(gbt_p.scores(data["f_pos"][te]), data, te, kmax, n_setb=0)
    print(f"main comparison done in {time.time() - t0:.0f} s")
    for k_, v in M.items():
        if "topk_acc" in v:
            print(f"  {k_:14s} top1 {v['topk_acc'][0]:.3f} top4 {v['topk_acc'][3]:.3f} "
                  f"loss@k=4 {v['loss_mean_db'][3]:.2f} dB (p95 {v['loss_p95_db'][3]:.2f})")
        else:
            print(f"  {k_:14s} {v}")

    # ---- mismatch experiment (MLP, Set B input, and position input)
    for feat in ("f_setb", "f_pos"):
        n_setb = 8 if feat == "f_setb" else 0
        R = res["mismatch"][feat] = {}
        m_ideal = MLPModel(cfg).fit(ideal[feat][tr], ideal["label"][tr], seed=seed)
        R["ideal->ideal"] = eval_scores(m_ideal.scores(ideal[feat][te]), ideal, te, kmax, n_setb)
        R["ideal->real"] = eval_scores(m_ideal.scores(real[feat][te]), real, te, kmax, n_setb)
        m_real = MLPModel(cfg).fit(real[feat][tr], real["label"][tr], seed=seed)
        R["real->real"] = eval_scores(m_real.scores(real[feat][te]), real, te, kmax, n_setb)
        for frac in bc["finetune_fractions"]:
            sub = rng.choice(tr, size=max(16, int(frac * len(tr))), replace=False)
            ft = m_ideal.clone().fit(real[feat][sub], real["label"][sub], epochs=60,
                                     lr=bc["mlp"]["lr"] * 0.3, warm=True, seed=seed)
            R[f"ideal+ft{int(frac*100)}%->real"] = eval_scores(ft.scores(real[feat][te]), real, te, kmax, n_setb)
            scratch = MLPModel(cfg).fit(real[feat][sub], real["label"][sub], seed=seed)
            R[f"scratch{int(frac*100)}%->real"] = eval_scores(scratch.scores(real[feat][te]), real, te, kmax, n_setb)
        print(f"mismatch [{feat}]: " + ", ".join(f"{k_} top1={v['topk_acc'][0]:.3f}" for k_, v in R.items()))

    # label agreement between antenna models (how different are the 'best beams' at all?)
    res["label_agreement_ideal_vs_real"] = float(np.mean(ideal["label"][keep] == real["label"][keep]))
    res["serving_agreement_ideal_vs_real"] = float(np.mean(ideal["serv"][keep] == real["serv"][keep]))
    res["los_fraction_test"] = float(real["los"][te].mean())
    save_json(res, "05_beam_ai/results.json")
    print("label agreement ideal vs real:", res["label_agreement_ideal_vs_real"])
    print("saved 05_beam_ai/results.json")


if __name__ == "__main__":
    main()
