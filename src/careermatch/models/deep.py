"""Deep learning : réseau « two-tower » (PyTorch) entraîné sur les pseudo-candidats O*NET.

* Tour candidat : embeddings des technologies (EmbeddingBag pondéré) + projection des
  35 compétences génériques -> MLP -> vecteur de dimension d.
* Tour métier   : embedding propre au métier + MLP sur son vecteur de 35 compétences
  + moyenne des embeddings de ses technologies (partagés avec la tour candidat).
* Score = produit scalaire / température ; perte = entropie croisée sur les 910 métiers
  avec cibles douces (métier d'origine + son groupe O*NET détaillé).
"""
from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..onet import OnetCatalog
from .base import Recommender


def _bag(profiles, n_items):
    idx, w, off = [], [], []
    for p in profiles:
        off.append(len(idx))
        if p.items:
            for j, v in p.items.items():
                idx.append(j); w.append(v)
        else:
            idx.append(n_items); w.append(0.0)          # index de padding
    return (torch.tensor(idx, dtype=torch.long), torch.tensor(w, dtype=torch.float32),
            torch.tensor(off, dtype=torch.long))


class TwoTowerNet(nn.Module):
    def __init__(self, n_items, n_occ, occ_comp, occ_items, dim=128, hidden=256, dropout=0.2):
        super().__init__()
        self.item_emb = nn.EmbeddingBag(n_items + 1, dim, mode="sum", padding_idx=n_items)
        self.gen = nn.Linear(35, dim)
        self.cand_mlp = nn.Sequential(nn.Linear(2 * dim, hidden), nn.GELU(), nn.Dropout(dropout),
                                      nn.Linear(hidden, dim))
        self.occ_id = nn.Embedding(n_occ, dim)
        nn.init.normal_(self.occ_id.weight, std=0.01)
        self.occ_mlp = nn.Sequential(nn.Linear(35 + dim, hidden), nn.GELU(), nn.Linear(hidden, dim))
        self.register_buffer("occ_comp", torch.tensor(occ_comp, dtype=torch.float32))
        self.occ_items = occ_items      # (idx, w, off) des technologies de chaque métier
        self.log_scale = nn.Parameter(torch.tensor(np.log(10.0), dtype=torch.float32))

    def occ_vectors(self):
        idx, w, off = self.occ_items
        tech = self.item_emb(idx, off, per_sample_weights=w)
        h = self.occ_mlp(torch.cat([self.occ_comp, tech], dim=1)) + self.occ_id.weight
        return F.normalize(h, dim=1)

    def cand_vectors(self, idx, w, off, gen):
        h = torch.cat([self.item_emb(idx, off, per_sample_weights=w), self.gen(gen)], dim=1)
        return F.normalize(self.cand_mlp(h), dim=1)

    def forward(self, idx, w, off, gen):
        return self.cand_vectors(idx, w, off, gen) @ self.occ_vectors().T * self.log_scale.exp()


class TwoTowerDL(Recommender):
    name = "dl_two_tower"
    family = "Deep learning"
    description = "Réseau de neurones two-tower (PyTorch) entraîné sur pseudo-candidats O*NET."

    def __init__(self, dim=128, epochs=8, batch_size=512, lr=2e-3, seed=0, item_dropout=0.2):
        self.dim, self.epochs, self.bs, self.lr, self.seed = dim, epochs, batch_size, lr, seed
        self.item_dropout = item_dropout
        self.history = []

    def _targets(self, cat: OnetCatalog, labels):
        broad = cat.broad_group
        T = np.zeros((len(labels), cat.n), dtype=np.float32)
        for r, o in enumerate(labels):
            same = broad == broad[o]
            T[r, same] = 0.1 / max(same.sum() - 1, 1)
            T[r, o] = 0.9 if same.sum() > 1 else 1.0
        return T

    def fit(self, cat, train_profiles=None, train_labels=None, val=None):
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        torch.set_num_threads(max(1, torch.get_num_threads()))
        self.n_items = cat.n_items
        occ_idx, occ_w, occ_off = [], [], []
        for o in range(cat.n):
            row = cat.R[o]
            occ_off.append(len(occ_idx))
            if row.nnz:
                occ_idx.extend(row.indices.tolist()); occ_w.extend((row.data / row.data.sum()).tolist())
            else:
                occ_idx.append(cat.n_items); occ_w.append(0.0)
        occ_items = (torch.tensor(occ_idx), torch.tensor(occ_w, dtype=torch.float32), torch.tensor(occ_off))
        self.net = TwoTowerNet(cat.n_items, cat.n, cat.comp, occ_items, dim=self.dim)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=1e-4)
        T_all = self._targets(cat, train_labels)
        G_all = np.stack([p.generic for p in train_profiles]).astype(np.float32)
        n = len(train_profiles)
        steps = self.epochs * ((n + self.bs - 1) // self.bs)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=self.lr, total_steps=steps)
        best, best_state = -1, None
        for ep in range(self.epochs):
            self.net.train()
            perm = rng.permutation(n)
            tot = 0.0
            for s in range(0, n, self.bs):
                b = perm[s:s + self.bs]
                batch = []
                for i in b:     # dropout d'items : robustesse aux profils incomplets
                    p = train_profiles[i]
                    if p.items and self.item_dropout:
                        keep = {j: v for j, v in p.items.items() if rng.random() > self.item_dropout}
                        p = copy.copy(p); p.items = keep or p.items
                    batch.append(p)
                idx, w, off = _bag(batch, self.n_items)
                logits = self.net(idx, w, off, torch.from_numpy(G_all[b]))
                loss = -(torch.from_numpy(T_all[b]) * F.log_softmax(logits, dim=1)).sum(1).mean()
                opt.zero_grad(); loss.backward(); opt.step(); sched.step()
                tot += loss.item() * len(b)
            msg = {"epoch": ep + 1, "loss": tot / n}
            if val is not None:
                from ..metrics import per_query
                vp, vr = val
                ndcg = per_query(self.score(vp), vr, ks=(10,))["NDCG@10"].mean()
                msg["val_ndcg10"] = float(ndcg)
                if ndcg > best:
                    best, best_state = ndcg, copy.deepcopy(self.net.state_dict())
            self.history.append(msg)
            print("   [DL]", msg, flush=True)
        if best_state is not None:
            self.net.load_state_dict(best_state)
        self.net.eval()
        return self

    @torch.no_grad()
    def score(self, profiles):
        self.net.eval()
        occ = self.net.occ_vectors()
        out = []
        for s in range(0, len(profiles), 4096):
            chunk = profiles[s:s + 4096]
            idx, w, off = _bag(chunk, self.n_items)
            gen = torch.from_numpy(np.stack([p.generic for p in chunk]).astype(np.float32))
            out.append((self.net.cand_vectors(idx, w, off, gen) @ occ.T).numpy())
        return np.concatenate(out).astype(np.float32)
