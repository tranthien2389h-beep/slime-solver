"""Beat the slime mould: population-weighted mesh network design.

Candidate nodes = peaks + "food" nodes at dense population spots.
Candidate links = Delaunay + k-nearest-neighbour edges (+ MST edges).
Start from the MST over all candidate nodes, then greedy edge
addition/deletion minimising a priced objective

    F = length_km + A*(1-people_near) + B*detour + C*cut_off
        + shortfall penalties below target levels,

all metrics exact: people within 1 km of a link, mean detour over all
peak pairs, share of track that is a bridge stranding a peak.
Addition gains are exact and vectorised (maintained peak distances +
bridge tree); deletion uses an optimistic bound to order candidates and
exact evaluation before accepting. Deterministic, no clocks/randomness.
"""
import json
import sys

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra, minimum_spanning_tree
from scipy.spatial import Delaunay, cKDTree
from scipy.spatial.distance import cdist

PARAMS = dict(
    n_food=140, spacing=1.45, knn=8, max_edge=11.0,
    A=250.0, B=120.0, C=120.0,                 # soft prices, km per unit
    a=5000.0, b=2500.0, c=2500.0,              # shortfall penalties
    p_target=0.75, d_target=1.34, c_target=0.07,
    rounds=4, init='food_mst', lns=60, spurs=70, lns2=30, adaptive=1,
)


def food_nodes(people, peaks, n_food, spacing):
    X = np.array(people, float)
    F = [tuple(p) for p in peaks]
    tree = cKDTree(X[:, :2])
    balls = tree.query_ball_point(X[:, :2], 1.2)
    score = np.array([X[b, 2].sum() if b else 0.0 for b in balls])
    order = np.lexsort((np.arange(len(X)), -score))
    pts = np.array(F)
    for idx in order:
        if len(F) >= len(peaks) + n_food:
            break
        p = X[idx, :2]
        if np.hypot(*(pts - p).T).min() > spacing:
            F.append(tuple(p))
            pts = np.array(F)
    return np.array(F)


def candidate_edges(X, knn, max_edge, npk=50):
    edges = set()
    tri = Delaunay(X)
    for t in tri.simplices:
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[0], t[2])):
            edges.add((min(a, b), max(a, b)))
    _, idx = cKDTree(X).query(X, k=min(knn + 1, len(X)))
    for i in range(len(X)):
        for j in idx[i, 1:]:
            edges.add((min(i, int(j)), max(i, int(j))))
    M = minimum_spanning_tree(cdist(X, X)).tocoo()
    mst = {(min(a, b), max(a, b)) for a, b in zip(M.row, M.col)}
    Mp = minimum_spanning_tree(cdist(X[:npk], X[:npk])).tocoo()
    peak_mst = {(min(a, b), max(a, b)) for a, b in zip(Mp.row, Mp.col)}
    edges |= mst | peak_mst
    e = np.array(sorted(edges))
    L = np.hypot(*(X[e[:, 0]] - X[e[:, 1]]).T)
    keep = (L <= max_edge) | np.array([tuple(x) in mst or tuple(x) in peak_mst for x in e])
    e, L = e[keep], L[keep]
    return e, L, np.array([tuple(x) in mst for x in e]), np.array([tuple(x) in peak_mst for x in e])


class Solver:
    def __init__(self, people, peaks, prm):
        self.prm = prm
        self.P = np.array(people, float)
        self.peaks = np.array(peaks, float)
        self.npk = len(peaks)
        self.X = food_nodes(people, peaks, prm['n_food'], prm['spacing'])
        self.n = len(self.X)
        self.e, self.L, self.mst, self.peak_mst = candidate_edges(self.X, prm['knn'], prm['max_edge'], self.npk)
        self.ne = len(self.e)
        self.e_list = [(int(a), int(b)) for a, b in self.e]
        self.pop = self.P[:, 2]
        self.totpop = self.pop.sum()
        # cell <-> edge coverage (cell centre within 1 km of segment)
        A = self.X[self.e[:, 0]]; B = self.X[self.e[:, 1]]; AB = B - A
        denom = (AB ** 2).sum(1)
        C = self.P[:, :2]
        rows, cols = [], []
        for s in range(0, len(C), 800):
            c = C[s:s + 800]
            t = np.einsum('ced,ed->ce', c[:, None, :] - A[None], AB) / denom[None]
            t = np.clip(t, 0, 1)
            proj = A[None] + t[:, :, None] * AB[None]
            dist = np.hypot(*(c[:, None, :] - proj).transpose(2, 0, 1))
            ii, jj = np.where(dist <= 1.0)
            rows.append(ii + s); cols.append(jj)
        r = np.concatenate(rows); c_ = np.concatenate(cols)
        self.cov_rows, self.cov_cols = r, c_
        self.cov = csr_matrix((np.ones(len(r)), (r, c_)), shape=(len(C), self.ne))
        self.edge_cells = [np.where(c_ == j)[0] for j in range(self.ne)] \
            if False else None
        # per-edge cell lists from cov CSC
        csc = self.cov.tocsc()
        self.edge_cells = [csc.indices[csc.indptr[j]:csc.indptr[j + 1]] for j in range(self.ne)]
        D = cdist(self.peaks, self.peaks)
        self.iu = np.triu_indices(self.npk, 1)
        self.straight = D[self.iu]
        self.mask = (self.peak_mst if prm.get('init') == 'peak_mst' else self.mst).copy()
        self.cnt = np.asarray(self.cov[:, self.mask].sum(axis=1)).ravel().astype(int)
        self.length = float(self.L[self.mask].sum())
        self.people = float(self.pop[self.cnt > 0].sum() / self.totpop)
        self.refresh()

    # ---- bridges / cutoff structure for a mask ----
    def bridge_info(self, mask):
        idx = np.where(mask)[0]
        adj = [[] for _ in range(self.n)]
        for ei in idx:
            a, b = self.e_list[ei]
            adj[a].append((b, int(ei))); adj[b].append((a, int(ei)))
        disc = [-1] * self.n; low = [0] * self.n
        parent = [-1] * self.n; pe = [-1] * self.n; sub = [0] * self.n
        timer = 0; bridge_eis = []
        for s in range(self.n):
            if disc[s] >= 0 or not adj[s]:
                continue
            disc[s] = low[s] = timer; timer += 1
            sub[s] = 1 if s < self.npk else 0
            stack = [(s, iter(adj[s]))]
            while stack:
                u, it = stack[-1]; adv = False
                for v, ei in it:
                    if ei == pe[u]:
                        continue
                    if disc[v] >= 0:
                        low[u] = min(low[u], disc[v])
                    else:
                        disc[v] = low[v] = timer; timer += 1
                        parent[v] = u; pe[v] = ei
                        sub[v] = 1 if v < self.npk else 0
                        stack.append((v, iter(adj[v]))); adv = True; break
                if not adv:
                    stack.pop()
                    if parent[u] >= 0:
                        p = parent[u]
                        sub[p] += sub[u]; low[p] = min(low[p], low[u])
                        if low[u] > disc[p]:
                            bridge_eis.append(pe[u])
        total_pk = sum(1 for i in range(self.npk) if adj[i])
        bridge_set = set(bridge_eis)
        sep_of = {}
        child_of = {pe[u]: u for u in range(self.n) if pe[u] in bridge_set}
        sep_km = 0.0
        for ei in bridge_eis:
            u = child_of.get(ei)
            sep = float(self.L[ei]) if (u is not None and 0 < sub[u] < total_pk) else 0.0
            sep_of[ei] = sep
            sep_km += sep
        return adj, bridge_set, sep_of, sep_km

    def refresh(self):
        idx = np.where(self.mask)[0]
        e, w = self.e[idx], self.L[idx]
        G = csr_matrix((np.r_[w, w], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])),
                       shape=(self.n, self.n))
        self.Dpk = dijkstra(G, indices=np.arange(self.npk))
        vals = self.Dpk[:, :self.npk][self.iu]
        self.detour = float(np.mean(vals / self.straight)) if np.isfinite(vals).all() else 9.9
        adj, self.bridge_set, self.sep_of, self.cut_km = self.bridge_info(self.mask)
        self.cutoff = self.cut_km / self.length if self.length else 1.0
        self.F = self.objective_from(self.length, self.people, self.detour, self.cutoff)
        # bridge tree for addition path queries
        comp = [-1] * self.n; nc = 0
        for s in range(self.n):
            if comp[s] >= 0:
                continue
            comp[s] = nc; stack = [s]
            while stack:
                u = stack.pop()
                for v, ei in adj[u]:
                    if ei in self.bridge_set or comp[v] >= 0:
                        continue
                    comp[v] = nc; stack.append(v)
            nc += 1
        self.comp = np.array(comp)
        tree = [[] for _ in range(nc)]
        for ei in sorted(self.bridge_set):
            a, b = self.e_list[ei]
            tree[comp[a]].append((comp[b], self.sep_of[ei]))
            tree[comp[b]].append((comp[a], self.sep_of[ei]))
        tpar = np.full(nc, -1); tdepth = np.zeros(nc, dtype=int)
        tpref = np.zeros(nc); troot = np.arange(nc)
        seen = np.zeros(nc, bool)
        for s in range(nc):
            if seen[s]:
                continue
            seen[s] = True; stack = [s]
            while stack:
                u = stack.pop()
                for v, sep in tree[u]:
                    if not seen[v]:
                        seen[v] = True; tpar[v] = u
                        tdepth[v] = tdepth[u] + 1; tpref[v] = tpref[u] + sep
                        troot[v] = s; stack.append(v)
        self.tpar, self.tdepth, self.tpref, self.troot = tpar, tdepth, tpref, troot
        # binary lifting table
        LOG = max(1, int(np.log2(max(nc, 2))) + 1)
        up = np.zeros((LOG, nc), dtype=int)
        up[0] = np.where(tpar >= 0, tpar, np.arange(nc))
        for k in range(1, LOG):
            up[k] = up[k - 1][up[k - 1]]
        self.up = up

    def path_sep_km(self, us, vs):
        """Vectorised separating-bridge km on bridge-tree paths u-v."""
        a = self.comp[us].copy(); b = self.comp[vs].copy()
        same = self.troot[a] == self.troot[b]
        a0, b0 = a.copy(), b.copy()
        # lift deeper to equal depth
        for k in range(self.up.shape[0] - 1, -1, -1):
            da = self.tdepth[a] - self.tdepth[b]
            m = da >= (1 << k)
            a = np.where(m, self.up[k][a], a)
            db = self.tdepth[b] - self.tdepth[a]
            m = db >= (1 << k)
            b = np.where(m, self.up[k][b], b)
        for k in range(self.up.shape[0] - 1, -1, -1):
            ua, ub = self.up[k][a], self.up[k][b]
            m = ua != ub
            a = np.where(m, ua, a); b = np.where(m, ub, b)
        lca = np.where(a == b, a, self.up[0][a])
        sep = self.tpref[a0] + self.tpref[b0] - 2 * self.tpref[lca]
        return np.where(same, sep, 0.0)

    def objective_from(self, length, people, det, cut):
        p = self.prm
        return (length + p['A'] * (1 - people) + p['B'] * det + p['C'] * cut
                + p['a'] * np.maximum(0.0, p['p_target'] - people)
                + p['b'] * np.maximum(0.0, det - p['d_target'])
                + p['c'] * np.maximum(0.0, cut - p['c_target']))

    def prune_mask(self, mask):
        """Keep only edges in the component containing peak 0."""
        adj = [[] for _ in range(self.n)]
        for ei in np.where(mask)[0]:
            a, b = self.e_list[ei]
            adj[a].append(b); adj[b].append(a)
        seen = np.zeros(self.n, bool); seen[0] = True; stack = [0]
        while stack:
            u = stack.pop()
            for v in adj[u]:
                if not seen[v]:
                    seen[v] = True; stack.append(v)
        keep = seen[self.e[:, 0]] & seen[self.e[:, 1]]
        return mask & keep, seen

    def apply(self, ei):
        adding = not self.mask[ei]
        self.mask[ei] = adding
        if not adding:
            self.mask, _ = self.prune_mask(self.mask)
        self.cnt = np.asarray(self.cov[:, self.mask].sum(axis=1)).ravel().astype(int)
        self.length = float(self.L[self.mask].sum())
        self.people = float(self.pop[self.cnt > 0].sum() / self.totpop)
        self.refresh()

    # ---- greedy phases ----
    def greedy_add(self):
        while True:
            _, main = self.prune_mask(self.mask)
            cand = np.where(~self.mask & (main[self.e[:, 0]] | main[self.e[:, 1]]))[0]
            if len(cand) == 0:
                return
            u, v, w = self.e[cand, 0], self.e[cand, 1], self.L[cand]
            gain_pop = np.asarray(self.cov.T @ (self.pop * (self.cnt == 0))).ravel()[cand]
            people = self.people + gain_pop / self.totpop
            length = self.length + w
            du = self.Dpk[:, u]; dv = self.Dpk[:, v]
            i, j = self.iu
            alt = np.minimum(du[i] + w + dv[j], dv[i] + w + du[j])
            cur = self.Dpk[:, :self.npk][self.iu]
            det = (np.minimum(cur[:, None], alt) / self.straight[:, None]).mean(axis=0)
            cut = (self.cut_km - self.path_sep_km(u, v)) / length
            F = self.objective_from(length, people, det, cut)
            k = int(np.argmin(F))
            if F[k] < self.F - 1e-6:
                self.apply(int(cand[k]))
            else:
                return

    def exact_metrics_without(self, ei):
        mask = self.mask.copy(); mask[ei] = False
        mask, _ = self.prune_mask(mask)
        removed = self.mask & ~mask
        length = self.length - float(self.L[removed].sum())
        cnt = self.cnt.copy()
        for r in np.where(removed)[0]:
            cnt[self.edge_cells[r]] -= 1
        people = float(self.pop[cnt > 0].sum() / self.totpop)
        u, v = self.e_list[ei]
        if np.abs(self.Dpk[:, u] - self.Dpk[:, v]).max() < self.L[ei] - 1e-9 \
                and removed.sum() == 1:
            det = self.detour   # edge on no peak-pair shortest path
        else:
            idx = np.where(mask)[0]
            e, w = self.e[idx], self.L[idx]
            G = csr_matrix((np.r_[w, w], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])),
                           shape=(self.n, self.n))
            D = dijkstra(G, indices=np.arange(self.npk))
            vals = D[:, :self.npk][self.iu]
            det = float(np.mean(vals / self.straight)) if np.isfinite(vals).all() else 9.9
        _, _, _, sep_km = self.bridge_info(mask)
        return length, people, det, sep_km / length if length else 1.0

    def greedy_delete(self):
        while True:
            cand = np.where(self.mask)[0]
            loss_pop = np.asarray(self.cov.T @ (self.pop * (self.cnt == 1))).ravel()
            people = self.people - loss_pop[cand] / self.totpop
            length = self.length - self.L[cand]
            cut = self.cut_km / np.maximum(length, 1e-9)
            bound = self.objective_from(length, people, self.detour, cut)
            # never delete a bridge that strands a peak
            for t, ei in enumerate(cand):
                if self.sep_of.get(int(ei), 0.0) > 0:
                    bound[t] = np.inf
            order = np.argsort(bound, kind='stable')
            deleted = False
            for t in order:
                if bound[t] >= self.F - 1e-6:
                    break
                ei = int(cand[t])
                m = self.exact_metrics_without(ei)
                F = self.objective_from(*m)
                if F < self.F - 1e-6:
                    # accept only if no other candidate's bound beats it much;
                    # bounds are optimistic, so check a few more is unnecessary:
                    # delete best exact found so far if it beats next bound
                    self.apply(ei)
                    deleted = True
                    break
            if not deleted:
                return

    def reset(self, mask):
        self.mask = mask.copy()
        self.cnt = np.asarray(self.cov[:, self.mask].sum(axis=1)).ravel().astype(int)
        self.length = float(self.L[self.mask].sum())
        self.people = float(self.pop[self.cnt > 0].sum() / self.totpop)
        self.refresh()

    def solve(self):
        best = None
        for init_mask in (self.mst, self.peak_mst):
            self.reset(init_mask)
            for _ in range(self.prm['rounds']):
                before = self.F
                self.greedy_add()
                self.greedy_delete()
                if before - self.F < 0.5:
                    break
            if best is None or self.F < best[0]:
                best = (self.F, self.mask.copy())
        # large-neighbourhood search: seeded perturbations of the best mask
        rng = np.random.default_rng(12345)
        for it in range(self.prm.get('lns', 0)):
            self.reset(best[1])
            present = np.where(self.mask)[0]
            deletable = [ei for ei in present if self.sep_of.get(int(ei), 0.0) == 0]
            k = max(4, int(0.07 * len(deletable)))
            drop = rng.choice(deletable, size=min(k, len(deletable)), replace=False)
            mask = self.mask.copy(); mask[drop] = False
            mask, _ = self.prune_mask(mask)
            # repair: ensure peaks connected via peak MST edges if needed
            self.reset(mask)
            if not np.isfinite(self.Dpk[:, :self.npk]).all():
                self.reset(mask | self.peak_mst)
            for _ in range(self.prm['rounds']):
                before = self.F
                self.greedy_add()
                self.greedy_delete()
                if before - self.F < 0.5:
                    break
            if self.F < best[0] - 1e-6:
                best = (self.F, self.mask.copy())
        self.reset(best[1])
        if self.prm.get('spurs', 0):
            self.add_spur_nodes()
            best = (self.F, self.mask.copy())
            for _ in range(self.prm['rounds']):
                before = self.F
                self.greedy_add()
                self.greedy_delete()
                if before - self.F < 0.5:
                    break
            if self.F < best[0]:
                best = (self.F, self.mask.copy())
            # short LNS with spur nodes available
            for it in range(self.prm.get('lns2', 0)):
                self.reset(best[1])
                present = np.where(self.mask)[0]
                deletable = [ei for ei in present if self.sep_of.get(int(ei), 0.0) == 0]
                k = max(4, int(0.07 * len(deletable)))
                drop = rng.choice(deletable, size=min(k, len(deletable)), replace=False)
                mask = self.mask.copy(); mask[drop] = False
                mask, _ = self.prune_mask(mask)
                self.reset(mask)
                if not np.isfinite(self.Dpk[:, :self.npk]).all():
                    self.reset(mask | self.peak_mst)
                for _ in range(self.prm['rounds']):
                    before = self.F
                    self.greedy_add()
                    self.greedy_delete()
                    if before - self.F < 0.5:
                        break
                if self.F < best[0] - 1e-6:
                    best = (self.F, self.mask.copy())
            self.reset(best[1])
        return (self.length, self.people, self.detour, self.cutoff)

    def add_spur_nodes(self):
        """Append nodes at dense uncovered cells; candidate edges to 4 nearest
        existing nodes. Greedy phases then decide whether to use them."""
        C = self.P[:, :2]
        uncovered = self.cnt == 0
        if not uncovered.any():
            return
        tree = cKDTree(C)
        balls = tree.query_ball_point(C, 1.0)
        score = np.array([self.pop[[b for b in ball if uncovered[b]]].sum()
                          if ball else 0.0 for ball in balls])
        order = np.lexsort((np.arange(len(C)), -score))
        new_pts = []
        pts = list(self.X)
        for idx in order:
            if len(new_pts) >= self.prm['spurs'] or score[idx] <= 0:
                break
            p = C[idx]
            if min(np.hypot(*(np.array(pts) - p).T)) > 1.05:
                new_pts.append(tuple(p)); pts.append(tuple(p))
        if not new_pts:
            return
        new_X = np.array(new_pts)
        base = self.n
        # candidate edges: each spur node to 4 nearest old nodes
        d, idx = cKDTree(self.X).query(new_X, k=4)
        new_edges = []
        for t in range(len(new_X)):
            for j in idx[t]:
                new_edges.append((base + t, int(j)))
        new_edges = np.array(sorted(set(new_edges)))
        self.X = np.vstack([self.X, new_X])
        self.n = len(self.X)
        new_L = np.hypot(*(self.X[new_edges[:, 0]] - self.X[new_edges[:, 1]]).T)
        # coverage for new edges
        A = self.X[new_edges[:, 0]]; B = self.X[new_edges[:, 1]]; AB = B - A
        denom = (AB ** 2).sum(1)
        rows, cols = [], []
        for s0 in range(0, len(C), 800):
            c = C[s0:s0 + 800]
            t = np.einsum('ced,ed->ce', c[:, None, :] - A[None], AB) / denom[None]
            t = np.clip(t, 0, 1)
            proj = A[None] + t[:, :, None] * AB[None]
            dist = np.hypot(*(c[:, None, :] - proj).transpose(2, 0, 1))
            ii, jj = np.where(dist <= 1.0)
            rows.append(ii + s0); cols.append(jj + self.ne)
        self.cov_rows = np.concatenate([self.cov_rows] + rows)
        self.cov_cols = np.concatenate([self.cov_cols] + cols)
        self.e = np.vstack([self.e, new_edges])
        self.L = np.concatenate([self.L, new_L])
        self.mask = np.concatenate([self.mask, np.zeros(len(new_edges), bool)])
        self.peak_mst = np.concatenate([self.peak_mst, np.zeros(len(new_edges), bool)])
        self.mst = np.concatenate([self.mst, np.zeros(len(new_edges), bool)])
        self.ne = len(self.e)
        self.e_list = [(int(a), int(b)) for a, b in self.e]
        self.cov = csr_matrix((np.ones(len(self.cov_rows)),
                               (self.cov_rows, self.cov_cols)),
                              shape=(len(C), self.ne))
        csc = self.cov.tocsc()
        self.edge_cells = [csc.indices[csc.indptr[j]:csc.indptr[j + 1]]
                           for j in range(self.ne)]
        self.refresh()

    def network(self):
        idx = np.where(self.mask)[0]
        used = sorted(set(self.e[idx].ravel().tolist()) | set(range(self.npk)))
        remap = {old: new for new, old in enumerate(used)}
        return {"nodes": [np.clip(self.X[i], -30.4, 30.4).tolist() for i in used],
                "links": [[remap[int(a)], remap[int(b)]] for a, b in self.e[idx]],
                "peaks": [remap[i] for i in range(self.npk)]}


def adaptive_params(people, prm):
    """Set targets/prices from observable city features: share of people in
    dense (>1000/km2) cells, total population, dense area, pop spread.
    Denser/bigger/more spread-out cities tend to have stronger real
    railways (more people near, lower detour, lower cut-off), so targets
    tighten; sparse cities get weaker targets to avoid overspending."""
    P = np.array(people, float)
    pop = P[:, 2].sum(); m = pop / 1e6
    s = float(P[P[:, 2] > 1000, 2].sum() / pop)
    a = int((P[:, 2] > 1000).sum())
    r = np.hypot(P[:, 0], P[:, 1]); o = np.argsort(r)
    cum = np.cumsum(P[o, 2]) / pop
    r50 = float(r[o][np.searchsorted(cum, 0.5)])
    z = 2.2 * (s - 0.72) + 0.55 * np.log2(max(m, 0.5) / 3.5) + 0.5 * np.log2(max(a, 50) / 900)
    p_t = float(np.clip(0.34 + 0.46 * s + 0.015 * np.log2(max(m, 0.5) / 3), 0.62, 0.78))
    if s >= 0.72:
        p_t = max(p_t, 0.71)
    d_t = float(np.clip(1.42 - 0.07 * z, 1.31, 1.45))
    c_t = float(np.clip(0.13 * np.exp(-0.85 * z) * np.clip((11 / max(r50, 3)) ** 1.5, 0.55, 1.6),
                        0.04, 0.22))
    if a >= 1100 and r50 >= 11.5:
        c_t = min(c_t, 0.045)
    prm = dict(prm)
    prm.update(p_target=p_t, d_target=d_t, c_target=c_t,
               A=90 + 90 * float(np.clip(z, 0, 1.5)),
               B=45 + 45 * float(np.clip(z, 0, 1.5)),
               C=45 + 45 * float(np.clip(z, 0, 1.5)))
    return prm


def solve(people, peaks, prm=None):
    prm = dict(prm or PARAMS)
    if prm.get('adaptive'):
        prm = adaptive_params(people, prm)
    s = Solver(people, peaks, prm)
    metrics = s.solve()
    return s.network(), metrics


def fallback_network(peaks):
    P = np.array(peaks, float)
    M = minimum_spanning_tree(cdist(P, P)).tocoo()
    return {"nodes": P.tolist(),
            "links": [[int(a), int(b)] for a, b in zip(M.row, M.col)],
            "peaks": list(range(len(P)))}


if __name__ == "__main__":
    city = json.load(open(sys.argv[1]))
    try:
        net, _ = solve(city["people"], city["peaks"])
    except Exception:
        net = fallback_network(city["peaks"])
    json.dump(net, open(sys.argv[2], "w"))
