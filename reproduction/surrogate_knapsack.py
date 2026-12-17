"""Decision-focused learning through a LEARNED solver surrogate (method 'surrogate').

Idea
----
The knapsack solution map  c -> x*(c)  is piecewise constant, so its true gradient is zero almost
everywhere (that is why SPO+ uses a hand-made subgradient). Here we instead
  1. learn a smooth approximation  g_phi(c) ~ x*(c)  with a neural network, trained on pairs
     (c, x*(c)) produced by the exact solver (supervised, binary cross-entropy);
  2. FREEZE phi and train the price predictor  c_hat = f_theta(features)  by minimising the
     surrogate decision loss  L(theta) = - c_true . g_phi(f_theta(features))   (knapsack = maximisation,
     so this is the regret up to a constant), back-propagating through g_phi w.r.t. its INPUT only.
The solver is called only to label the surrogate's training data (and to evaluate), never inside the
predictor's training loop.

Which costs to train g_phi on matters: g_phi must be accurate where f_theta will actually predict.
The pool mixes (a) the true training costs, (b) true costs + Gaussian noise, (c) predictions of
linear models around the least-squares fit and of randomly initialised linear models (the
predictor is linear, so this covers the region its predictions live in), (d) convex combinations
of least-squares predictions and true costs.  Optionally (refresh_every > 0) the current
predictions are added to the pool during training and g_phi is fine-tuned on them.

Gradient diagnostics (to test the hypothesis "a learned surrogate gives a good gradient")
-----------------------------------------------------------------------------------------
Once per epoch, on a fixed set of training days, the gradient of the surrogate loss w.r.t. c_hat is
compared with
  * the gradient of the PERTURBED (Gaussian-smoothed) regret  E_z[ -c . x*(c_hat + s z) ]  estimated by
    Monte-Carlo with the exact solver (Berthet et al. 2020) - used as the reference "true" gradient,
  * the SPO+ subgradient  x*(2 c_hat - c) - x*(c)  and the MSE gradient  2 (c_hat - c)  as baselines.
Cosine similarities are logged per instance (cost space) and for the summed parameter gradient
(theta space, the direction the optimiser actually follows).
"""
import random
import time

import numpy as np
import pandas as pd
import torch
from sklearn import preprocessing
from torch import nn

from fast_knapsack import _evaluate, _Split, knapsack_exact


# ----------------------------------------------------------------------------- surrogate network
class SurrogateNet(nn.Module):
    """MLP  c (n) -> logits (n);  x_hat = sigmoid(logits / temperature).
    The input is divided by its mean absolute value: x*(c) is invariant to positive scaling of c."""

    def __init__(self, n, hidden=256, depth=3):
        super().__init__()
        layers, d = [], n
        for _ in range(depth - 1):
            layers += [nn.Linear(d, hidden), nn.ReLU()]
            d = hidden
        layers.append(nn.Linear(d, n))
        self.net = nn.Sequential(*layers)

    def logits(self, c):
        return self.net(c / (c.abs().mean(dim=-1, keepdim=True) + 1e-6))

    def forward(self, c, temperature=1.0):
        return torch.sigmoid(self.logits(c) / temperature)


def cost_pool(A, Y, n_items, rng, size):
    """Costs to label with the exact solver. A: (days*n, p) design matrix incl. bias, Y: (days, n)."""
    D, n = Y.shape
    sd = Y.std()
    theta_ls = np.linalg.lstsq(A, Y.ravel(), rcond=None)[0]
    P_ls = (A @ theta_ls).reshape(D, n)
    parts = [Y, P_ls]
    k = max(1, size // 8 // D)  # copies per family
    for _ in range(k):
        s = rng.choice([0.05, 0.1, 0.3, 1.0])
        parts.append(Y + s * sd * rng.standard_normal(Y.shape))                       # (b) noisy truth
        lam = rng.uniform(0, 1, size=(D, 1))
        parts.append(lam * Y + (1 - lam) * P_ls + 0.1 * sd * rng.standard_normal(Y.shape))  # (d) mix
        th = theta_ls + rng.choice([0.1, 0.3, 1.0]) * np.abs(theta_ls).mean() * rng.standard_normal(theta_ls.shape)
        parts.append((A @ th).reshape(D, n))                                            # (c) near LS
        bound = 1 / np.sqrt(A.shape[1] - 1)                                             # nn.Linear init range
        th = rng.uniform(-bound, bound, size=theta_ls.shape)
        parts.append((A @ th).reshape(D, n))                                            # (c) random init
    C = np.concatenate(parts)
    return C[rng.permutation(len(C))[:size]]


def train_surrogate(net, Cs, Xs, epochs, lr=1e-3, batch=512, Cv=None, Xv=None, log=None):
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    bce = nn.BCEWithLogitsLoss()
    Ct, Xt = torch.from_numpy(Cs).float(), torch.from_numpy(Xs).float()
    net.train()
    for ep in range(epochs):
        perm = torch.randperm(len(Ct))
        for i in range(0, len(Ct), batch):
            b = perm[i:i + batch]
            loss = bce(net.logits(Ct[b]), Xt[b])
            opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    if Cv is None:
        return {}
    with torch.no_grad():
        P = net(torch.from_numpy(Cv).float()).numpy()
    return {"surr_bit_acc": float(np.mean((P > 0.5) == (Xv > 0.5))),
            "surr_exact_match": float(np.mean(np.all((P > 0.5) == (Xv > 0.5), axis=1))),
            "surr_mae": float(np.mean(np.abs(P - Xv)))}


# ----------------------------------------------------------------------------- diagnostics
def _cos(a, b):
    na, nb = np.linalg.norm(a, axis=-1), np.linalg.norm(b, axis=-1)
    return np.where((na > 0) & (nb > 0), np.sum(a * b, axis=-1) / np.maximum(na * nb, 1e-300), np.nan)


def perturbed_grad(Ch, Ct, w, C, rng, samples=100, rel_sigma=0.2):
    """Monte-Carlo gradient of E_z[-c . x*(c_hat + s z)] w.r.t. c_hat (antithetic pairs). (B, n)."""
    B, n = Ch.shape
    s = rel_sigma * Ch.std(axis=1, keepdims=True) + 1e-9
    Z = rng.standard_normal((B, samples, n))
    Xp = knapsack_exact((Ch[:, None, :] + s[:, None] * Z).reshape(-1, n), w, C).reshape(B, samples, n)
    Xm = knapsack_exact((Ch[:, None, :] - s[:, None] * Z).reshape(-1, n), w, C).reshape(B, samples, n)
    fp = -np.einsum("bn,bsn->bs", Ct, Xp)
    fm = -np.einsum("bn,bsn->bs", Ct, Xm)
    return np.einsum("bs,bsn->bn", (fp - fm) / 2, Z) / (samples * s)


# ----------------------------------------------------------------------------- learner
class SurrogateKnapsackLearner:
    """Same protocol as fast_knapsack.FastKnapsackLearner('spo'): linear model, one SGD step per day,
    evaluation (exact oracle, median regret) every `eval_every` days."""

    def __init__(self, capacity, weights, epochs, lr=0.01, optimizer="Adam", n_items=48, eval_every=20,
                 pool_size=60000, surr_epochs=40, surr_hidden=256, surr_depth=3, temperature=1.0,
                 mse_weight=0.0, refresh_every=0, diag=True, diag_days=64, diag_samples=100, seed=0):
        self.C, self.w = int(capacity), np.asarray(weights).ravel()
        self.epochs, self.lr, self.optimizer = epochs, lr, optimizer
        self.n_items, self.eval_every = n_items, eval_every
        self.pool_size, self.surr_epochs = pool_size, surr_epochs
        self.surr_hidden, self.surr_depth, self.temperature = surr_hidden, surr_depth, temperature
        self.mse_weight, self.refresh_every = mse_weight, refresh_every
        self.diag, self.diag_days, self.diag_samples = diag, diag_days, diag_samples
        self.rng = np.random.default_rng(seed)
        self.time = 0.0       # solver time (as in the other methods)
        self.surr_time = 0.0  # data generation + surrogate training (wall clock)

    def _solve(self, V):
        t = time.perf_counter()
        X = knapsack_exact(V, self.w, self.C)
        self.time += time.perf_counter() - t
        return X

    def fit(self, X_tr, y_tr, X_val, y_val, X_te, y_te):
        n = self.n_items
        scaler = preprocessing.StandardScaler().fit(X_tr[:, 1:])
        tr, va, te = _Split(X_tr, y_tr, scaler, n), _Split(X_val, y_val, scaler, n), _Split(X_te, y_te, scaler, n)
        import sgd_learner  # true solutions with the authors' Gurobi oracle (same regret as the other methods)
        W2 = self.w[None, :]

        def true_sols(Y):
            return np.array([sgd_learner.get_kn_indicators(v, [self.C], weights=W2, relaxation=False)[0] for v in Y],
                            dtype=np.float64)

        sol_va, sol_te = true_sols(va.Y), true_sols(te.Y)
        Ytr = tr.Y.astype(np.float64)
        sol_tr = self._solve(Ytr)

        # ---- 1. learn the solution map on solver-labelled pairs
        t0 = time.perf_counter()
        A = np.c_[tr.X.numpy().astype(np.float64), np.ones(len(tr.X))]
        Cs = cost_pool(A, Ytr, n, self.rng, self.pool_size)
        Xs = self._solve(Cs)
        nv = max(1, len(Cs) // 10)
        torch_state = torch.random.get_rng_state()
        self.surr = SurrogateNet(n, self.surr_hidden, self.surr_depth)
        surr_stats = train_surrogate(self.surr, Cs[nv:], Xs[nv:], self.surr_epochs, Cv=Cs[:nv], Xv=Xs[:nv])
        # accuracy on the TRUE training costs (the costs the predictor should eventually output)
        with torch.no_grad():
            Pt = self.surr(torch.from_numpy(Ytr).float()).numpy()
        surr_stats["surr_bit_acc_true"] = float(np.mean((Pt > 0.5) == (sol_tr > 0.5)))
        self.surr_time += time.perf_counter() - t0
        self.surr_stats = surr_stats
        print("surrogate:", {k: round(v, 4) for k, v in surr_stats.items()}, f"({self.surr_time:.0f}s)", flush=True)
        for p in self.surr.parameters():  # frozen: gradients flow to the input only
            p.requires_grad_(False)
        torch.random.set_rng_state(torch_state)

        # ---- 2. train the predictor through the frozen surrogate
        model = nn.Linear(tr.X.shape[1], 1)
        opt = getattr(torch.optim, self.optimizer)(model.parameters(), lr=self.lr)
        Yt = torch.from_numpy(Ytr).float()
        days = list(range(Ytr.shape[0]))
        diag_days = self.rng.choice(len(days), size=min(self.diag_days, len(days)), replace=False)
        rows, sub = [], 0

        def log(sub, diag):
            dv = _evaluate(model, va, self.w, self.C, False, sol_va, n)
            dt = _evaluate(model, te, self.w, self.C, False, sol_te, n)
            self.time += dv["runtime"]
            r = {"validation_loss": dv["loss"], "validation_regret_full": dv["regret_full"],
                 "validation_accuracy": dv["accuracy"], "test_loss": dt["loss"],
                 "test_regret_full": dt["regret_full"], "test_accuracy": dt["accuracy"],
                 "subepoch": sub, "time": self.time, "surr_time": self.surr_time}
            if diag:
                r.update(self.diagnostics(model, tr, Ytr, sol_tr, diag_days))
            rows.append(r)

        if self.diag:
            log(0, True)
        for epoch in range(self.epochs):
            random.shuffle(days)
            for cnt, d in enumerate(days, start=1):
                out = model(tr.X[d * n:(d + 1) * n]).T  # (1, n)
                loss = -(self.surr(out, self.temperature) * Yt[d]).sum() / Yt[d].abs().sum()
                if self.mse_weight:
                    loss = loss + self.mse_weight * ((out - Yt[d]) ** 2).mean() / Yt[d].var()
                opt.zero_grad(); loss.backward(); opt.step()
                sub += 1
                if cnt % self.eval_every == 0:
                    log(sub, self.diag and cnt + self.eval_every > len(days))  # diagnostics once per epoch
            if self.refresh_every and (epoch + 1) % self.refresh_every == 0 and epoch + 1 < self.epochs:
                self.refresh(model, tr, Ytr, Cs, Xs)
        df = pd.DataFrame(rows)
        for k, v in self.surr_stats.items():
            df[k] = v
        return df

    def refresh(self, model, tr, Ytr, Cs, Xs):
        """Add the current predictions (and noisy copies) to the pool and fine-tune the surrogate."""
        t0 = time.perf_counter()
        with torch.no_grad():
            P = model(tr.X).numpy().reshape(Ytr.shape).astype(np.float64)
        sd = P.std()
        new = np.concatenate([P] + [P + s * sd * self.rng.standard_normal(P.shape) for s in (0.05, 0.1, 0.3)])
        Xn = self._solve(new)
        keep = self.rng.choice(len(Cs), size=min(len(Cs), 4 * len(new)), replace=False)
        for p in self.surr.parameters():
            p.requires_grad_(True)
        train_surrogate(self.surr, np.concatenate([Cs[keep], new]), np.concatenate([Xs[keep], Xn]), 5)
        for p in self.surr.parameters():
            p.requires_grad_(False)
        self.surr_time += time.perf_counter() - t0

    def diagnostics(self, model, tr, Ytr, sol_tr, idx):
        n = self.n_items
        Xd = torch.cat([tr.X[d * n:(d + 1) * n] for d in idx])            # (B*n, p)
        Ct = Ytr[idx]
        with torch.no_grad():
            Ch = model(Xd).numpy().reshape(len(idx), n).astype(np.float64)
        # surrogate gradient w.r.t. c_hat
        ch = torch.from_numpy(Ch).float().requires_grad_(True)
        (-(self.surr(ch, self.temperature) * torch.from_numpy(Ct).float()).sum()).backward()
        g_surr = ch.grad.numpy().astype(np.float64)
        g_spo = knapsack_exact(2 * Ch - Ct, self.w, self.C) - sol_tr[idx]
        g_mse = 2 * (Ch - Ct)
        g_pert = perturbed_grad(Ch, Ct, self.w, self.C, self.rng, self.diag_samples)
        Ad = Xd.numpy().astype(np.float64)
        Ad = np.c_[Ad, np.ones(len(Ad))]

        def theta(g):  # summed parameter-space gradient over the diagnostic days (bias included)
            return Ad.T @ g.ravel()

        out = {}
        for name, g in [("surr", g_surr), ("spo", g_spo), ("mse", g_mse)]:
            out[f"cos_{name}_pert"] = float(np.nanmean(_cos(g, g_pert)))
            out[f"cos_theta_{name}_pert"] = float(_cos(theta(g), theta(g_pert)))
        # noise floor of the Monte-Carlo reference: agreement of two independent estimates
        g_pert2 = perturbed_grad(Ch, Ct, self.w, self.C, self.rng, self.diag_samples)
        out["cos_pert_pert"] = float(np.nanmean(_cos(g_pert2, g_pert)))
        out["cos_theta_pert_pert"] = float(_cos(theta(g_pert2), theta(g_pert)))
        out["cos_surr_spo"] = float(np.nanmean(_cos(g_surr, g_spo)))
        out["cos_theta_surr_spo"] = float(_cos(theta(g_surr), theta(g_spo)))
        out["regret_train_diag"] = float(np.median(np.sum(Ct * (sol_tr[idx] - knapsack_exact(Ch, self.w, self.C)), axis=1)))
        return out
