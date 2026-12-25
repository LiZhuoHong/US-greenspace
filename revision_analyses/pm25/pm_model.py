"""Bayesian spatial regression of the manuscript (Eq. 10), re-implemented so that it can be fitted many times.

Model (as in the submitted R/brms script fit_city_bayes.R):
    y_i = a + sum_g b_g z_ig + f(row_i, col_i) + e_i,   e_i ~ N(0, sigma^2)
    f   = Hilbert-space approximate Gaussian process with squared-exponential kernel (brms: gp(row, col, k = k, c = 1.25)),
          coordinates divided by the largest distance between cells and centred, L = 1.25, k x k sine basis functions
    z   = predictors standardised to unit s.d.
    priors: a ~ N(mean(y), 3 sd(y)); b ~ N(0, sd(y)); sdgp, sigma ~ half-t(3, 0, max(2.5, mad(y))); lscale ~ inverse-gamma with 1% of
            its mass below the smallest and 1% above the largest distance (the brms default)
Because the likelihood and the priors of a, b and the basis weights are Gaussian, these are integrated out analytically; the three
hyperparameters (lscale, sdgp, sigma) are sampled by adaptive Metropolis (8 chains), and coefficients are then drawn from their exact
conditional posterior. Agreement with the submitted NUTS results is checked in 06_replicate.py.
"""
import numpy as np
from scipy import optimize, stats
from scipy.linalg import cho_factor, cho_solve

def hsgp_basis(coords, k, c=1.25):
    X = np.asarray(coords, float); d2 = ((X[:, None, :] - X[None, :, :]) ** 2).sum(-1) if len(X) <= 3000 else None
    if d2 is not None: dmax = np.sqrt(d2.max()); dmin = np.sqrt(d2[d2 > 0].min())
    else:
        from scipy.spatial import ConvexHull, distance
        h = X[ConvexHull(X).vertices]; dmax = distance.pdist(h).max(); dmin = 1.0
    Xs = X / dmax; Xs = Xs - Xs.mean(0); L = c * max(1.0, (Xs.max(0) - Xs.min(0)).max())
    ms = np.array([(i, j) for j in range(1, k + 1) for i in range(1, k + 1)], float)
    Phi = np.prod(np.sqrt(1 / L) * np.sin(ms[None, :, :] * np.pi * (Xs[:, None, :] + L) / (2 * L)), axis=2)
    lam = ((ms * np.pi / (2 * L)) ** 2).sum(1)
    return Phi, lam, dmax, dmin / dmax

def lscale_prior(lb, ub=1.0):
    def f(x):
        a, b = np.exp(x); return [stats.invgamma.logcdf(lb, a, scale=b) - np.log(0.01), stats.invgamma.logsf(ub, a, scale=b) - np.log(0.01)]
    best = None
    for x0 in ([0.5, -1.0], [1.0, 0.0], [2.0, -1.0], [0.0, -2.0], [1.5, -2.0]):
        s = optimize.root(f, x0, method='lm')
        if best is None or np.abs(s.fun).sum() < np.abs(best.fun).sum(): best = s
    return np.exp(best.x)

class Model:
    def __init__(self, y, Z, coords=None, k=None, standardize=True, seed=1):
        self.y = np.asarray(y, float); n = len(self.y); self.n = n
        Z = np.asarray(Z, float).reshape(n, -1); self.zsd = Z.std(0, ddof=1) if Z.shape[1] else np.ones(0)
        self.Z = (Z - Z.mean(0)) / self.zsd if (standardize and Z.shape[1]) else Z - (Z.mean(0) if Z.shape[1] else 0); self.p = Z.shape[1]
        self.ym, self.ysd = self.y.mean(), self.y.std(ddof=1); self.r = self.y - self.ym
        self.s_t = round(max(2.5, stats.median_abs_deviation(self.y, scale='normal')), 1)
        self.gp = coords is not None
        if self.gp:
            self.k = k if k else max(4, min(15, int(np.floor(np.sqrt(n) / 2)))); self.Phi, self.lam, self.dmax, lb = hsgp_basis(coords, self.k); self.m = self.Phi.shape[1]
            self.lsa, self.lsb = lscale_prior(lb)
        else: self.Phi = np.zeros((n, 0)); self.m = 0; self.lam = np.zeros(0)
        self.A = np.column_stack([np.ones(n), self.Z, self.Phi]); self.q = self.A.shape[1]
        self.AtA = self.A.T @ self.A; self.Atr = self.A.T @ self.r; self.rtr = self.r @ self.r; self.rng = np.random.default_rng(seed)

    def prior_var(self, th):          # th: (..., 3) = log lscale, log sdgp, log sigma  -> prior variances of [a, b, basis weights]
        th = np.atleast_2d(th); S = np.empty((len(th), self.q)); S[:, 0] = (3 * self.ysd) ** 2; S[:, 1:1 + self.p] = self.ysd ** 2
        if self.gp:
            l, a = np.exp(th[:, 0]), np.exp(th[:, 1]); S[:, 1 + self.p:] = (a ** 2 * 2 * np.pi * l ** 2)[:, None] * np.exp(-0.5 * l[:, None] ** 2 * self.lam[None, :])
        return np.maximum(S, 1e-300)

    def logpost(self, th):
        th = np.atleast_2d(th); S = self.prior_var(th); s2 = np.exp(2 * th[:, 2]); n = self.n; out = np.full(len(th), -np.inf)
        M = self.AtA[None] / s2[:, None, None]; idx = np.arange(self.q); M[:, idx, idx] += 1 / S
        for i in range(len(th)):
            try: c = cho_factor(M[i], lower=True, check_finite=False)
            except Exception: continue
            x = cho_solve(c, self.Atr, check_finite=False); quad = self.rtr / s2[i] - (self.Atr @ x) / s2[i] ** 2
            out[i] = -0.5 * (n * np.log(2 * np.pi) + n * np.log(s2[i]) + np.log(S[i]).sum() + 2 * np.log(np.diag(c[0])).sum() + quad)
        ht = lambda logx: -2.0 * np.log1p(np.exp(2 * logx) / (3 * self.s_t ** 2)) + logx          # half-Student-t(3, 0, s_t) on the log scale, up to a constant
        lp = ht(th[:, 2])
        if self.gp: lp = lp + (-self.lsa * th[:, 0] - self.lsb / np.exp(th[:, 0])) + ht(th[:, 1])     # inverse-gamma on lscale (log scale, constant dropped)
        else: lp = lp - 0.5 * th[:, 0] ** 2 - 0.5 * th[:, 1] ** 2                                    # unused dimensions: standard normal
        return out + lp

    def map(self, starts=None):
        if starts is None:
            starts = [[np.log(l), np.log(self.ysd * a), np.log(self.ysd * s)] for l, a, s in ((0.05, 0.5, 0.3), (0.2, 1.0, 0.3), (0.5, 1.0, 0.6), (0.1, 0.3, 0.7))] if self.gp else [[0, 0, np.log(self.ysd * s)] for s in (0.3, 0.9)]
        best = None
        for x0 in starts:
            s = optimize.minimize(lambda x: -self.logpost(x[None])[0], x0, method='Nelder-Mead', options={'xatol': 1e-3, 'fatol': 1e-5, 'maxiter': 600})
            if best is None or s.fun < best.fun: best = s
        return best.x

    def sample(self, n_chain=8, n_adapt=1200, n_keep=2500):
        x0 = self.map(); d = 3; cov = np.eye(d) * 0.05 ** 2; X = x0[None] + self.rng.normal(0, 0.05, (n_chain, d)); lp = self.logpost(X); keep = []; hist = []; sc = 2.38 ** 2 / d
        for it in range(n_adapt + n_keep):
            Lp = np.linalg.cholesky(cov * sc + 1e-10 * np.eye(d)); prop = X + self.rng.normal(size=(n_chain, d)) @ Lp.T * (3.0 if it % 20 == 0 else 1.0)
            lpp = self.logpost(prop); acc = np.log(self.rng.uniform(size=n_chain)) < lpp - lp; X = np.where(acc[:, None], prop, X); lp = np.where(acc, lpp, lp)
            if it < n_adapt:
                hist.append(X.copy())
                if it >= 200 and it % 100 == 0:
                    H = np.concatenate(hist[len(hist) // 2:]); cov = np.cov(H.T) + 1e-8 * np.eye(d)
            else: keep.append(X.copy())
        T = np.array(keep); self.theta = T                                       # (n_keep, n_chain, 3)
        W = T.var(0, ddof=1).mean(0); Bv = T.mean(0).var(0, ddof=1) * T.shape[0]; self.rhat = np.sqrt(((T.shape[0] - 1) / T.shape[0] * W + Bv / T.shape[0]) / W)
        return self

    def coef_draws(self, n_draw=4000):
        T = self.theta.reshape(-1, 3); T = T[self.rng.choice(len(T), n_draw, replace=len(T) < n_draw)]; S = self.prior_var(T); s2 = np.exp(2 * T[:, 2]); out = np.empty((n_draw, self.q)); idx = np.arange(self.q)
        for st in range(0, n_draw, 256):
            sl = slice(st, st + 256); M = self.AtA[None] / s2[sl, None, None]; M[:, idx, idx] += 1 / S[sl]; Lc = np.linalg.cholesky(M)
            mean = np.linalg.solve(M, (self.Atr[None] / s2[sl, None])[..., None])[..., 0]
            out[sl] = mean + np.linalg.solve(np.swapaxes(Lc, 1, 2), self.rng.normal(size=(len(mean), self.q))[..., None])[..., 0]
        self.theta_d = T; self.coef = out; return self

    def summary(self):
        """variance of the fitted components over the cells, per draw, and R2 statistics"""
        c = self.coef; fx = c[:, 1:1 + self.p] @ self.Z.T; fg = c[:, 1 + self.p:] @ self.Phi.T if self.gp else np.zeros_like(fx); res = self.r[None] - c[:, :1] - fx - fg
        v = lambda a: a.var(1, ddof=1); vy = self.y.var(ddof=1); fit = fx + fg
        o = dict(n=self.n, k=getattr(self, 'k', 0), var_y=vy, var_fixed=np.median(v(fx)), var_gp=np.median(v(fg)), var_resid=np.median(v(res)), cov_fixed_gp=np.median(((fx - fx.mean(1, keepdims=True)) * (fg - fg.mean(1, keepdims=True))).sum(1) / (self.n - 1)),
                 r2_bayes=np.median(v(fit) / (v(fit) + v(res))), r2=np.median(1 - v(res) / vy), sigma=np.median(np.exp(self.theta_d[:, 2])), sigma_lo=np.quantile(np.exp(self.theta_d[:, 2]), .025), sigma_hi=np.quantile(np.exp(self.theta_d[:, 2]), .975), rhat=float(self.rhat.max()))
        if self.gp:
            for nm, j, f in (('sdgp', 1, 1.0), ('lscale_cells', 0, self.dmax)):
                x = np.exp(self.theta_d[:, j]) * f; o[nm], o[nm + '_lo'], o[nm + '_hi'] = np.median(x), np.quantile(x, .025), np.quantile(x, .975)
        return o

    def loo(self, n_draw=60):
        """exact leave-one-out predictive means, coefficients integrated out, averaged over hyperparameter draws"""
        T = self.theta_d[:n_draw]; S = self.prior_var(T); pred = np.zeros(self.n); idx = np.arange(self.q)
        for i in range(len(T)):
            s2 = np.exp(2 * T[i, 2]); M = self.AtA / s2; M[idx, idx] += 1 / S[i]; Mi = np.linalg.inv(M); AM = self.A @ Mi
            vr = self.r / s2 - AM @ self.Atr / s2 ** 2; dg = 1 / s2 - (AM * self.A).sum(1) / s2 ** 2; pred += self.r - vr / dg
        pred /= len(T); return 1 - ((self.r - pred) ** 2).sum() / (self.r ** 2).sum(), pred + self.ym

def block_cv(y, Z, coords, k=None, folds=5, seed=0, gp=True, start=None):
    """spatial block cross-validation: cells grouped into contiguous blocks by k-means of the coordinates; hyperparameters at their
    posterior mode in each training set; returns out-of-block predictions"""
    from sklearn.cluster import KMeans
    y = np.asarray(y, float); Z = np.asarray(Z, float).reshape(len(y), -1); coords = np.asarray(coords, float); nb = min(max(folds, len(y) // 12), 25)
    lab = KMeans(nb, n_init=5, random_state=seed).fit(coords).labels_; rng = np.random.default_rng(seed); perm = rng.permutation(nb); fold = perm[lab] % folds; pred = np.full(len(y), np.nan)
    full = Model(y, Z, coords if gp else None, k)
    for f in range(folds):
        tr = fold != f
        if tr.sum() < 20 or (~tr).sum() == 0: continue
        m = Model.__new__(Model); m.__dict__.update({a: getattr(full, a) for a in ('p', 'gp', 'lam', 'm', 'q', 'rng') if hasattr(full, a)})
        for a in ('k', 'dmax', 'lsa', 'lsb'):
            if hasattr(full, a): setattr(m, a, getattr(full, a))
        m.y = y[tr]; m.n = int(tr.sum()); m.ym, m.ysd = m.y.mean(), m.y.std(ddof=1); m.r = m.y - m.ym; m.s_t = round(max(2.5, stats.median_abs_deviation(m.y, scale='normal')), 1)
        m.A = full.A[tr]; m.Z = full.Z[tr]; m.Phi = full.Phi[tr]; m.AtA = m.A.T @ m.A; m.Atr = m.A.T @ m.r; m.rtr = m.r @ m.r
        th = m.map(starts=[list(start)] if start is not None else None)
        S = m.prior_var(th)[0]; s2 = np.exp(2 * th[2]); M = m.AtA / s2; M[np.arange(m.q), np.arange(m.q)] += 1 / S; coef = np.linalg.solve(M, m.Atr / s2); pred[~tr] = m.ym + full.A[~tr] @ coef
    return pred, fold
