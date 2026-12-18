import numpy as np
from scipy.special import expit


class LMNet:

    def __init__(self, d, h=10, seed=42):
        self.d = d
        self.h = h
        r = np.random.default_rng(seed)
        self.theta = np.r_[
            r.uniform(-1 / np.sqrt(d), 1 / np.sqrt(d), d * h),
            np.zeros(h),
            r.uniform(-1 / np.sqrt(h), 1 / np.sqrt(h), h),
            0.0,
        ]

    def unpack(self, t):
        n = self.d * self.h
        return (
            t[:n].reshape(self.d, self.h),
            t[n : n + self.h],
            t[n + self.h : -1],
            t[-1],
        )

    def forward(self, x, t=None, jac=False):
        t = self.theta if t is None else t
        w, b, v, c = self.unpack(t)
        z = np.tanh(x @ w + b)
        p = expit(z @ v + c)
        if not jac:
            return p
        dp = p * (1 - p)
        g = dp[:, None] * (1 - z * z) * v
        J = np.c_[
            (x[:, :, None] * g[:, None, :]).reshape(len(x), -1), g, z * dp[:, None], dp
        ]
        return (p, J)

    def fit(self, x, y, vx, vy, epochs=100, patience=5):
        mu = 0.01
        best = np.inf
        stale = 0
        history = []
        n = len(y)
        for ep in range(1, epochs + 1):
            p, J = self.forward(x, jac=True)
            res = p - y
            loss = np.mean(res**2)
            A = J.T @ J / n
            g = J.T @ res / n
            accepted = False
            for attempt in range(12):
                step = np.linalg.solve(A + mu * np.eye(len(self.theta)), g)
                candidate = self.theta - step
                newloss = np.mean((self.forward(x, candidate) - y) ** 2)
                if np.isfinite(newloss) and newloss < loss:
                    self.theta = candidate
                    mu = max(mu / 10, 1e-12)
                    accepted = True
                    break
                mu = min(mu * 10, 1000000000000.0)
            vl = np.mean((self.forward(vx) - vy) ** 2)
            history.append(
                dict(
                    epoch=ep,
                    train_mse=float(np.mean((self.forward(x) - y) ** 2)),
                    validation_mse=float(vl),
                    mu=mu,
                    accepted=accepted,
                )
            )
            if vl < best - 1e-08:
                best = vl
                weights = self.theta.copy()
                bestep = ep
                stale = 0
            else:
                stale += 1
            if stale >= patience:
                break
        self.theta = weights
        self.history = history
        self.best_epoch = bestep
        return self


def consensus(p):
    return np.eye(p.shape[2])[p.argmax(2)].sum(1).max(1) / p.shape[1]


def neighbours(q, b, qkeys, bkeys, k, chunk=128):
    out = []
    for start in range(0, len(q), chunk):
        z = q[start : start + chunk]
        dist = np.maximum(
            (z * z).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2 * z @ b.T, 0
        )
        dist[qkeys[start : start + chunk, None] == bkeys[None, :]] = np.inf
        ix = np.argsort(dist, axis=1, kind="stable")[:, :k]
        assert np.isfinite(np.take_along_axis(dist, ix, 1)).all()
        out.append(ix)
    return np.concatenate(out)


def metafeatures(qp, bp, labels, ix, opix):
    correct = (bp.argmax(2) == labels[:, None]).astype(float)
    true = bp[
        np.arange(len(bp))[:, None], np.arange(bp.shape[1])[None, :], labels[:, None]
    ]
    f1 = correct[ix].transpose(0, 2, 1)
    f2 = true[ix].transpose(0, 2, 1)
    f3 = f1.mean(2, keepdims=True)
    f4 = correct[opix].transpose(0, 2, 1)
    f5 = qp.max(2)[:, :, None]
    return np.concatenate([f1, f2, f3, f4, f5], 2).astype(np.float64)


def extract(qx, qp, bx, bp, labels, qkeys, bkeys, k=7, kp=5):
    ix = neighbours(qx, bx, qkeys, bkeys, k)
    opix = neighbours(
        qp.argmax(2).astype(float), bp.argmax(2).astype(float), qkeys, bkeys, kp
    )
    return (metafeatures(qp, bp, labels, ix, opix), ix, opix)


def selected_distribution(prob, competence):
    selected = competence > 0.5
    selected[~selected.any(1)] = True
    n = selected.sum(1)
    votes = (np.eye(prob.shape[2])[prob.argmax(2)] * selected[:, :, None]).sum(1) / n[
        :, None
    ]
    posterior = (prob * selected[:, :, None]).sum(1) / n[:, None]
    return (votes, posterior)


def majority(p, r):
    v = []
    post = []
    for f in range(len(p)):
        a, b = selected_distribution(p[f], r[f])
        v.append(a)
        post.append(b)
    votes = np.mean(v, 0)
    support = np.mean(post, 0)
    ties = np.isclose(votes, votes.max(1, keepdims=True), atol=1e-12, rtol=0)
    pred = np.where(ties, support, -np.inf).argmax(1)
    return pred


class ReferenceBank:
    """Deployment form: cache bank-side profiles, norms, correctness and true probabilities."""

    def __init__(self, x, p, labels, keys):
        self.x = np.ascontiguousarray(x)
        self.p = np.ascontiguousarray(p)
        self.labels = np.asarray(labels)
        self.keys = np.asarray(keys)
        self.profile = p.argmax(2).astype(float)
        self.xnorm = (self.x * self.x).sum(1)
        self.onorm = (self.profile * self.profile).sum(1)
        self.correct = (p.argmax(2) == labels[:, None]).astype(float)
        self.true = p[
            np.arange(len(p))[:, None], np.arange(p.shape[1])[None, :], labels[:, None]
        ]

    def _nearest(self, q, b, norm, qkeys, k):
        dist = np.maximum((q * q).sum(1)[:, None] + norm[None, :] - 2 * q @ b.T, 0)
        dist[qkeys[:, None] == self.keys[None, :]] = np.inf
        cut = np.partition(dist, k - 1, axis=1)[:, k - 1]
        chosen = []
        for row, limit in zip(dist, cut):
            closer = np.flatnonzero(row < limit)
            ties = np.flatnonzero(row == limit)[: k - len(closer)]
            candidate = np.r_[closer, ties]
            chosen.append(candidate[np.lexsort((candidate, row[candidate]))])
        ix = np.asarray(chosen)
        assert np.isfinite(np.take_along_axis(dist, ix, 1)).all()
        return ix

    def features(self, x, p, keys):
        ix = self._nearest(x, self.x, self.xnorm, keys, 7)
        oi = self._nearest(p.argmax(2).astype(float), self.profile, self.onorm, keys, 5)
        a = self.correct[ix].transpose(0, 2, 1)
        b = self.true[ix].transpose(0, 2, 1)
        return np.concatenate(
            [
                a,
                b,
                a.mean(2, keepdims=True),
                self.correct[oi].transpose(0, 2, 1),
                p.max(2)[:, :, None],
            ],
            2,
        )
