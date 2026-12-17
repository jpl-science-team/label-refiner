"""Recovery-Aware Procedural Learning, part 1+2: the repair-effectiveness model

    p_theta(x, a) = P( Q(y_a, y*) >= tau | x, a ),   a in A (executable repair procedures)

Q = exact polygon rotated IoU (Shapely), tau = pre-registered quality threshold (0.70).
One L2-regularized logistic model per procedure over the diagnosis descriptor vector x, plus a
prior pseudo-count so p_theta starts at the procedure's prior success rate (policy_v0).

Supervision:
  * FULL-VECTOR (manual correction / simulated oracle reference y*): every one of the K generated
    candidates is scored against y*, giving r_i = [Q(y_i1,y*),...,Q(y_iK,y*)] -> K labelled examples.
  * PARTIAL (approve / keep / reject of the single shown candidate): one labelled example for the shown
    procedure only (approve -> 1, reject/keep-original -> 0 for the shown repair).
Each fit produces an immutable, versioned JSON (policy_v0, policy_v1, ...) that can be rolled back.
"""
import json
from pathlib import Path
import numpy as np

class RepairEffectivenessModel:
    def __init__(self, actions, n_features, tau=0.70, l2=1.0, prior_p=None, prior_strength=2.0, version="policy_v0"):
        self.actions = list(actions)
        self.n_features = n_features
        self.tau, self.l2 = tau, l2
        self.prior_p = dict(prior_p or {a: 0.5 for a in self.actions})
        self.prior_strength = prior_strength
        self.W = {a: np.zeros(n_features + 1) for a in self.actions}
        for a in self.actions:
            p = np.clip(self.prior_p.get(a, 0.5), 0.02, 0.98)
            self.W[a][-1] = np.log(p / (1 - p))
        self.X = {a: [] for a in self.actions}
        self.y = {a: [] for a in self.actions}
        self.version = version
        self.history = []

    # ---- data -------------------------------------------------------------------------------
    def add_full_vector(self, x, outcome_vector):
        """outcome_vector: {action: Q(y_a, y*)} for ALL generated candidates."""
        for a, q in outcome_vector.items():
            if a in self.X:
                self.X[a].append(np.asarray(x, float)); self.y[a].append(1.0 if q >= self.tau else 0.0)

    def add_partial(self, x, action, success):
        if action in self.X:
            self.X[action].append(np.asarray(x, float)); self.y[action].append(1.0 if success else 0.0)

    def n_examples(self):
        return sum(len(v) for v in self.y.values())

    # ---- model ------------------------------------------------------------------------------
    @staticmethod
    def _sig(z):
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))

    def fit(self, iters=200):
        for a in self.actions:
            if not self.y[a]:
                continue
            X = np.hstack([np.array(self.X[a]), np.ones((len(self.y[a]), 1))])
            y = np.array(self.y[a])
            # prior pseudo-observations at x = 0 encode the prior success rate (bias-only)
            p0 = float(np.clip(self.prior_p.get(a, 0.5), 0.02, 0.98))
            Xp = np.zeros((2, X.shape[1])); Xp[:, -1] = 1
            yp = np.array([1.0, 0.0]); wp = np.array([p0, 1 - p0]) * self.prior_strength
            Xa = np.vstack([X, Xp]); ya = np.concatenate([y, yp]); wa = np.concatenate([np.ones(len(y)), wp])
            w = self.W[a].copy()
            reg = np.full(X.shape[1], self.l2); reg[-1] = 1e-3
            for _ in range(iters):  # Newton / IRLS
                p = self._sig(Xa @ w)
                g = Xa.T @ (wa * (p - ya)) + reg * w
                H = (Xa * (wa * p * (1 - p))[:, None]).T @ Xa + np.diag(reg)
                step = np.linalg.solve(H, g)
                w -= step
                if np.abs(step).max() < 1e-6:
                    break
            self.W[a] = w

    def predict(self, x, action):
        return float(self._sig(np.append(np.asarray(x, float), 1.0) @ self.W[action]))

    def predict_all(self, x):
        return {a: self.predict(x, a) for a in self.actions}

    def ranking(self, x, exclude=()):
        p = self.predict_all(x)
        return sorted([a for a in self.actions if a not in exclude], key=lambda a: -p[a]), p

    # ---- versioning -------------------------------------------------------------------------
    def to_dict(self):
        return {"version": self.version, "tau": self.tau, "l2": self.l2, "actions": self.actions,
                "n_features": self.n_features, "prior_p": self.prior_p, "prior_strength": self.prior_strength,
                "W": {a: self.W[a].tolist() for a in self.actions},
                "n_examples": {a: len(self.y[a]) for a in self.actions},
                "positives": {a: int(sum(self.y[a])) for a in self.actions}}

    def save(self, directory):
        d = Path(directory); d.mkdir(parents=True, exist_ok=True)
        p = d / f"{self.version}.json"
        if p.exists():
            raise FileExistsError(f"{p} exists: policy versions are immutable")
        p.write_text(json.dumps(self.to_dict(), indent=1))
        return p

    @classmethod
    def load(cls, path):
        d = json.loads(Path(path).read_text())
        m = cls(d["actions"], d["n_features"], d["tau"], d["l2"], d["prior_p"], d["prior_strength"], d["version"])
        m.W = {a: np.array(v) for a, v in d["W"].items()}
        return m

def next_version(v):
    return f"policy_v{int(v.split('_v')[1]) + 1}"
