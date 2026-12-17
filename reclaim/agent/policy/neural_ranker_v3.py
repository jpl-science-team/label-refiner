"""RECLAIM v3: simplified shared neural ranker (NO auxiliary absolute-quality heads) + feature-matched logistic.

v2 (agent/policy/neural_ranker.py, kept unchanged for reproducibility) had a ranking head plus two auxiliary heads
(predicted IoU, P(IoU >= tau)). In the v2 LOSO screening the variant without them ("neural_no_aux") was not worse
(mean IoU 0.7998 vs 0.7992; frac>=0.7 0.8541 vs 0.8524) and the auxiliary success head was worse calibrated than the
per-procedure logistic model (ECE 0.092 vs 0.041). v3 therefore keeps ONLY the relative-ranking objective:

  full-vector example (complete geometry known):   ListNet( softmax(s), softmax(IoU / T) )
  partial example (binary outcome of ONE shown candidate a, success b):   w_partial * BCE( sigmoid(s_a), b )

The network has a single output (a relative score). It has NO confidence output and is NEVER used for automatic
acceptance: every final annotation in the GUI requires an explicit human decision.

Feature vector per candidate = the v2 layout [d(x,a), d - mean_K(d), procedure one-hot (12), object descriptors]
(experiments/v2/rank_eval_v2.features, use_diag=True) MINUS the frozen V3 exclusions below.
"""
import io, json, hashlib
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from agent.diagnosis.candidate_diagnostics import DIAG_NAMES

AUTO_ACCEPT_ENABLED = False          # hard constant; tests assert it is False and nothing in v3 reads a confidence

# Frozen v3 feature exclusions (point 13: COWC dots != EAGLE exact box centres).
#  * centre-consistency diagnostics: in EAGLE the label point IS the human OBB centre, so these encode reference
#    information that real COWC dots do not carry (v2 exploratory check: removing them did not hurt, 0.8000 vs 0.7992).
#  * descriptors with zero variance in the EAGLE init set (fixed Label Refiner box size / exact centres / no grey or
#    clipped tiles): they cannot be learned from the init data and explode under standardisation on COWC.
V3_EXCLUDED_DIAG = ("center_to_point", "center_to_mask")
V3_EXCLUDED_DESC = ("is_grayscale", "clip_lo_frac", "high_key", "footprint_px", "cand_center_off")
DESC_NAMES = ["is_grayscale", "chroma_mean", "clip_hi_frac", "clip_lo_frac", "high_key", "local_contrast", "dynamic_range",
              "shadow_ratio", "footprint_px", "neighbor_density", "bg_texture", "cand_L_m", "cand_W_m", "cand_aspect",
              "cand_center_off", "cand_plausible", "src_fallback_or_corrected"]
DIAG_KEEP = [k for k, n in enumerate(DIAG_NAMES) if n not in V3_EXCLUDED_DIAG]
DESC_KEEP = [k for k, n in enumerate(DESC_NAMES) if n not in V3_EXCLUDED_DESC]


def features_v3(diag_by_action, x, actions):
    """diag_by_action: {action: {diag_name: value}}, x: 17 object descriptors ->
    [K, diag_kept + centred diag_kept + K one-hot + desc_kept] (v2 feature layout minus V3 exclusions)."""
    K = len(actions)
    Dm = np.array([[float(diag_by_action[a][n]) for n in DIAG_NAMES] for a in actions], float)[:, DIAG_KEEP]
    oh = np.eye(K)
    X = np.tile(np.asarray(x, float)[DESC_KEEP], (K, 1))
    return np.hstack([Dm, Dm - Dm.mean(0, keepdims=True), oh, X])


class _NetV3(nn.Module):
    def __init__(self, n_in, hidden=(64, 32), dropout=0.1):
        super().__init__()
        layers, d = [], n_in
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]; d = h
        self.body = nn.Sequential(*layers)
        self.score = nn.Linear(d, 1)          # the ONLY head: relative ranking score

    def forward(self, x):
        return self.score(self.body(x)).squeeze(-1)


class NeuralRankerV3:
    """Pure relative ranking. Hyper-parameters frozen in manifests/reclaim_v3_freeze.json (= v2 neural_no_aux)."""
    HPARAMS = dict(hidden=(64, 32), dropout=0.1, temp=0.05, epochs=300, lr=1e-3, wd=1e-4, w_partial=1.0)

    def __init__(self, seed=0, version="v3_init", **kw):
        hp = dict(self.HPARAMS); hp.update(kw)
        self.hidden, self.dropout, self.temp = tuple(hp["hidden"]), hp["dropout"], hp["temp"]
        self.epochs, self.lr, self.wd, self.w_partial = hp["epochs"], hp["lr"], hp["wd"], hp["w_partial"]
        self.seed, self.version = seed, version
        self.net, self.mu, self.sd = None, None, None
        self.n_full, self.n_partial = 0, 0

    @property
    def has_quality_head(self):
        return False

    def fit(self, Fs, Ys, partial=None):
        """Fs: [N, K, d] features; Ys: [N, K] candidate IoU vs complete geometry (full-vector examples).
        partial: optional list of (Fk [K, d], shown_index, success) binary examples."""
        torch.manual_seed(self.seed); np.random.seed(self.seed)
        partial = list(partial or [])
        Fs = np.asarray(Fs, np.float32).reshape(-1, *np.asarray(Fs).shape[1:]) if len(Fs) else np.zeros((0, 1, 1), np.float32)
        Ys = np.asarray(Ys, np.float32)
        d = Fs.shape[2] if len(Fs) else np.asarray(partial[0][0]).shape[1]
        rows = [Fs.reshape(-1, d)] if len(Fs) else []
        rows += [np.asarray(p[0], np.float32) for p in partial]
        flat = np.vstack(rows)
        self.mu = flat.mean(0); self.sd = flat.std(0) + 1e-6
        self.n_full, self.n_partial = int(len(Fs)), len(partial)
        self.net = _NetV3(d, self.hidden, self.dropout)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=self.wd)
        if len(Fs):
            N, K, _ = Fs.shape
            X = torch.tensor((Fs - self.mu) / self.sd); target = F.softmax(torch.tensor(Ys) / self.temp, dim=1)
        if partial:
            PX = torch.tensor(np.stack([(np.asarray(p[0], np.float32)[int(p[1])] - self.mu) / self.sd for p in partial]))
            PY = torch.tensor([float(bool(p[2])) for p in partial])
        self.net.train()
        for _ in range(self.epochs):
            loss = torch.zeros(())
            if len(Fs):
                s = self.net(X.reshape(-1, d)).reshape(N, K)
                loss = loss - (target * F.log_softmax(s, dim=1)).sum(1).mean()
            if partial:
                loss = loss + self.w_partial * F.binary_cross_entropy_with_logits(self.net(PX), PY)
            opt.zero_grad(); loss.backward(); opt.step()
        self.net.eval()
        return self

    @torch.no_grad()
    def scores(self, Fk):
        """Fk: [K, d] -> relative scores (NOT probabilities, NOT a confidence; argmax = proposed candidate)."""
        X = torch.tensor((np.asarray(Fk, np.float32) - self.mu) / self.sd)
        return self.net(X).numpy().astype(float)

    # ---- persistence (immutable versions) ------------------------------------------------------------
    def to_bytes(self):
        buf = io.BytesIO()
        torch.save({"state_dict": self.net.state_dict(), "mu": self.mu, "sd": self.sd, "seed": self.seed, "version": self.version,
                    "hparams": dict(self.HPARAMS, hidden=list(self.hidden)), "n_full": self.n_full, "n_partial": self.n_partial,
                    "n_in": int(self.mu.shape[0]), "kind": "NeuralRankerV3"}, buf)
        return buf.getvalue()

    def save(self, path):
        p = Path(path)
        if p.exists():
            raise FileExistsError(f"{p} exists: policy versions are immutable")
        p.parent.mkdir(parents=True, exist_ok=True); b = self.to_bytes(); p.write_bytes(b)
        return hashlib.sha256(b).hexdigest()

    @classmethod
    def load(cls, path):
        d = torch.load(str(path), map_location="cpu", weights_only=False)
        m = cls(seed=d["seed"], version=d["version"])
        m.net = _NetV3(d["n_in"], m.hidden, m.dropout); m.net.load_state_dict(d["state_dict"]); m.net.eval()
        m.mu, m.sd, m.n_full, m.n_partial = d["mu"], d["sd"], d.get("n_full", 0), d.get("n_partial", 0)
        return m


class FeatureMatchedLogistic:
    """v2 'logistic_per_procedure_plus_diag': one L2 logistic model per procedure over [17 descriptors, z-scored
    candidate diagnostics] - the SAME candidate information the neural ranker sees. Tracked alongside the neural
    ranker in the GUI log and in every learning-curve comparison. Its P(success | keep_original) supplies f_i
    (probability that the ORIGINAL annotation is wrong) for acquisition; it is never used for auto-acceptance."""
    def __init__(self, actions, tau=0.70, version="v3_init_logistic"):
        from agent.policy.repair_effectiveness import RepairEffectivenessModel
        self.actions, self.tau, self.version = list(actions), tau, version
        self.m = RepairEffectivenessModel(self.actions, len(DESC_KEEP) + len(DIAG_KEEP), tau=tau, version=version)
        self.stats = None

    def _z(self, Dm):
        return (np.asarray(Dm, float)[:, DIAG_KEEP] - self.stats[0]) / self.stats[1]

    @staticmethod
    def _x(x):
        return np.asarray(x, float)[DESC_KEEP]

    def fit(self, diag_mats, xs, full_vectors=None, partial=None):
        """diag_mats: list of [K, 20] (one per object); xs: list of 17-d; full_vectors: list of [K] IoU (or None);
        partial: list of (obj_index, action_index, success)."""
        allD = (np.vstack(diag_mats) if len(diag_mats) else np.zeros((1, len(DIAG_NAMES))))[:, DIAG_KEEP]
        self.stats = (allD.mean(0), allD.std(0) + 1e-6)
        for n, (Dm, x) in enumerate(zip(diag_mats, xs)):
            fv = None if full_vectors is None else full_vectors[n]
            if fv is None:
                continue
            Dz = self._z(Dm)
            for k, a in enumerate(self.actions):
                self.m.add_partial(np.concatenate([self._x(x), Dz[k]]), a, fv[k] >= self.tau)
        for (n, k, b) in (partial or []):
            Dz = self._z(diag_mats[n])
            self.m.add_partial(np.concatenate([self._x(xs[n]), Dz[k]]), self.actions[k], bool(b))
        self.m.fit()
        return self

    def probs(self, Dm, x):
        Dz = self._z(Dm)
        return np.array([self.m.predict(np.concatenate([self._x(x), Dz[k]]), a) for k, a in enumerate(self.actions)])

    def to_dict(self):
        d = self.m.to_dict(); d.update(kind="FeatureMatchedLogistic", version=self.version, stats=[self.stats[0].tolist(), self.stats[1].tolist()])
        return d

    def save(self, path):
        p = Path(path)
        if p.exists():
            raise FileExistsError(f"{p} exists: policy versions are immutable")
        p.parent.mkdir(parents=True, exist_ok=True); b = json.dumps(self.to_dict()).encode(); p.write_bytes(b)
        return hashlib.sha256(b).hexdigest()

    @classmethod
    def load(cls, path):
        d = json.loads(Path(path).read_text())
        o = cls(d["actions"], d["tau"], d["version"])
        o.m.W = {a: np.array(v) for a, v in d["W"].items()}
        o.stats = (np.array(d["stats"][0]), np.array(d["stats"][1]))
        return o
