"""Persistent repair-experience memory (SQLite). Every human (or SIMULATED) verification is stored with
its condition descriptors, original box, suspected failure, executed actions and parameters, shown
candidate, human outcome, corrected geometry, the full candidate outcome vector r_i (when a corrected
reference exists), compute cost, human interaction cost and transfer-validation status."""
import json, sqlite3, time
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS experiences (
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, session TEXT, feedback_kind TEXT,
  tile_id TEXT, source_image TEXT, obj_idx INTEGER, descriptors TEXT, suspected_failure TEXT,
  human_failure_category TEXT, original_obb TEXT, shown_action TEXT, shown_obb TEXT, previous_actions TEXT,
  candidates TEXT, decision TEXT, corrected_obb TEXT, outcome_vector TEXT, shown_success INTEGER,
  compute_cost REAL, human_cost REAL, active_ms REAL, policy_version TEXT, explanation TEXT, flags TEXT);
CREATE TABLE IF NOT EXISTS policy_versions (version TEXT PRIMARY KEY, ts REAL, parent TEXT, n_experiences INTEGER, path TEXT, note TEXT);
"""

class Memory:
    def __init__(self, path):
        self.path = str(path)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path, check_same_thread=False)
        self.db.executescript(SCHEMA)
        self.db.commit()

    def add(self, **kw):
        cols = ["ts", "session", "feedback_kind", "tile_id", "source_image", "obj_idx", "descriptors", "suspected_failure",
                "human_failure_category", "original_obb", "shown_action", "shown_obb", "previous_actions", "candidates",
                "decision", "corrected_obb", "outcome_vector", "shown_success", "compute_cost", "human_cost", "active_ms",
                "policy_version", "explanation", "flags"]
        kw.setdefault("ts", time.time())
        vals = [json.dumps(kw.get(c)) if isinstance(kw.get(c), (dict, list, tuple)) else kw.get(c) for c in cols]
        cur = self.db.execute(f"INSERT INTO experiences ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})", vals)
        self.db.commit()
        return cur.lastrowid

    def all(self):
        cur = self.db.execute("SELECT * FROM experiences ORDER BY id")
        names = [d[0] for d in cur.description]
        out = []
        for row in cur.fetchall():
            r = dict(zip(names, row))
            for k in ("descriptors", "original_obb", "shown_obb", "previous_actions", "candidates", "corrected_obb", "outcome_vector", "flags"):
                if r.get(k):
                    try:
                        r[k] = json.loads(r[k])
                    except Exception:
                        pass
            out.append(r)
        return out

    def count(self):
        return self.db.execute("SELECT COUNT(*) FROM experiences").fetchone()[0]

    def log_policy(self, version, parent, n, path, note=""):
        self.db.execute("INSERT OR REPLACE INTO policy_versions VALUES (?,?,?,?,?,?)", (version, time.time(), parent, n, str(path), note))
        self.db.commit()

    def policy_versions(self):
        return [dict(zip(["version", "ts", "parent", "n_experiences", "path", "note"], r))
                for r in self.db.execute("SELECT * FROM policy_versions ORDER BY ts")]
