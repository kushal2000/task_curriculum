"""Concatenate bank parts (make_bank.py outputs) into one bank: merge_bank.py <out.npz> <part.npz> ..."""
import sys
import numpy as np

out, parts = sys.argv[1], [np.load(p) for p in sys.argv[2:]]
shared = ("shape", "joint_names", "fingers")
for p in parts[1:]:
    assert all((p[k] == parts[0][k]).all() for k in shared), "parts disagree on shape / joints"
merged = {k: parts[0][k] for k in shared}
merged.update({k: np.concatenate([p[k] for p in parts]) for k in parts[0].files if k not in shared})
np.savez(out, **merged)
print(f"[bank] merged {len(parts)} parts: {len(merged['size_mm'])} states -> {out}")
