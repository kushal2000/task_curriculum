"""probe_kushal.py's six densities on 5 mm plates without a shell: physics_probe.py with its half thickness changed in memory.
Pass env.fold_pool.thickness_range=[0.005,0.005] too."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import probe_kushal  # noqa: E402,F401  adds the grids

path = probe_kushal.PROBE / "physics_probe.py"
code = path.read_text()
assert code.count("HALF_THICK = 0.0005\n") == 1
code = code.replace("HALF_THICK = 0.0005\n", "HALF_THICK = 0.0025\n")
exec(compile(code, str(path), "exec"), {"__name__": "__main__", "__file__": str(path)})
