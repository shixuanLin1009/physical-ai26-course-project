"""One slow closing that lifts a block must be found once, and count as held. Run: python test_grasps.py"""
import numpy as np, os, subprocess, sys, tempfile, pathlib
n = 600; T = np.full((n, 1, 3, 3), 0.45); T[..., 0] = [3.45, 3.33, 3.39]; T[..., 1] = .82
H = np.zeros((n, 1, 8)); H[:, 0, :3] = [3.44, .82, .55]; w = np.full(n, .08)
w[200:220] = np.linspace(.0799, .05, 20); w[220:500] = .05; H[:, 0, 7] = w
lift = np.clip((np.arange(n) - 240) / 100, 0, 1) * .2; lift[500:] = 0
T[:, 0, 0, 2] += lift; H[:, 0, 2] += lift
root = pathlib.Path(tempfile.mkdtemp()); d = root / "outputs/diagnostics/trace_x"; d.mkdir(parents=True)
np.savez(d / "000.npz", trace=T, hand=H, ok=[False])
subprocess.run([sys.executable, "-W", "ignore", os.path.abspath(os.path.dirname(__file__)) + "/grasps.py", "x"], cwd=root, check=True, stdout=subprocess.DEVNULL)
import pandas as pd
g = pd.read_csv(root / "outputs/diagnostics/grasps.csv"); print(g[["s", "block", "held"]])
assert len(g) == 1 and g.held.all() and g.block[0] == "green"; print("PASS")
