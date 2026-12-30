#!/usr/bin/env python
"""Build the frame-0 run config from the te5h launch-time config dump.

Extracts the config dict printed by robot-train:198 in the old training log,
swaps in the new episode selection and output dir, and writes the JSON config
that lerobot-train loads via --config_path.
"""
import ast
import json
import pathlib
import re
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
OLD_LOG = ROOT / "outputs/train/act_v1_100_te5h.train.log"
SEL = ROOT / "outputs/metrics/act_v1_100frame0_episodes.json"
OUT_CFG = ROOT / "outputs/train/act_v1_100frame0_te5h.config.json"

lines = OLD_LOG.read_text().splitlines()
start = next(i for i, l in enumerate(lines) if "robot-train:198" in l)
end = next(i for i in range(start + 1, len(lines)) if lines[i].startswith("INFO"))
blob = "\n".join(lines[start:end])
blob = blob[blob.index("{"):]
# enum reprs like <NormalizationMode.MEAN_STD: 'MEAN_STD'> -> "MEAN_STD"
# (draccus decodes the enum by member name, matching the checkpoint train_config.json)
blob = re.sub(r"<[A-Za-z_]+\.([A-Za-z_0-9]+): '[^']*'>", r'"\1"', blob)
cfg = ast.literal_eval(blob)
assert cfg["policy"]["normalization_mapping"] == {
    "ACTION": "MEAN_STD", "STATE": "MEAN_STD", "VISUAL": "MEAN_STD"
}, cfg["policy"]["normalization_mapping"]

episodes = json.loads(SEL.read_text())["episodes"]
assert len(episodes) == 100 and len(set(episodes)) == 100
cfg["dataset"]["episodes"] = sorted(episodes)
cfg["output_dir"] = str(ROOT / "outputs/train/act_v1_100frame0_te5h")
assert cfg["resume"] is False and cfg["checkpoint_path"] is None

OUT_CFG.write_text(json.dumps(cfg, indent=2))

# convention files for watch_checkpoint_rollout.py
deadline = time.time() + 5 * 3600
(ROOT / "outputs/train/act_v1_100frame0_te5h.deadline").write_text(f"{deadline:.3f}\n")
(ROOT / "outputs/train/act_v1_100frame0_te5h.mixed_precision").write_text("bf16\n")
print("config:", OUT_CFG)
print("episodes:", len(cfg["dataset"]["episodes"]), "frames dir:", cfg["dataset"]["root"])
print("deadline epoch:", f"{deadline:.3f}", "->", time.strftime("%H:%M:%S", time.localtime(deadline)))