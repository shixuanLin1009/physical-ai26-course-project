"""rollout.py builds a symlink view of a checkpoint; the links must resolve for relative paths."""

import ast
import json
import os
from pathlib import Path

ROLLOUT = Path(__file__).resolve().parents[1] / "scripts" / "rollout.py"


def _load():
    # rollout.py starts Isaac Sim on import, so run only the helper and what comes before it.
    tree = ast.parse(ROLLOUT.read_text())
    end = next(i for i, n in enumerate(tree.body) if getattr(n, "name", "") == "_patched_checkpoint_dir")
    scope = {"os": os}
    exec(compile(ast.Module(tree.body[: end + 1], []), str(ROLLOUT), "exec"), scope)
    return scope["_patched_checkpoint_dir"], scope["_LEROBOT_INCOMPAT_CONFIG_FIELDS"]


def test_view_links_resolve_for_relative_checkpoint_path(tmp_path, monkeypatch):
    patched_dir, fields = _load()
    monkeypatch.chdir(tmp_path)
    ckpt = Path("models/m")
    ckpt.mkdir(parents=True)
    (ckpt / "model.safetensors").write_bytes(b"weights")
    (ckpt / "config.json").write_text(json.dumps({"type": "groot", fields[0]: 1}))
    view = Path(patched_dir(str(ckpt)))
    assert view != ckpt
    assert (view / "model.safetensors").read_bytes() == b"weights"
    assert fields[0] not in json.loads((view / "config.json").read_text())
    assert fields[0] in json.loads((ckpt / "config.json").read_text())
