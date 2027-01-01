"""Check on the CPU that a named Engram folder that isn't there is refused, and that the other ways to load still work."""
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from host_loader import build_loader, dense, shard

with TemporaryDirectory() as directory:
    tmp = Path(directory)
    build_loader(tmp, setup='opts.engram_dir = getenv("TEST_ENGRAM");')
    cfg, weights = dense()
    model = tmp / "model"
    model.mkdir()
    (model / "config.json").write_text(json.dumps(cfg))
    shard(model / "model.safetensors", weights)
    (tmp / "tables").mkdir()
    gone = "Engram folder not found: "
    for name, refused in ((None, False), ("", False), ("auto", False), ("off", False), ("none", False), ("0", False),
                          (str(tmp / "tables"), False), (str(tmp / "tables") + "/", False),
                          (str(tmp / "missing"), True), (str(model / "config.json"), True)):
        env = {} if name is None else {"TEST_ENGRAM": name}
        p = subprocess.run([tmp / "loader", model], env=env, capture_output=True, text=True)
        assert (p.returncode != 0) == refused, (name, p.returncode, p.stderr)
        assert (gone + (name or "") in p.stderr) == refused, (name, p.stderr)
print("ok")
