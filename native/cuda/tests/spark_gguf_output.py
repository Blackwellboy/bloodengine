"""Check that a GGUF output layer of an unknown type stops the load instead of becoming the token table."""
from pathlib import Path
from struct import pack
from tempfile import TemporaryDirectory

from host_loader import build_loader, gguf, load

with TemporaryDirectory() as directory:
    tmp = Path(directory)
    build_loader(tmp)
    path = tmp / "test.gguf"
    gguf(path, "llama", norms={"output": 0})
    entry = b"output.weight" + pack("<IQ", 1, 32)
    data = path.read_bytes()
    assert data.count(entry) == 1
    path.write_bytes(data.replace(entry + pack("<I", 0), entry + pack("<I", 4)))
    load(tmp, path, "Spark cannot read GGUF type 4 of output.weight")
