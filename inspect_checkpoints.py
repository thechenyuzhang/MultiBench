"""Fingerprint archived MOSI files without loading serialized model objects."""
from hashlib import sha256
from pathlib import Path

paths = sorted(Path(".").glob("mosi_*.pt"))
if not paths:
    raise FileNotFoundError("Run from the root of the MOSI project")
for path in paths:
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    print(digest.hexdigest(), path.name)
