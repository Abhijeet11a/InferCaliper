"""Validate the package inventory and write a checksum file for the candidate."""

import hashlib
import tarfile
import tomllib
import zipfile
from email.parser import BytesParser
from pathlib import Path

root = Path(__file__).resolve().parents[1]
dist = root / "dist"
version = tomllib.loads((root / "pyproject.toml").read_text())["project"]["version"]
name = f"infercaliper-{version}"
wheel = dist / f"{name}-py3-none-any.whl"
source = dist / f"{name}.tar.gz"
package = {
    p.relative_to(root / "src").as_posix()
    for p in (root / "src/infercaliper").glob("*.py")
} | {"infercaliper/py.typed"}
licenses = {"LICENSE", "THIRD_PARTY_NOTICES.md"}
metadata = {"METADATA", "WHEEL", "entry_points.txt", "top_level.txt", "RECORD"}
metadata.update(f"licenses/{file}" for file in licenses)

with zipfile.ZipFile(wheel) as archive:
    info = BytesParser().parsebytes(archive.read(f"{name}.dist-info/METADATA"))
    if (info["Name"], info["Version"], info["License-Expression"]) != (
        "infercaliper",
        version,
        "MIT",
    ):
        raise ValueError("Unexpected distribution identity or license")
    if "Private :: Do Not Upload" not in info.get_all("Classifier", []):
        raise ValueError("Candidate upload protection missing")
    for file in licenses:
        if (
            archive.read(f"{name}.dist-info/licenses/{file}")
            != (root / file).read_bytes()
        ):
            raise ValueError(f"Stale notice {file}")
    expected = package | {f"{name}.dist-info/{file}" for file in metadata}
    if set(archive.namelist()) != expected or len(archive.namelist()) != len(expected):
        raise ValueError(
            f"Wheel inventory mismatch: {expected ^ set(archive.namelist())}"
        )
    for file in package:
        if archive.read(file) != (root / "src" / file).read_bytes():
            raise ValueError(f"Stale wheel file {file}")

files = licenses | {
    "README.md",
    "CHANGELOG.md",
    "ARCHITECTURE.md",
    "pyproject.toml",
    "MANIFEST.in",
}
files.update(f"src/{file}" for file in package)
for pattern in ("examples/*.py", "tests/*.py", "research/*.md", "docs/*.md"):
    files.update(p.relative_to(root).as_posix() for p in root.glob(pattern))
files.discard("docs/directive.md")
generated = {"PKG-INFO", "setup.cfg"} | {
    f"src/infercaliper.egg-info/{file}"
    for file in (
        "PKG-INFO",
        "SOURCES.txt",
        "dependency_links.txt",
        "entry_points.txt",
        "requires.txt",
        "top_level.txt",
    )
}
with tarfile.open(source) as tar:
    remaining = {f"{name}/{file}" for file in files | generated}
    for member in tar:
        if member.isdir():
            continue
        if not member.isfile() or member.name not in remaining:
            raise ValueError(f"Unexpected sdist member {member.name}")
        remaining.remove(member.name)
        path = member.name.split("/", 1)[1]
        if path in files:
            content = tar.extractfile(member)
            if content is None or content.read() != (root / path).read_bytes():
                raise ValueError(f"Missing or stale source file {path}")
    if remaining:
        raise ValueError(f"Missing sdist members: {remaining}")

with (dist / "SHA256SUMS").open("w", encoding="ascii", newline="\n") as output:
    for artifact in (wheel, source):
        print(
            hashlib.sha256(artifact.read_bytes()).hexdigest(),
            artifact.name,
            sep="  ",
            file=output,
        )
