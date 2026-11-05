"""Make TRELLIS.2's CUDA extensions (o-voxel, FlexGEMM) compile with Microsoft's compiler.

The upstream code is written for GCC on Linux, which accepts a few things MSVC (and nvcc with MSVC
as its host compiler) rejects. setup-mesh.ps1 runs this on each source folder before building it:

    python patch_windows_sources.py <source folder> [<source folder> ...]

Each fix is a plain C++ change that is equally valid on Linux, and running it twice changes nothing:

1. ``1e-6d`` / ``0.0d``: GCC's ``d`` suffix for double literals isn't standard. A floating literal is
   already a double, so the suffix is dropped.
2. ``torch::zeros({N, C}, ...)`` with ``size_t N``: converting ``size_t`` to ``int64_t`` inside a braced
   list is a narrowing error in MSVC. Each size becomes ``static_cast<int64_t>(...)``.
3. ``tensor.data_ptr<T>()`` where ``tensor`` was declared ``auto`` inside a generic lambda: the tensor's
   type is then dependent, and standard C++ needs ``tensor.template data_ptr<T>()``. GCC guesses right
   without it; nvcc on Windows stops with "type name is not allowed". The keyword is valid anywhere
   since C++11, so it is added to every such call.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

SOURCES = ("*.cpp", "*.cu", "*.cuh", "*.h", "*.hpp")
SKIP_DIRS = {"third_party", "build", ".git"}

# 1. 1e-6d, 0.0d, .5d, 2.d  (needs a '.' or an exponent, so "3d" in a comment is left alone)
D_SUFFIX = re.compile(r"(?<![\w.])((?:\d+\.\d*|\.\d+)(?:[eE][-+]?\d+)?|\d+[eE][-+]?\d+)[dD]\b")

# 2. the shape list of torch::zeros/empty/ones/full({...}) and torch::from_blob(ptr, {...})
SHAPE = re.compile(r"(torch::(?:zeros|empty|ones|full)\(\s*|torch::from_blob\(\s*[^,(){}]+(?:\([^()]*\))?\s*,\s*)\{([^{}]*)\}")
ALREADY_SIGNED = re.compile(r"^\s*(?:static_cast<\s*(?:int64_t|long long|int|int32_t)\s*>|int64_t\s*\(|int\s*\(|\(\s*int64_t\s*\)|-?\d+\s*$)")

# 3. .data_ptr<T>() / ->item<T>() etc. without the template keyword
MEMBER_TEMPLATE = re.compile(r"(\.|->)(?!template\b)(\s*)(data_ptr|item|packed_accessor32|packed_accessor64|accessor|mutable_data_ptr|const_data_ptr)(\s*<)")


def split_top_level(text: str) -> list[str]:
    parts, depth, cur = [], 0, []
    for ch in text:
        if ch in "([<":
            depth += 1
        elif ch in ")]>":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    parts.append("".join(cur))
    return parts


def cast_shape(match: re.Match) -> str:
    prefix, body = match.group(1), match.group(2)
    if not body.strip():
        return match.group(0)
    parts = []
    for part in split_top_level(body):
        if ALREADY_SIGNED.match(part):
            parts.append(part)
        else:
            lead = part[: len(part) - len(part.lstrip())]
            parts.append(f"{lead}static_cast<int64_t>({part.strip()})")
    return prefix + "{" + ",".join(parts) + "}"


def patch_text(text: str) -> tuple[str, dict[str, int]]:
    counts = {}
    text, counts["d-suffix literals"] = D_SUFFIX.subn(r"\1", text)
    new = SHAPE.sub(cast_shape, text)
    counts["size_t shapes"] = sum(1 for a, b in zip(SHAPE.findall(text), SHAPE.findall(new)) if a != b)
    text = new
    text, counts["template keywords"] = MEMBER_TEMPLATE.subn(r"\1\2template \3\4", text)
    return text, {k: v for k, v in counts.items() if v}


def patch_tree(root: Path) -> int:
    changed = 0
    for pattern in SOURCES:
        for path in sorted(root.rglob(pattern)):
            if SKIP_DIRS & set(path.relative_to(root).parts):
                continue
            raw = path.read_bytes()
            text = raw.decode("utf-8", errors="surrogateescape")
            new, counts = patch_text(text)
            if new != text:
                path.write_bytes(new.encode("utf-8", errors="surrogateescape"))
                changed += 1
                print(f"  patched {path.relative_to(root)}: " + ", ".join(f"{v} {k}" for k, v in counts.items()))
    return changed


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 2
    for folder in argv:
        root = Path(folder)
        if not root.is_dir():
            print(f"  {root}: not a folder, skipped")
            continue
        n = patch_tree(root)
        print(f"  {root.name}: {n} file(s) patched for MSVC" if n else f"  {root.name}: nothing to patch (already done)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
