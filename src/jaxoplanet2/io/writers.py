"""Write results back into allesfitter-format files without disturbing them."""

import shutil
from collections.abc import Mapping
from pathlib import Path

from jaxoplanet2.io.params import DEFAULT_COLUMNS, PARAMS_FILE, header_columns

BACKUP_SUFFIX = ".orig"


def backup_params(fit_dir: str | Path) -> Path:
    """Copy params.csv to params.csv.orig, once: the backup keeps the original."""
    src = Path(fit_dir) / PARAMS_FILE
    dst = src.with_name(PARAMS_FILE + BACKUP_SUFFIX)
    if not dst.exists():
        shutil.copy2(src, dst)
    return dst


def _replace_value(line: str, columns: tuple[str, ...], value: float) -> str:
    body, hash_, comment = line.partition("#")
    cells = body.split(",")
    index = columns.index("value")
    old = cells[index]
    trailing = old[len(old.rstrip()) :]  # a newline or the gap before a comment
    cells[index] = f"{float(value)!r}{trailing}"
    return ",".join(cells) + hash_ + comment


def write_param_values(path: str | Path, values: Mapping[str, float]) -> None:
    """Replace the value cell of the named rows; every other byte is kept."""
    path = Path(path)
    lines = path.read_text().splitlines(keepends=True)
    pending = dict(values)
    columns = DEFAULT_COLUMNS
    out = []
    for line in lines:
        columns = header_columns(line.strip()) or columns
        name = line.partition(",")[0].strip()  # always the first column
        if name not in pending:
            out.append(line)
            continue
        out.append(_replace_value(line, columns, pending.pop(name)))
    if pending:
        raise KeyError(f"not in {path.name}: {', '.join(sorted(pending))}")
    path.write_text("".join(out))
