"""Check a fresh, one-disease Census checkpoint, e.g. chk00000, using NumPy.

Use a population containing both educators and other workers. This checks
the 2-D AMReX checkpoint layout used by ExaEpi, one grid at a time.
"""
import argparse
from pathlib import Path

import numpy as np


def check(path):
    header = (path / "Header").read_text().splitlines()
    if (header[0] not in {"Version_Two_Dot_One_single", "Version_Two_Dot_One_double"}
            or header[1:3] != ["2", "8"] or header[11] != "24"
            or header[36] != "1" or header[39] != "0" or len(header[41:]) != int(header[40])):
        raise ValueError("Expected a 2-D, one-level, one-disease AMReX checkpoint")
    # AMReX places the packed particle ID and CPU before the 24 IntIdx fields.
    width = 2 + int(header[11])
    total = educators = others = 0
    for grid in header[41:]:
        file_id, n, offset = map(int, grid.split())
        if not n:
            continue
        filename = path / "Level_0" / f"DATA_{file_id:05d}"
        with filename.open("rb") as stream:
            stream.seek(offset)
            data = np.fromfile(stream, dtype="<i4", count=n * width).reshape(n, width)[:, 2:]
        school, group, neighborhood = data[:, 13], data[:, 16], data[:, 17]
        staff = (school > 0) & (group > 0)
        other = (school == 0) & (group > 0)
        if (np.any(school < 0) or np.any(group < 0)
                or np.any(group[staff] != np.minimum(5, school[staff]))
                or np.any(group[other] <= 5)
                or np.any(neighborhood[other] != (group[other] - 5) % 4)):
            raise AssertionError(f"Unexpected Census group or work neighborhood at {filename}, offset {offset}")
        total += n
        educators += int(staff.sum())
        others += int(other.sum())
    if total != int(header[37]) or not educators or not others:
        raise AssertionError("Expected a complete Census population with both types of workers")
    print(f"PASS: {educators} educators and {others} other workers have separate workgroups")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    check(parser.parse_args().checkpoint / "agents")
