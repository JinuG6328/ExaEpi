"""Run with python3 tests/regression/run_school_closure.py /path/to/build.

Use a current CPU-only agent build configured with CMake's Unix Makefiles
generator. Reuse its compile flags, object files and libraries with a separate
test main. No population files or changes to the agent binary are needed.
"""

import argparse
import os
from pathlib import Path
import shlex
import subprocess
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    src = parser.parse_args().build.resolve() / "src"
    target = src / "CMakeFiles" / "agent.dir"
    test = Path(__file__).resolve().with_name("school_closure.cpp")
    includes = test.parents[2] / "src"
    if not (target / "flags.make").exists() or not (target / "main.cpp.o").exists():
        parser.error("Expected a built agent target with the Unix Makefiles generator")

    flags = []
    for line in (target / "flags.make").read_text().splitlines():
        name, _, values = line.partition("=")
        if name.strip() in {"CXX_DEFINES", "CXX_INCLUDES", "CXX_FLAGS"}:
            flags.extend(shlex.split(values))

    link = shlex.split((target / "link.txt").read_text())
    with tempfile.TemporaryDirectory(dir=str(src)) as scratch:
        binary = str(Path(scratch) / "school_closure")
        obj = binary + ".o"
        link[link.index("-o") + 1] = binary
        link[link.index("CMakeFiles/agent.dir/main.cpp.o")] = obj
        compile_test = [link[0], *flags, "-I", str(includes), "-c", str(test), "-o", obj]
        subprocess.run(compile_test, cwd=str(src), check=True)
        subprocess.run(link, cwd=str(src), check=True)
        env = dict(os.environ, OMP_NUM_THREADS="1", OMP_DYNAMIC="false")
        subprocess.run([binary], cwd=scratch, env=env, check=True)


if __name__ == "__main__":
    main()
