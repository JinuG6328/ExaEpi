"""Run with python3 tests/regression/run_shelter.py /path/to/agent on one CPU or GPU rank."""
import argparse
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples"))
from daily_control import command


def read_state(folder, day, *, expect_closed=False, isolate_symptoms=True):
    """Read the integer block of the single-grid AMReX checkpoint after day d."""
    path = folder / f"chk{day + 1:05d}" / "agents"
    header = (path / "Header").read_text().splitlines()
    # One disease. First two words form the permanent particle ID/CPU pair.
    if int(header[3 + int(header[2])]) != 25 or header[-2] != "1":
        raise AssertionError(f"Unexpected particle layout in {path}")
    file_id, count, offset = map(int, header[-1].split())
    record = struct.Struct("=2I25i")
    with (path / "Level_0" / f"DATA_{file_id:05d}").open("rb") as stream:
        stream.seek(offset)
        data = stream.read(count * record.size)
    people, shelter, isolated = set(), set(), set()
    closed = False
    for row in record.iter_unpack(data):
        person = row[:2]
        people.add(person)
        closed |= bool(row[2 + 14])
        withdrawn = row[2 + 18]
        status, symptoms, reasons = row[-3:]
        if reasons & (1 << 10):
            shelter.add(person)
        if reasons & 1:
            isolated.add(person)
        if withdrawn != int(bool(reasons)) or bool(reasons & 1) != (isolate_symptoms and status == 1 and symptoms == 1):
            raise AssertionError(f"{path}: inconsistent withdrawal for {person}: {row}")
    if not count or len(people) != count:
        raise AssertionError(f"Missing or repeated particle IDs in {path}")
    if closed != expect_closed:
        raise AssertionError(f"Unexpected school closure in {path}")
    return people, shelter, isolated


def test_shelter(agent, root):
    (root / "census.dat").write_text("1\n1 8000 3600 1001 100 500 1500 1200 3800 1000 800 800 400 400 200 100 100\n")
    (root / "flow.bin").write_bytes(struct.pack("=III", 1, 1, 3600))
    # Keep the initial cases, with symptom onset on day 1 and recovery on day 5.
    (root / "inputs").write_text("""agent.ic_type=census
agent.census_filename=../census.dat
agent.workerflow_filename=../flow.bin
agent.seed=123
agent.nsteps=6
agent.check_int=1
agent.symptomatic_withdraw_compliance_day_0=0 0 0 0 0 0
disease.num_initial_cases=100
disease.p_trans=0
disease.p_asymp=0
disease.CHR=0 0 0 0 0 0
disease.latent_length_beta=0.01
disease.incubation_length_beta=0.01
disease.incubation_length_loc=2
disease.infectious_length_beta=0.01
disease.infectious_length_loc=5
""")

    def run(name, *settings, commands=None, restart=None):
        folder = root / name
        folder.mkdir()
        args = [str(agent), "../inputs", *settings]
        if restart:
            shutil.copyfile(restart.parent / "output.dat", folder / "output.dat")
            args.append(f"agent.restart={restart}")
        if commands is not None:
            args.append("agent.daily_control=1")
        result = subprocess.run(args, cwd=folder, input=commands or "", text=True,
                                env=dict(os.environ, OMP_NUM_THREADS="1", OMP_DYNAMIC="false"),
                                timeout=90, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if result.returncode:
            raise AssertionError(f"{name} failed\n{result.stdout}")
        return folder

    window = ["agent.shelter_start=3", "agent.shelter_length=2", "agent.shelter_compliance=0.5"]
    actions = [
        {"shelter_compliance": 0.5, "travel_prob": 0.1, "disease.xmit_work": 0.05},
        {"agent.shelter_start": 0, "agent.shelter_length": 2, "school_closed": True, "preset": "I"},
        {"agent.shelter_start": 1, "agent.shelter_length": 2, "agent.shelter_compliance": 0.6},
        {"shelter_on": False},
        "N",
        {"shelter_on": True, "shelter_compliance": 1},
    ]
    lines = [command(day, action, 700 + day if day % 2 else 0) + "\n" for day, action in enumerate(actions)]
    live = run("daily", *window, commands="".join(lines))
    people, half, initial = read_state(live, 0)
    _, same, sick = read_state(live, 1, expect_closed=True)
    _, more, still_sick = read_state(live, 2)
    if len(half) != (len(people) + 1) // 2 or len(more) != round(0.6 * len(people)) or not (half == same < more):
        raise AssertionError("Shelter membership changed or failed to expand from 50% to 60%")
    if initial or not sick or sick != still_sick:
        raise AssertionError("Expected new symptomatic withdrawals during shelter")
    resumed = run("resumed", *window, commands="".join(lines[3:]), restart=live / "chk00003")
    for folder in (live, resumed):
        for day, members, medical in [(3, set(), sick), (4, half, sick), (5, people, set())]:
            if read_state(folder, day) != (people, members, medical):
                raise AssertionError(f"{folder.name}: incorrect shelter or isolation after day {day}")

    # The input-only path must also isolate new cases while already sheltered.
    fixed = run("static", "agent.shelter_start=0", "agent.shelter_length=3", "agent.shelter_compliance=1",
                "agent.symptomatic_withdraw_compliance_day_0=1 1 1 1 1 1")
    everyone, full, cases = read_state(fixed, 2)
    if not cases or full != everyone or read_state(fixed, 3) != (everyone, set(), cases):
        raise AssertionError("Ending scheduled shelter also ended symptomatic isolation")

    # Symptoms alone do not imply a medical withdrawal if compliance is zero.
    # Check an alternating order, including a zero fraction inside an active window.
    alternating = run("alternating", "agent.shelter_start=0", "agent.shelter_length=5", "agent.shelter_compliance=0.5",
                      "agent.symptomatic_withdraw_compliance_day_1=0 0 0 0 0 0",
                      "agent.symptomatic_withdraw_compliance_day_2=0 0 0 0 0 0",
                      commands="0 N 0 shelter_on=1\n1 N 0 shelter_on=0\n2 N 0 shelter_on=1\n"
                               "3 N 0 shelter_compliance=0\n4 N 0\n5 N 0\n")
    first = read_state(alternating, 0, isolate_symptoms=False)[1]
    for day in range(1, 6):
        members = read_state(alternating, day, isolate_symptoms=False)[1]
        if members != (first if day % 2 == 0 else set()):
            raise AssertionError(f"Unexpected membership on day {day} of alternating shelter")
    print("PASS: stable shelter membership, independent isolation, recovery, overrides and restart")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("agent", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as scratch:
        test_shelter(args.agent.resolve(strict=True), Path(scratch))
