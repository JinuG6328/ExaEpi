"""Run with python3 tests/regression/run_daily_control.py /path/to/agent.

Requires a CPU build. All population and checkpoint files are temporary.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile


def check_equal(left, right, stop):
    """Compare diagnostic rows through stop-1 and the state at checkpoint stop."""
    checkpoint = f"chk{stop:05d}"
    rows = [(folder / "output.dat").read_bytes().splitlines(keepends=True)[:stop + 1] for folder in (left, right)]
    if rows[0] != rows[1]:
        raise AssertionError(f"{left.name} and {right.name} differ in output.dat before day {stop}")
    files = {Path(checkpoint, "agents", "Header")}
    for folder in (left, right):
        files.update(p.relative_to(folder) for p in (folder / checkpoint).rglob("*") if p.is_file())
    for path in sorted(files):
        if (left / path).read_bytes() != (right / path).read_bytes():
            raise AssertionError(f"{left.name} and {right.name} differ in {path}")


def test_daily_control(agent, root):
    # One synthetic Census tract, four communities, all workers commuting locally.
    (root / "census.dat").write_text("1\n1 8000 3600 1001 100 500 1500 1200 3800 1000 800 800 400 400 200 100 100\n")
    (root / "flow.bin").write_bytes(struct.pack("=III", 1, 1, 3600))
    env = dict(os.environ, OMP_NUM_THREADS="1", OMP_DYNAMIC="false")

    def school_rates(scale):
        return [f"disease.xmit_school{suffix} = 0" + f" {rate * scale}" * 5
                for suffix, rate in [("", 0.04), ("_a2c", 0.08), ("_c2a", 0.12)]]

    def run(name, stop, *, parent=None, seed=123, policy="N", commands=None, invalid=False, overrides=()):
        folder = root / name
        folder.mkdir()
        # Use non-default settings to check that each action starts from the configured baseline.
        comm, hood = (0.0001, 0.0004) if policy == "C" else (0.0004, 0.0016)
        config = [
            "agent.ic_type = census",
            "agent.census_filename = ../census.dat",
            "agent.workerflow_filename = ../flow.bin",
            "disease.num_initial_cases = 150",
            f"agent.nsteps = {stop}",
            f"agent.check_int = {stop}",
            f"agent.seed = {seed}",
            "disease.xmit_comm =" + f" {comm}" * 6,
            "disease.xmit_hood =" + f" {hood}" * 6,
            f"disease.xmit_work = {0 if policy == 'W' else 0.08}",
            *school_rates(1),
            "agent.symptomatic_withdraw_compliance_day_0 =" + (" 1" if policy == "I" else " 0.15") * 6,
            *overrides,
        ]
        start = 0
        if parent:
            start = int(parent.name[3:])
            config.append(f"agent.restart = ../{parent.parent.name}/{parent.name}")
            shutil.copyfile(parent.parent / "output.dat", folder / "output.dat")
        if commands is not None:
            config.append("agent.daily_control = 1")
        (folder / "inputs").write_text("\n".join(config) + "\n")
        result = subprocess.run(
            [str(agent), "inputs"], cwd=folder, input=commands or "", text=True,
            timeout=30, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        )
        if invalid:
            if result.returncode == 0 or "daily_control" not in result.stdout:
                raise AssertionError(f"Expected rejection of {commands!r}\n{result.stdout}")
            return
        prompts = [line for line in result.stdout.splitlines() if line.startswith("READY ")]
        expected = [] if commands is None else [f"READY {i}" for i in range(start, stop)]
        if result.returncode or prompts != expected:
            raise AssertionError(f"{name} failed or had unexpected prompts\n{result.stdout}")
        if len((folder / "output.dat").read_text().splitlines()) != stop + 1:
            raise AssertionError(f"{name} did not complete {stop} days")
        return folder

    plain = run("plain", 4)
    neutral = run("neutral", 4, commands="".join(f"{day} N 0\n" for day in range(4)))
    check_equal(plain, neutral, 4)

    # An independent reference resets the RNG and sets native inputs on each restart.
    parent = plain / "chk00004"
    actions = "CCNWNIN"
    schedule = list(enumerate(actions, start=4))
    commands = "".join(f"{day} {action} {900 + day}\n" for day, action in schedule)
    stop = 4 + len(schedule)
    live = run("live", stop, parent=parent, commands=commands)
    for day, action in schedule:
        reference = run(f"restart-{day}", day + 1, parent=parent, seed=900 + day, policy=action)
        parent = reference / f"chk{day + 1:05d}"
    check_equal(live, reference, stop)

    # Exercise the pipe handshake after a restart, including the continuous RNG stream.
    driver = Path(__file__).resolve().parents[2] / "examples" / "daily_control.py"

    def drive(name, spec, *overrides):
        folder = root / name
        folder.mkdir()
        shutil.copyfile(plain / "output.dat", folder / "output.dat")
        subprocess.run(
            [sys.executable, str(driver), str(agent), "../plain/inputs", spec,
             "agent.restart=../plain/chk00004", *overrides],
            cwd=folder, env=env, timeout=30, check=True, stdout=subprocess.DEVNULL,
        )
        return folder

    interactive = drive("interactive", "NNNN" + actions, f"agent.check_int={stop}")
    stream = run("stream", stop, parent=plain / "chk00004",
                 commands="".join(f"{day} {action} 0\n" for day, action in schedule))
    check_equal(interactive, stream, stop)

    # Compare independent controls against native inputs from the same checkpoint.
    start = plain / "chk00004"
    controls = {
        "work_scale=0.5": ["disease.xmit_work=0.04"],
        "community_scale=0.25": ["disease.xmit_comm =" + " 0.0001" * 6],
        "neighborhood_scale=0.5": ["disease.xmit_hood =" + " 0.0008" * 6],
        "school_scale=0.5": school_rates(0.5),
        "isolation_day_0=0.8": ["agent.symptomatic_withdraw_compliance_day_0 =" + " 0.8" * 6],
        "travel_prob=0.02": ["agent.random_travel_int=1", "agent.random_travel_prob=0.02"],
    }
    for field, native in controls.items():
        name = field.split("=")[0]
        actual = run(name, 5, parent=start, commands=f"4 N 0 {field}\n")
        expected = run(name + "-native", 5, parent=start, overrides=native)
        check_equal(actual, expected, 5)
    disabled = run("no-travel", 5, parent=start, commands="4 N 0 travel_prob=0\n",
                   overrides=controls["travel_prob=0.02"])
    check_equal(disabled, run("no-travel-native", 5, parent=start), 5)

    # Override a scheduled closure on days 4 and 6. The effective closure is
    # days 5 and 6 only. All six continuous overrides expire after day 4.
    window = ["agent.school_closure_start=4", "agent.school_closure_length=2"]
    combined = run("combined", 8, parent=start, overrides=[*window, "agent.check_int=1"],
                   commands=f"4 N 0 {' '.join(controls)} school_closed=0\n"
                            "5 N 905\n6 N 0 school_closed=1\n7 N 907\n")
    native = [setting for settings in controls.values() for setting in settings]
    changed = run("combined-native", 5, parent=start, overrides=native)
    shifted = ["agent.school_closure_start=5", "agent.school_closure_length=2"]
    closed = run("closed", 7, parent=changed / "chk00005", seed=905, overrides=shifted)
    opened = run("opened", 8, parent=closed / "chk00007", seed=907, overrides=shifted)
    check_equal(combined, changed, 5)
    check_equal(combined, closed, 7)
    check_equal(combined, opened, 8)
    # A checkpoint captures yesterday's flag. Omission must reopen on restart too.
    resumed = run("resumed", 8, parent=combined / "chk00007", commands="7 N 907\n", overrides=window)
    check_equal(resumed, opened, 8)

    # Mix presets, explicit overrides and defaults. A scale of 0.5 on 0.04 means a 2% travel probability.
    (root / "mixed.json").write_text("""[
        "N", "N", "N", "N",
        {"preset":"C", "work_scale":0.5, "neighborhood_scale":0.5, "school_scale":0.5,
         "isolation_day_0":0.8, "travel_scale":0.5, "school_closed":false},
        {"school_closed":true}, {}, "I"
    ]""")
    mixed = drive("mixed", "@../mixed.json", "agent.random_travel_prob=0.04", "agent.check_int=1")
    check_equal(mixed, changed, 5)
    direct = run("direct", 8, parent=start, commands=f"4 N 0 {' '.join(controls)}\n"
                 "5 N 0 school_closed=1\n6 N 0\n7 I 0\n")
    check_equal(mixed, direct, 8)

    # Compare all 15 weekly inputs and four closure settings with ordinary
    # startup inputs. Day 4 has travel and open schools, day 5 only a closure.
    rates = {
        "comm": 0.0002, "hood": 0.0008, "hh_adult": 0.06, "hh_child": 0.1,
        "nc_adult": 0.02, "nc_child": 0.04, "school": 0.03, "school_a2c": 0.05, "school_c2a": 0.07,
    }
    fields = {
        **{f"disease.xmit_{key}": [rate * i for i in range(1, 7)] for key, rate in rates.items()},
        "disease.xmit_work": 0.24,
        **{f"agent.symptomatic_withdraw_compliance_day_{day}": [(i + day) / 8 for i in range(6)]
           for day in range(3)},
        "agent.random_travel_int": 2, "agent.random_travel_prob": 0.08,
        "agent.school_closure_start": 5, "agent.school_closure_length": 3,
        "disease.child_compliance": 0.75, "disease.child_hh_closure": 1.5,
    }
    action = dict(fields, preset="C", work_scale=0.5, neighborhood_scale=0.5, school_scale=0.25)
    baseline = ["disease.p_trans=0.25", "agent.check_int=1"]
    (root / "native.json").write_text(json.dumps(["N"] * 4 + [action, action]))
    driven = drive("native-driver", "@../native.json", *baseline)

    def assignments(values, separator):
        for key, value in values.items():
            if isinstance(value, list):
                value = separator.join(map(str, value))
            yield f"{key}={value}"

    # The explicit neighborhood scale overrides C. Static rates, like daily
    # rates, are specified before ExaEpi applies p_trans.
    effective = dict(fields)
    effective["disease.xmit_work"] = 0.12
    for suffix, scale in [("comm", 0.25), ("hood", 0.5), ("school", 0.25), ("school_a2c", 0.25), ("school_c2a", 0.25)]:
        key = f"disease.xmit_{suffix}"
        effective[key] = [x * scale for x in fields[key]]
    static = run("native-static", 6, parent=start, overrides=[*baseline, *assignments(effective, " ")])
    check_equal(driven, static, 5)
    check_equal(driven, static, 6)

    # Omitting every field on day 6 must restore the baseline, even though
    # yesterday's window spans day 6 and its travel interval would fire again.
    settings = " ".join(assignments({k: v for k, v in action.items() if k != "preset"}, ","))
    reset = run("native-reset", 7, parent=start, overrides=baseline,
                commands=f"4 C 0 {settings}\n5 C 0 {settings}\n6 N 906\n")
    reopened = run("native-reopened", 7, parent=static / "chk00006", seed=906,
                   overrides=[*baseline, "agent.school_closure_start=5", "agent.school_closure_length=1"])
    restarted = run("native-restarted", 7, parent=driven / "chk00006", overrides=baseline, commands="6 N 906\n")
    check_equal(reset, reopened, 7)
    check_equal(restarted, reopened, 7)
    # Travel follows the absolute clock. Day 4 is the first day after restart.
    for interval in (-1, 3):
        travel_off = run(f"native-travel-{interval}", 5, parent=start,
                         commands=f"4 N 0 agent.random_travel_int={interval}\n",
                         overrides=controls["travel_prob=0.02"])
        check_equal(travel_off, disabled, 5)

    # Independently override one member of a pair. Native zero-probability
    # travel still consumes the scheduled random draws, unlike travel_prob=0.
    partial = run("partial", 5, parent=start, overrides=[*window, *controls["travel_prob=0.02"]],
                  commands="4 N 0 agent.random_travel_prob=0 agent.school_closure_length=0\n")
    scheduled = run("scheduled-zero", 5, parent=start, overrides=["agent.random_travel_int=1", "agent.random_travel_prob=0"])
    check_equal(partial, scheduled, 5)
    inactive = run("no-interval", 5, parent=start, overrides=window,
                   commands="4 N 0 agent.random_travel_prob=1 agent.school_closure_start=-1\n")
    check_equal(inactive, disabled, 5)

    invalid = ["", "1 N 0\n", "0 X 0\n", "0 NC 0\n", "0 N\n0 C 1\n", "0 N -1\n", "0 N 2147483648\n", "0 N 0 extra\n"]
    invalid.extend(f"0 N 0 {field}\n" for field in (
        "other=1", "work_scale=-0.01", "school_scale=1.1", "isolation_day_0=nan", "travel_prob=inf",
        "neighborhood_scale=0.1x", "school_closed=2", "community_scale=0.1 community_scale=0.3",
        "travel_prob=0.1 travel_scale=0.5",
        "disease.xmit_comm=0,0,0,0,0", "disease.xmit_school=0,0,0,0,0,0,0", "disease.xmit_hood=0,0,0,0,0,0,",
        "disease.xmit_nc_child=0,0,,0,0,0", "disease.xmit_hh_adult=0,0,0,nan,0,0", "disease.xmit_work=1.01",
        "agent.symptomatic_withdraw_compliance_day_2=0,0,0,0,-0.1,0", "agent.random_travel_int=0",
        "agent.random_travel_int=1.5", "agent.random_travel_prob=-0.1", "agent.school_closure_length=-1",
        "agent.school_closure_start=2147483648", "agent.school_closure_start=0", "disease.child_compliance=1.01",
        "disease.child_hh_closure=-1", "school_closed=1 disease.child_hh_closure=10",
        "agent.symptomatic_withdraw_compliance_day_0=0,0,0,0,0,0 isolation_day_0=0.2",
        "travel_scale=1 agent.random_travel_int=1", "agent.random_travel_prob=0.1 travel_prob=0",
        "school_closed=1 agent.school_closure_start=1", "agent.school_closure_length=2 school_closed=0",
        "shelter_on=2", "shelter_compliance=nan", "agent.shelter_compliance=1.1", "agent.shelter_start=-2",
        "agent.shelter_length=-1", "agent.shelter_start=0 shelter_on=0", "agent.shelter_length=1 shelter_compliance=0",
        "agent.shelter_compliance=0.5 shelter_compliance=1",
    ))
    for i, message in enumerate(invalid):
        run(f"invalid-{i}", 1, commands=message, invalid=True)
    for i, setting in enumerate(["agent.fast=1", "agent.number_of_diseases=2"]):
        run(f"unsupported-{i}", 1, commands="0 N 0\n", overrides=[setting], invalid=True)
    run("short-schedule", 3, parent=plain / "chk00004", commands="", invalid=True)
    # Reject invalid JSON schedules before the driver launches agent.
    for bad in [
        '{"school_closed":1}', '{"school_scale":true}', '{"work_scale":1,"work_scale":0}', '{"typo":0}',
        '{"disease.xmit_school":[0,0,0,0,0]}', '{"disease.xmit_comm":[0,0,0,0,0,true]}',
        '{"agent.random_travel_int":0}', '{"agent.school_closure_length":1.5}', '{"disease.child_hh_closure":-1}',
        '{"agent.school_closure_start":0}', '{"disease.child_hh_closure":1e999}', '{"agent.random_travel_int":2147483648}',
        '{"isolation_day_0":1,"agent.symptomatic_withdraw_compliance_day_0":[0,0,0,0,0,0]}',
        '{"agent.random_travel_int":2,"travel_prob":0}', '{"school_closed":false,"agent.school_closure_start":2}',
        '{"shelter_on":1}', '{"shelter_compliance":-0.1}', '{"agent.shelter_start":-2}', '{"agent.shelter_length":1.5}',
        '{"shelter_on":false,"agent.shelter_start":0}', '{"agent.shelter_compliance":1,"shelter_compliance":0.7}',
    ]:
        (root / "invalid.json").write_text(f'["N", {bad}]')
        result = subprocess.run([sys.executable, str(driver), "missing-agent", "inputs", "@invalid.json"],
                                cwd=root, timeout=10, capture_output=True)
        if result.returncode != 2 or (b"day" not in result.stderr and b"Repeated field" not in result.stderr):
            raise AssertionError(f"Expected driver to reject {bad}: {result.stderr!r}")
    print("PASS: daily controls, 19 native inputs, presets, combinations, restart equivalence and input validation")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("agent", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as scratch:
        test_daily_control(args.agent.resolve(strict=True), Path(scratch))
