"""Drive one ExaEpi process from a fixed schedule or a Python policy."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import subprocess
import sys


NUMERIC_FIELDS = {
    "work_scale", "community_scale", "neighborhood_scale", "school_scale",
    "isolation_day_0", "travel_prob", "travel_scale",
}


def command(day, action, seed):
    """Encode a preset or a dictionary of one-day overrides for agent's stdin."""
    if type(seed) is not int or not 0 <= seed < 2**31:
        raise ValueError(f"Invalid seed on day {day}: {seed!r}")
    fields = action if isinstance(action, dict) else {"preset": action}
    preset = fields.get("preset", "N")
    if preset not in ("N", "C", "W", "I"):
        raise ValueError(f"Unknown preset on day {day}: {preset!r}")
    if "travel_prob" in fields and "travel_scale" in fields:
        raise ValueError(f"Specify only one travel control on day {day}")
    parts = [str(day), preset, str(seed)]
    for key, value in fields.items():
        if key == "preset":
            continue
        if key == "school_closed":
            if type(value) is not bool:
                raise ValueError(f"school_closed must be a boolean on day {day}")
            value = int(value)
        elif key in NUMERIC_FIELDS:
            if type(value) not in (int, float) or not 0 <= value <= 1:
                raise ValueError(f"{key} must be a number in [0, 1] on day {day}")
        else:
            raise ValueError(f"Unknown control on day {day}: {key!r}")
        parts.append(f"{key}={value}")
    return " ".join(parts)


def run(agent, inputs, decide, *overrides, output="output.dat"):
    """Call decide(day, previous_row) once per simulated day. Return the number of commands sent.

    The callback returns (preset_or_dict, seed). The previous row is a dictionary of
    diagnostic counts or None on day zero. Paths are relative to the working directory.
    """
    args = [str(agent), str(inputs), *overrides, "agent.daily_control=1", f"diag.output_filename={output}"]
    sent = 0
    previous = None
    with ExitStack() as files, subprocess.Popen(
        args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1
    ) as proc:
        try:
            for line in proc.stdout:
                if not line.startswith("READY "):
                    sys.stdout.write(line)
                    continue
                day = int(line.split()[1])
                if sent == 0:
                    # ExaEpi has now created the file or trimmed it to the restart day.
                    rows = files.enter_context(Path(output).open())
                    columns = rows.readline().split()
                    next_row = 0
                    first_day = day
                if day != first_day + sent:
                    raise RuntimeError(f"Unexpected request for day {day}")
                while next_row < day:
                    values = rows.readline().split()
                    if len(values) != len(columns) or not values or values[0] != str(next_row):
                        raise RuntimeError(f"Missing or invalid diagnostics for day {next_row}")
                    previous = dict(zip(columns, map(int, values)))
                    next_row += 1
                action, seed = decide(day, previous)
                print(command(day, action, seed), file=proc.stdin, flush=True)
                sent += 1
            if proc.wait():
                raise subprocess.CalledProcessError(proc.returncode, args)
            if not sent:
                raise RuntimeError("No policy requested. Check the agent version, restart day and agent.nsteps.")
        finally:
            # A failed callback must not leave the child waiting on stdin.
            if proc.poll() is None:
                proc.kill()
    return sent


def _unique_fields(pairs):
    action = dict(pairs)
    if len(action) != len(pairs):
        raise ValueError("Repeated field in a daily action")
    return action


def load_schedule(spec):
    """Validate every entry before starting a simulation or touching its output."""
    if spec.startswith("@"):
        schedule = json.loads(Path(spec[1:]).read_text(), object_pairs_hook=_unique_fields)
        if not isinstance(schedule, list):
            raise ValueError("Expected a JSON array of daily actions")
    else:
        schedule = list(spec)
    if not schedule:
        raise ValueError("Expected a nonempty schedule")
    for day, action in enumerate(schedule):
        command(day, action, 0)
    return schedule


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("agent", type=Path)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("schedule", help="preset letters or @schedule.json, starting at day 0")
    parser.add_argument("overrides", nargs="*", help="additional ExaEpi key=value arguments")
    args = parser.parse_args()
    try:
        schedule = load_schedule(args.schedule)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))

    def scheduled(day, previous):
        return schedule[day], 0

    run(args.agent.resolve(), args.inputs, scheduled, *args.overrides, f"agent.nsteps={len(schedule)}")
