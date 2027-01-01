# ExaEpi

This fork supports [daily policy control from Python](#daily-policy-control) while the simulation stays in memory.

## Fixes in this fork

| Area | What went wrong | What changed |
| --- | --- | --- |
| [School closures](https://github.com/JinuG6328/ExaEpi/commit/a929f0113096d53730586b3fb75695851a107be3) | `FAST_INTERACTIONS` kept using regular household, neighborhood, and community contact rates during closures. | The fast path now applies closure rates when the infectious student or educator belongs to a closed school. |
| [Closure settings](https://github.com/JinuG6328/ExaEpi/commit/2b159ba77dffc7e20b0231c984dfb4726502aa4e) | Initialization overwrote user settings with defaults. | The model now honors `disease.child_compliance` and `disease.child_hh_closure`. |
| [Census workgroups](https://github.com/JinuG6328/ExaEpi/commit/8a4d13b2e29ddf9896ea76b45451159996d2e99e) | Overlapping IDs could put educators and other workers in the same workgroup. | Census initialization now reserves IDs 1–5 for educators and assigns other workers IDs starting at 6. |

**Regenerate older Census checkpoints** to use the new workgroups. Restarting from a checkpoint restores the original assignments.

[Regression tests](tests/regression)

---

This is a demo for an Agent-based epidemiology code built using the AMReX framework.

For more information about AMReX:
    website: https://amrex-codes.github.io/
    documentation: https://amrex-codes.github.io/amrex/docs_html/
    source code: https://github.com/AMReX-Codes/amrex

## Building the code

This demo uses CMake version 3.14 or higher. To build it:
     mkdir build
     cd build
     cmake ..
     make -j8

To build with GPU support, use the CMake option `-DAMReX_GPU_BACKEND=CUDA` on NVIDIA GPU, 
`-DAMReX_GPU_BACKEND=SYCL` on Intel GPU. 
On AMD GPU, both GPU backend and GPU architecture should be provided, e.g. `-DAMReX_GPU_BACKEND=HIP -DAMReX_AMD_ARCH=gfx90a`.

To write output as (compressed) HDF5, use the `-DAMReX_HDF5=TRUE` CMake option.
Parallel HDF5 installation is required. On perlmutter, a conda environment is
available at:

    conda activate /global/common/software/m3623/exaepi

Compression level can be altered in src/IO.cpp file. The environment variable
HDF5_CHUNK_SIZE controls the chunk size if compression is used. A value of 
around 100,000 is recommended to start.

For convenience, a script for setting up the module environment without HDF5
for Perlmutter is provided in etc/perlmutter_environment.sh. To use it, do:

    source etc/perlmutter_environment.sh

A similar script for setting up the environment for Frontier can be found in etc/frontier_environment.sh.

## Running the code

Navigate to build/bin and run the executable using one of the "inputs" files in "examples".

For example:
    cd build/bin
    ./agent ../../examples/inputs

On Aurora at ALCF, if compiled with SYCL be sure to add "agent.fast=1" at the end of the command line to speed up the case initialization

For example: mpirun -np 1 ./agent ../../examples/inputs.ca agent.fast=1

If reproducibility is a must, we do a quick run for 0 day to checkpoint the initial condition.

mpirun -np 1 ./agent ../../examples/inputs.ca agent.fast=1 agent.nsteps=0 agent.check_int=1 

Subsequent runs will start from the checkpoint by adding "agent.restart=chk00000" to the end of the command line.

mpirun -np 1 ./agent ../../examples/inputs.ca agent.restart=chk00000

## Daily policy control

Set `agent.daily_control=1` to combine the seven original controls,
[shelter-in-place](#shelter-in-place), [native inputs](#set-native-inputs-by-day)
and the `N/C/W/I` presets each day.
Supply a [JSON schedule](examples/daily_schedule.json) or choose each action
from Python as observations arrive. One `agent` process keeps the population
in memory. Checkpoints still follow `agent.check_int`.
With the default `agent.daily_control=0`, existing runs read no policy commands.

Use one process on CPU or GPU with one Census disease, `agent.fast=0`,
weather and air travel disabled. The [Python driver](examples/daily_control.py) uses
only the Python 3 standard library. OpenMP is supported. For reproducible
comparisons use `OMP_NUM_THREADS=1`, or restart both runs from the same
checkpoint with the same seed and thread count. With multiple threads,
initial population assignments can vary even with the same seed.

### Run a seven-day schedule

From the repository root, build the CPU executable and run the Bay Area
example in a fresh directory. The example reads `data/CensusData/BayArea.dat`
and `BayArea-wf.bin` from a full checkout.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_STANDARD=20 -DAMReX_MPI=OFF
cmake --build build --parallel 4
mkdir -p runs/fixed
cd runs/fixed
python3 ../../examples/daily_control.py ../../build/bin/agent ../../examples/inputs.bay @../../examples/daily_schedule.json agent.seed=721021
```

The driver enables daily control, sets `agent.nsteps` to the schedule length
and writes diagnostics to `output.dat`. The JSON file contains one entry per day
starting at day 0. Replace `@../../examples/daily_schedule.json` with
`CNWINCN` to run the original seven-day preset sequence. To try the original 19 native
inputs across seven days, use `@../../examples/daily_native_schedule.json`
in a fresh run directory.

### CUDA build

For an NVIDIA A100, build from the repository root and run the synthetic
test on a node with one GPU visible. Adjust the architecture for other GPUs.
Use `build-cuda/bin/agent` with the same Python driver and schedules as above.

```sh
cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release -DAMReX_MPI=OFF \
  -DAMReX_GPU_BACKEND=CUDA -DAMReX_CUDA_ARCH=8.0 -DCMAKE_CUDA_ARCHITECTURES=80 \
  -DCMAKE_CXX_STANDARD=20 -DCMAKE_CUDA_STANDARD=20
cmake --build build-cuda --parallel 4
python3 tests/regression/run_shelter.py build-cuda/bin/agent
```

The controller runs on the host. ExaEpi waits for outstanding GPU work
before updating daily rates or reseeding. CPU and GPU random streams can
produce different trajectories.

### Combine controls

Use a dictionary for any subset of these controls. The four transmission
scales range from 0 to 1. A scale of `0.7` retains 70% of the configured rate.

| Control | Example | Effect for that day |
| --- | --- | --- |
| `work_scale` | `0.5` | Halve workplace transmission, including adult-to-adult contacts at work. |
| `community_scale` | `0.7` | Scale community rates separately from neighborhood rates. |
| `neighborhood_scale` | `0.8` | Scale neighborhood rates at home and work. Both neighborhood and community scales also apply during school closures. |
| `school_scale` | `0.4` | Scale student-to-student, adult-to-child and child-to-adult rates across school types. |
| `isolation_day_0` | `0.9` | Set the probability of withdrawal at symptom onset to 90% for all ages. The following two days retain their configured probabilities. |
| `travel_prob` | `0.0001` | Give each eligible agent a 0.01% probability of a random trip today. Zero cancels today's trips. |
| `school_closed` | `true` | Close all schools and daycares. Use `false` to open them, including during a scheduled closure. |

Both probabilities range from 0 to 1. Instead of `travel_prob`, you may use
`travel_scale` to multiply `agent.random_travel_prob` by a factor in [0, 1].
Use only one of these two forms. Either overrides the travel interval for
today, even if periodic travel is disabled. Omit both to follow the input
schedule. Air travel is separate and stays disabled.

Omitting `school_closed` follows the configured school closure window for
the current day. Closing schools also changes educator attendance and
household and neighborhood contacts. Setting `school_scale=0` alone leaves
attendance and those other contacts unchanged.

**Every entry lasts one day.** Unspecified fields start from the input
configuration or the selected preset. For example, these four JSON entries
combine two controls, modify one part of a preset, close schools for a day,
then return to the configured schedule.

```json
[
  {"work_scale": 0.5, "isolation_day_0": 0.9},
  {"preset": "C", "neighborhood_scale": 0.8},
  {"school_closed": true, "travel_prob": 0},
  "N"
]
```

### Presets

The original letters work in the CLI, JSON and Python. An empty dictionary
is equivalent to `N`. Explicit fields override the preset, so the second
entry above uses community scale 0.25 and neighborhood scale 0.8.

| Action | Effect for that day |
| --- | --- |
| `N` | Use the configured baseline. |
| `C` | Multiply `disease.xmit_comm` and `disease.xmit_hood` by 0.25, including the corresponding school-closure rates. |
| `W` | Set workplace transmission (`disease.xmit_work`) to zero. |
| `I` | Set withdrawal probability at symptom onset (`agent.symptomatic_withdraw_compliance_day_0`) to 1 for every age group. |

Each day starts from the rates in the input file and command-line overrides.
For example, `CCN` applies 25% of baseline on both days 0 and 1 and restores
baseline on day 2. Earlier infections and withdrawals remain in the population.

### Set native inputs by day

Use the same keys as in an ExaEpi input file inside a JSON action or Python
dictionary. The [seven-day example](examples/daily_native_schedule.json)
uses every key below. Each entry overrides only that day, including when
you specify an interval or a closure window.

| Input | Value | Meaning |
| --- | --- | --- |
| `disease.xmit_work` | One rate | Workplace contacts |
| `disease.xmit_comm`, `disease.xmit_hood` | Six rates each, by age | Community and neighborhood contacts |
| `disease.xmit_hh_adult`, `disease.xmit_hh_child` | Six rates each, by age | Household contacts with an adult or child source |
| `disease.xmit_nc_adult`, `disease.xmit_nc_child` | Six rates each, by age | Neighborhood cluster contacts with an adult or child source |
| `disease.xmit_school`, `disease.xmit_school_a2c`, `disease.xmit_school_c2a` | Six rates each, by school type | Child to child, adult to child and child to adult, respectively |
| `agent.symptomatic_withdraw_compliance_day_0`, `agent.symptomatic_withdraw_compliance_day_1`, `agent.symptomatic_withdraw_compliance_day_2` | Six probabilities each, by age | Withdrawal at symptom onset, one day later and two days later, respectively |
| `agent.random_travel_int` | Positive integer or `-1` | Allow travel on multiples of the interval, including day 0. Use `-1` to disable it. |
| `agent.random_travel_prob` | One probability | Chance of a trip on a scheduled travel day. An omitted interval inherits the input setting, which defaults to disabled. |
| `agent.school_closure_start` | Positive integer or `-1` | First closed day. Use `-1` to disable the window or `school_closed: true` to close on day 0. |
| `agent.school_closure_length` | Nonnegative integer | Number of closed days starting at the specified day. Zero leaves schools open. |
| `disease.child_compliance` | Fraction in [0, 1] | Reduction in affected outside contacts during closure |
| `disease.child_hh_closure` | Finite multiplier ≥ 0 | Multiply affected household rates during closure. The resulting probabilities must stay at or below 1. |

Each rate and probability must be in [0, 1]. Use JSON arrays or Python lists
or tuples of exactly six numbers. Age order is 0–4, 5–17, 18–29, 30–49,
50–64, 65+. Transmission arrays use the receiving agent's age. School order
is none, college, high, middle, elementary, daycare. Include all six slots
even when a type is absent. Daycare uses the last `disease.xmit_school` entry.

ExaEpi replaces the raw `disease.xmit_*` rates, applies the configured
`disease.p_trans` once, computes school-closure rates and then applies the
scales. For example, `{"disease.xmit_work": 0.04, "work_scale": 0.5}` with
`disease.p_trans=0.2` gives a workplace rate of 0.004. Preset `C` also
scales newly supplied community and neighborhood rates.

Use one form per day for each of the following choices.

- Choose `isolation_day_0` or `agent.symptomatic_withdraw_compliance_day_0`.
  Either overrides preset `I`.
- Choose `travel_prob`, `travel_scale` or the `agent.random_travel_*` inputs.
- Choose `school_closed` or the `agent.school_closure_*` inputs. Both forms
  work with `disease.child_compliance` and `disease.child_hh_closure`.

The travel interval and school window use absolute simulation days, including
after a restart. For example, the following schedule closes schools on days
1 and 2 and changes the household multiplier each day. Day 3 returns to the
input configuration. To keep a window across the whole run, set its start
and length in the inputs file or on the command line.

```json
[
  "N",
  {"agent.school_closure_start": 1, "agent.school_closure_length": 2, "disease.child_hh_closure": 1.5},
  {"agent.school_closure_start": 1, "agent.school_closure_length": 2, "disease.child_hh_closure": 1.25},
  "N"
]
```

### Shelter-in-place

Use `shelter_on` to switch the order on or off for one day. A direct
`shelter_compliance` fraction in [0, 1] activates that fraction for the day.
An explicit `"shelter_on": false` takes precedence. This
[example](examples/daily_shelter.json) holds participation at 50% for two
days, raises it to 60%, lifts the order, then restores the original 50%.

```json
[
  {"shelter_compliance": 0.5},
  {"shelter_compliance": 0.5},
  {"shelter_compliance": 0.6},
  {"shelter_on": false},
  {"shelter_on": true, "shelter_compliance": 0.5}
]
```

For a scheduled order, set `agent.shelter_start` (first day, including 0,
or -1 to disable), `agent.shelter_length` (nonnegative days), and
`agent.shelter_compliance` (default 0.95) in the inputs file. All three
also work as one-day native overrides. The native fraction alone follows
the window. Use `"shelter_on": true` to apply the configured fraction outside
the window. Omitted controls and `N` follow the original schedule.
Choose either direct controls or a window override on a given day,
and supply the fraction only once.

Single-process Census uses a fixed ordering of permanent agent IDs. For
population size N, the first round(N × fraction) IDs in this ordering are
selected. Raising compliance adds agents and lowering it removes the last
ones added. Daily seeds, commuting, switching off and restarting from a
single-process Census checkpoint preserve that order. Deceased agents are excluded without
replacement. UrbanPop and multi-rank runs use a fixed per-ID threshold,
so their scheduled fractions are approximate.

`withdrawn` stays 1 while **either** shelter or medical isolation applies.
Lifting shelter preserves symptom and hospital isolation. Recovering or
leaving hospital preserves shelter. Withdrawn agents stay home unless
hospitalized and can still have household contacts. In single-disease
plot files, `withdrawal_reasons` is 0 for neither, 1 for medical isolation,
1024 for shelter and 1025 for both.

Version 2 checkpoints store the separate reasons. Version 1 checkpoints
only stored `withdrawn`. When loading them ExaEpi retains medical isolation
for withdrawn symptomatic or hospitalized agents and reevaluates shelter
from today's settings. The original causes of overlapping withdrawals
cannot be recovered exactly. New checkpoints require an updated executable.

### Choose a policy from observations

Start again from the repository root. This example uses the previous day's
`NewI` count to select between a preset and a combination of all seven controls.
Replace `choose` with your own policy.

```sh
mkdir -p runs/adaptive
cd runs/adaptive
PYTHONPATH=../../examples python3 - <<'PY'
from daily_control import run

def choose(day, previous):
    if previous is None or previous["NewI"] < 5:
        return "N", 0
    return {
        "work_scale": 0.5,
        "community_scale": 0.7,
        "neighborhood_scale": 0.8,
        "school_scale": 0.4,
        "isolation_day_0": 0.9,
        "travel_prob": 0.0001,
        "school_closed": previous["NewI"] >= 20,
    }, 0

run("../../build/bin/agent", "../../examples/inputs.bay", choose,
    "agent.nsteps=7", "agent.seed=721021")
PY
```

The callback receives the absolute day and the last completed diagnostic row
as a dictionary (`None` on day 0). It returns an action and a seed.
Row `d` is recorded **before** day `d` contacts. A contact change on day
`d` can first affect row `d+1`, available at the day `d+2` decision.

### Protocol and restarts

Other controllers can launch `agent <inputs> agent.daily_control=1` directly.
Read stdout line by line, ignoring ordinary logs. For each `READY <day>`,
write and flush one line on stdin using `<day> <preset> <seed> [key=value ...]`.
Use `0` or `1` for `school_closed` and `shelter_on` on stdin, JSON booleans in files and Python
booleans in callbacks. Encode arrays on stdin as six comma-separated values
without spaces. These commands apply a preset on day 21, combine fields
on day 22 and restore the input settings on day 23.

```text
21 C 0
22 N 0 work_scale=0.5 agent.symptomatic_withdraw_compliance_day_0=0.9,0.9,0.7,0.7,0.7,0.8 school_closed=1
23 N 0
```

Missing commands, incorrect days, unknown or repeated keys, out-of-range
values and invalid seeds stop the run. The simulation can exit early if all
infections clear.

- Seed `0` continues the current random stream. A seed from `1` through
  `2147483647` resets it before the day's status update. Use `agent.seed`
  for initialization. Checkpoints do not save the random stream.
- For a restart, keep the matching diagnostic history in the run directory.
  With `agent.restart=chk00021 agent.nsteps=28`, the first prompt is
  `READY 21` and the last is `READY 27` if the run completes.
  Keep daily control enabled and supply the original shelter, closure and travel
  settings again. This restores the scheduled school state even when the
  checkpoint saved a one-day closure. Restarting without daily control
  can leave schools closed until a scheduled reopening.
  The Python schedule is indexed from day 0, including on restart.

**Reproducibility note.** Earlier builds moved withdrawn agents to work
even though the contact kernels excluded them. Keeping them home changes
particle order and can change fixed-seed trajectories even with shelter
disabled. Census random travel now selects valid community
cell centers and excludes padding cells. Older builds used grid indices as
physical coordinates. Runs with random travel enabled can therefore differ
from older builds, including runs using only the input-file travel schedule.

Run these CPU checks from the repository root. The first compares diagnostics and
checkpoint files against ordinary input-file runs on synthetic data. The
second reuses objects from a CPU build with CMake's Unix Makefiles generator
to check age and school rates, travel, recovery and hospital outcomes.
The third checks shelter membership by particle ID across days and a restart.

```sh
python3 tests/regression/run_daily_control.py build/bin/agent
python3 tests/regression/run_school_closure.py build
python3 tests/regression/run_shelter.py build/bin/agent
```

## Looking at the output

Running the code succesfully will create a number of "plt?????" files. You can visualize
these using the script at etc/plot.py. This will require the "yt" package to be installed:

    https://yt-project.org/

## Copyright Notice

ExaEpi Copyright (c) 2022, The Regents of the University of California,
through Lawrence Berkeley National Laboratory (subject to receipt of
any required approvals from the U.S. Dept. of Energy). All rights reserved.

If you have questions about your rights to use or distribute this software,
please contact Berkeley Lab's Intellectual Property Office at
IPO@lbl.gov.

NOTICE.  This Software was developed under funding from the U.S. Department
of Energy and the U.S. Government consequently retains certain rights.  As
such, the U.S. Government has been granted for itself and others acting on
its behalf a paid-up, nonexclusive, irrevocable, worldwide license in the
Software to reproduce, distribute copies to the public, prepare derivative
works, and perform publicly and display publicly, and to permit others to do so.
