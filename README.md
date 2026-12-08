# Switch-USA-PG-ReEDS — REAM Lab edition

This repository builds [Switch](https://switch-model.org/) capacity-expansion
models of the continental US from [PowerGenome](https://github.com/PowerGenome/PowerGenome)
data, using NREL ReEDS balancing areas (134 "p-regions") as the building blocks.
You choose how to aggregate those p-regions into model zones, and the pipeline
produces a complete set of Switch inputs for your aggregation: existing and
new-build generators, wind/solar sites clustered from hundreds of thousands of candidate
project areas, hourly profiles for the 2006–2013 historical weather years, loads, fuels,
transmission, and policies.

This is the REAM Lab's adaptation of
[switch-model/Switch-USA-PG-ReEDS](https://github.com/switch-model/Switch-USA-PG-ReEDS)
by Matthias Fripp and Greg Schivley. The main additions here are a workflow for
defining **your own model regions** with the
[PowerGenome GUI](https://gschivley.github.io/PowerGenome-tools/web/) and the
heavily annotated **`pg/SettingsBuilder.ipynb`** notebook, which turns a GUI
export into a runnable set of PowerGenome settings. If you are comfortable with
Switch but new to PowerGenome, the notebook doubles as a guided tour of every
PowerGenome setting this pipeline uses.

## Pipeline at a glance

1. **Set up** the conda environment and download ~10 GB of PowerGenome data
   (one time).
2. **Define your regions** on Sheet2 of `regions/hierarchy_withanalysis.xlsx`
   and generate the YAML with `regions/make_region_definitions.py`, then
   **load it into the PowerGenome GUI** and configure technologies, fuels, and
   planning years; export.
3. **Run `pg/SettingsBuilder.ipynb`** to combine your GUI export with the
   reference settings into a complete settings folder plus a matching
   resource-groups folder.
4. **Run `pg_to_switch.py`** to convert PowerGenome data into Switch input
   directories.
5. **Solve with Switch** from the `switch/` folder, locally or on your cluster.

Plan on roughly 25 GB of disk before you start generating model inputs, most of
it in `pg_data/`.

## 1. Set up software

You need git, a conda distribution
([Miniforge](https://conda-forge.org/download/) recommended), and a solver.
If you're new to VS Code or conda, [Appendix A](#appendix-a-step-by-step-install-walkthrough)
has a step-by-step walkthrough for this whole section.
`environment.yml` installs Gurobi, MOSEK, and HiGHS; Gurobi and MOSEK need
(free academic) licenses, while HiGHS works without one. Large models solve
much faster with a commercial barrier solver, so getting a MOSEK or Gurobi
academic license is worth it.

Run these commands in a terminal (VS Code: Terminal > New Terminal):

```bash
# clone the Switch-USA-PG-ReEDS repository and PowerGenome submodule
git clone https://github.com/REAM-lab/Switch-USA-PG-ReEDS --recurse-submodules
cd Switch-USA-PG-ReEDS

# update conda itself
conda update -y -n base -c conda-forge conda

# create the Switch/PowerGenome environment (takes a few minutes to solve)
conda env create -n switch-pg-reeds -f environment.yml

# activate the new environment
conda activate switch-pg-reeds

# install the bundled PowerGenome fork (v0.7 + ReEDS/Switch patches)
cd PowerGenome
pip install -e .
cd ..
```

The environment installs Switch 2.0.9 from conda-forge and pins Python 3.10 and
the package versions PowerGenome 0.7 needs (pandas 1.4, numpy 1.23, an older
PUDL, etc.) — don't "upgrade" packages inside this environment. The
`PowerGenome/` submodule points at the lab's patched fork
(`melek2/PowerGenome`, branch `switch-reeds`); `git pull --recurse-submodules`
keeps both in sync later.

Quick check that everything landed:

```bash
switch --version                      # 2.0.9
python -c "import powergenome; print(powergenome.__file__)"
```

## 2. Download PowerGenome data (one time)

```bash
python download_pg_data.py
```

This reads `pg_data.yml` and downloads everything the pipeline needs into
`pg_data/` (git-ignored): a "retro"-schema PUDL database (EIA plant and unit
data), the PowerGenome misc-tables database (ReEDS loads, ATB costs, fuel
prices), hourly wind/solar/offshore profiles and site maps produced with NREL's
reV tool, NREL distributed-PV data, and the patched resource-group folders that
describe candidate project areas. It also fetches
`pg/extra_inputs/load_adjustments_to2050.csv.zip` (hourly load-adjustment
profiles — US exports and load growth — through 2050) and finishes by writing `pg/settings/env.yml` with absolute paths
for your machine — so re-run it if you ever move the repository.

Two useful behaviors: a bare run re-downloads everything, but any command-line
words act as a filter, e.g. `python download_pg_data.py load_adjustments`
fetches just the entries whose destination contains that text. And any plain
`.zip` archives are expanded and deleted after download, except `.csv.zip`
files, which PowerGenome reads directly and which stay compressed.

Then apply announced near-term coal retirements (from Global Energy Monitor's
coal plant tracker, stored in `pg/extra_inputs/`) to the local EIA 860m data:

```bash
python update_coal_closures.py
```

## 3. Build your own study

### 3.1 Define your model regions

Region definition is the first step. You will need to write a
YAML with two keys: `model_regions` (your zone names) and
`region_aggregations` (which of the 134 ReEDS p-regions make up each zone) to 
be loaded into the GUI. You may also play around with the GUI's built-in region 
clustering options. If you want to define your own regions, you can use 
`regions/hierarchy_withanalysis.xlsx` Sheet2 to define your region breakdown. The 
current file contains a worked out example from Melek's 46-region study. Once 
you've defined your modeled regions in Sheet2, run `regions/make_region_definitions.py` 
to get your ready-to-use PowerGenome region-definition YAML. Singleton zones
are fine (`San_Diego: [p11]`), and BAs you leave unassigned are simply excluded
from the model (the script lists them) -- handy for e.g. WECC-only studies.
```bash
python regions/make_region_definitions.py          # Sheet2 -> regions/region_definitions.yml
python regions/make_region_definitions.py --map    # ... plus a colored map of the zones
```

### 3.2 Configure the rest in the PowerGenome GUI

Open <https://gschivley.github.io/PowerGenome-tools/web/>. On the **Regions**
tab, switch to Manual mode, paste your YAML, and click *Load from YAML*; you
can still refine assignments on the map before "Finalize Manual Regions". (The
GUI also offers automatic transmission-based clustering if you want a
machine-suggested aggregation to start from; export its YAML output and save
it with your study.) Then work through the remaining tabs: planning periods
and dollar year, existing-plant clustering, new-build ATB technologies, fuels,
optional RPS/CES policies, interconnection (this is where you click *Generate
Resource Group Files* to build the wind/solar cost tables for your zones), and
renewables clustering. Export everything as a ZIP.

The export contains seven settings `.yml` files, wind/solar cost tables
recomputed for your zone boundaries (`resource_groups_resource_groups/*.parquet`), 
and inter-zone transmission costs. Unzip it to `pg/powergenome_settings/`.

The GUI targets PowerGenome v0.8 while this pipeline runs v0.7, and it emits
only 7 of the 15 settings files `pg_to_switch.py` needs. That gap is
what the notebook addresses.

### 3.3 Go through `pg/SettingsBuilder.ipynb`

Open the notebook in the `switch-pg-reeds` environment and edit the three paths
in the Setup cell:

```python
REPO_ROOT           = Path("/path/to/your/clone")
GUI_SETTINGS_DIR    = REPO_ROOT / "pg" / "powergenome_settings" / "settings"
OUTPUT_SETTINGS_DIR = REPO_ROOT / "pg" / "settings_mystudy"   # any settings_<name>
```

Then run it top to bottom, reading as you go — each section explains what the
file controls, what the notebook takes from your GUI export versus the
reference, and which knobs you might change (renewable-site clustering,
retirement ages, transmission limits, time sampling, ...). Along the way it:

- translates GUI v0.8 parameter names to the v0.7 names PowerGenome expects;
- builds `pg/resource_groups_<name>/` from the downloaded reference groups with
  your GUI's zone-specific wind/solar tables swapped in, patches broken file
  references, and validates that PowerGenome can actually load every group;
- remaps everything keyed by p-region (fuel regions, cost multipliers,
  capacity reserves) onto your zones;
- registers your case in `pg/extra_inputs/scenario_inputs.csv` and
  `scenario_management.yml` so the time sampling, planning years, and case id
  stay consistent (the auto-add cell shows its plan first; set
  `APPLY_CHANGES = True` there to write it) (see the notes on the scenario system in section 11 of the
  notebook);
- the notebook ends with a printed `pg_to_switch.py` command for your case.

### 3.4 Generate Switch inputs

```bash
python pg_to_switch.py pg/settings_mystudy switch/in --case-id <case> [--year YYYY ...]
```

Repeat `--case-id`/`--year` for multiple cases or years; if you omit them, you will build
everything defined in `scenario_inputs.csv` (not recommended). With several years,
 the default is one multi-year foresight model (inputs land in `switch/in/foresight/<case>/`);
add `--myopic` for separate single-year models (`switch/in/<year>/<case>/`) that chain investment decisions forward through `study_modules.prepare_next_stage`.

After writing each model directory, `pg_to_switch.py` automatically runs
`adjust/clean_inputs.py` (configured in the settings' `switch.yml`), which
enriches `gen_info.csv` with EIA unit details, fills geothermal capacity caps
and waste-biomass supply curves from ReEDS data, and fixes a few
aggregation-related infeasibilities. It also writes `switch/in/scenarios_<case>.txt`
files containing ready-made solve arguments for each case.

### 3.5 Solve with Switch

Solve from inside `switch/` — that's where `modules.txt` and `options.txt`
live, and Switch picks them up from the working directory:

```bash
cd switch
switch solve --inputs-dir in/2035/<case> --outputs-dir out/2035/<case>
```

or run a whole case (all years, with myopic chaining handled for you) from the
generated scenario file:

```bash
switch solve-scenarios --scenario-list in/scenarios_<case>.txt
```

`modules.txt` uses standard Switch 2.0.9 modules. `options.txt` sets MOSEK
barrier by default and contains tested option strings for Gurobi, HiGHS, and
COPT to swap in. `switch/study_modules/` holds extensions developed by Dr. Matthias Fripp
(regional carbon and RPS policies, planning reserves, capacity limits, infeasibility
diagnosis, ...) you can add via `--include-module study_modules.<name>` or by
listing them in `modules.txt`.

## Repository map

| Path | What it is |
| --- | --- |
| `pg/SettingsBuilder.ipynb` | GUI export → complete PowerGenome settings; the core of the workflow |
| `pg/settings/` | Reference settings (original repo's settings which use PG v0.7) that the notebook uses as its skeleton |
| `pg/settings_AQ/`, `pg/resource_groups_AQ/` | Frozen notebook outputs for the 46-zone AQ study (worked example) |
| `pg/powergenome_settings_46regions/` | The GUI export behind that example |
| `pg/extra_inputs/` | Shared CSVs: scenario definitions, emission policies, transmission costs/limits, plant→region map, ... |
| `pg_data.yml`, `download_pg_data.py` | Manifest and downloader for external data (`pg_data/`, git-ignored) |
| `pg_to_switch.py`, `conversion_functions.py` | PowerGenome → Switch input conversion |
| `adjust/` | Post-conversion input fixes; `clean_inputs.py` runs automatically, the rest are the original repo's scripts (disabled) |
| `switch/` | `modules.txt`, `options.txt`, optional `study_modules/`, and (after setup) `in/`, `out/` |
| `regions/` | Region-definition kit: `hierarchy_withanalysis.xlsx` (plan zones on Sheet2) and `make_region_definitions.py` (Sheet2 → GUI-ready YAML, with validation and an optional map) |
| `make_*.py`, `update_coal_closures.py`, `patch_pg_resource_groups.py` | Scripts that created/refresh the data in `pg/extra_inputs/` and on the download server (each script's docstring and `pg_data.yml` document the sources) |
| `compare_switch_inputs.py`, `switch/summarize_inputs.py` | Debugging helpers for comparing/summarizing generated inputs |

## Appendix A: step-by-step install walkthrough

These are the step-by-step instructions from the original repository,
kept for anyone new to VS Code or conda. The actual commands (fork, clone,
environment creation, PowerGenome install) live in [section 1](#1-set-up-software)
-- run those; this appendix covers everything around them.

### A.1 Install VS Code and Python extensions

We assume you are using the Visual Studio Code (VS Code) text editor to view and
edit code and data files and run Switch. You can use a different text editor
(and terminal app) if you like, but it should be capable of doing
programming-oriented tasks, like quickly adjusting the indentation of many lines
in a text file. If you prefer, you can also open the .csv data files directly in
your spreadsheet software instead of using VS Code.

Download and install the VS Code text editor from https://code.visualstudio.com/.

If you need more information on installing VS Code, see
https://code.visualstudio.com/docs/setup/setup-overview. (On a Mac you may need
to double-click on the downloaded zip file to uncompress it, then use the Finder
to move the “Visual Studio Code” app from your download folder to your
Applications folder.)

If you'd like a quick introduction to VS Code, see
https://code.visualstudio.com/docs.

Launch Visual Studio Code from the Start menu (Windows) or Applications folder
(Mac). You can choose a color theme and/or work your way through the “Get
Started” steps (it’s a scrollable list), or you can skip them if you don’t want
to do that now.

Follow these steps to install the Python extension for VS Code:

- Click on the Extensions icon on the Activity Bar on the left side of the
  Visual Studio Code window (or choose View > Extensions from the menu). The
  icon looks like four squares.
- This will open the Extensions pane on the left side of the window. Type
  “Python” in the search box, then click on “Install” next to the Python
  extension that lists Microsoft as the developer:
- After installing the Python extension, you will see a “Get started with Python
  development” tab and a “Get started with Jupyter Notebooks” tab. You can close
  these.

Follow these steps to install two more extensions that will be useful. These are
optional, but they make it easier to read and edit data stored in text files,
such as the .csv files used by Switch:

- Type “rainbow csv” in the search box in the Extensions pane, then click on
  “Install” next to the Rainbow CSV extension (this is optional, but makes it
  easier to read and edit data stored in text files, such as the .csv files used
  by Switch):
- Type “excel viewer” in the search box, then click to install the Excel Viewer
  extension (this is also optional, but gives a nice grid view of .csv files):

### A.2 Install a conda distribution (Miniforge)

We recommend that you install Miniforge for your platform following the
instructions below. If you already have Miniforge, Miniconda or Anaconda, you
can skip ahead to the next section. 

#### Windows

Download and run the Miniforge installer from
[https://conda-forge.org/download/]. You may ignore the options to "Add
Miniforge3 to my PATH environment variable" and "Register Miniforge3 as my
default Python".

After installing Miniforge, open VS Code, then choose File > Open Folder... and
choose your home folder, `C:\Users\<yourname>`. Then choose Terminal > New
Terminal, which will open a command prompt in your home folder. Then type these
commands in the terminal pane. These will make the conda environment manager
available within the command line environment:

```
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
.\miniforge3\condabin\conda init --all
```

Then close the terminal pane by clicking the trash can icon next to the name of
the terminal on the right side (you may need to hover your cursor over the name
to get it to appear).

#### Linux/macOS

Miniforge does not have a graphical installer for Linux and macOS. The easiest
way to insall on these platforms is to open VS Code, choose Terminal > New
Terminal, then run the command below. This will download and run the text-based
installer. 

```
curl -L -O "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-$(uname)-$(uname -m).sh" && bash Miniforge3-$(uname)-$(uname -m).sh -u && rm Miniforge3-$(uname)-$(uname -m).sh
```

When prompted, say `yes` to the option to "update your shell profile to
automatically initialize conda".

After installation finishes, type `exit` to close the VS Code terminal pane.

If the `curl` command above doesn't work, you could instead follow the
installation instructions at [https://conda-forge.org/download/].

On macOS, if you prefer a graphical installer instead of the text-based
installer above, you could instead install Miniconda from
[https://www.anaconda.com/docs/getting-started/miniconda/install]. Licensing for
Miniconda is more restrictive than Miniforge and you will need to create an
Anaconda account and receive commercial emails (at least until you unsubscribe).
Or you could avoid the login and emails by installing a Miniconda .pkg file from
[https://repo.anaconda.com/miniconda/].

### A.3 Point VS Code at the environment

Choose File > Open Folder... and open your clone of this repository (you can
repeat this step anytime you want to work with the repository in the future).
Open a terminal pane with Terminal > New Terminal and run the commands from
[section 1](#1-set-up-software) if you haven't yet. Then set VS Code to use the
switch-pg-reeds conda environment for any future work in this directory:

- Press shift-ctrl-P (Windows) or shift-command-P (Mac).
- Choose `Python: Select Interpreter`.
- Select the switch-pg-reeds environment.

If no environments appear when you choose `Python: Select Interpreter`, go to
File > Preferences > Settings (on Windows) or Code > Settings... > Settings (on
macOS), then search for "locator" and change `Python: Locator` from "native" to
"js". Then try the `Python: Select Interpreter` command again.

## Appendix B: how the PowerGenome scenario system works

Original Repo's explanation of the settings-management system, lightly edited. It
describes the reference folder `pg/settings/`, but the same mechanics apply to
any `pg/settings_<name>/` folder the notebook generates; the notebook's
section 11 walks through the same system with worked examples.

`pg/settings/` holds the settings used for all scenarios in this study in a
collection of `*.yml` files. In addition to these, tabular data is stored in
`*.csv` files. The location of the .csv files and the specific files to use for
the study are identified in `extra_inputs.yml`. The location should be a
subdirectory (currently `extra_inputs`) at the same level as the `settings`
folder that holds the .yml files. One special .csv file, identified by the
`scenario_definitions_fn` setting (currently
`pg/extra_inputs/scenario_inputs.csv`), defines all the cases available and
identifies named groups of settings to use for various aspects of the model for
each one. Each setting defined in the scenario definitions csv turns flags on
and off in the `settings_management` key (in
`pg/settings/scenario_management.yml`). These in turn override specific keys in
all the *.yml files with new values reflecting the flag setting.

Currently, the most useful flag is `time_series`, which can be all 7 years of
data (case ID `p1`), 4 sample weeks (case IDs `s4x5` and `s4x5_flat`) or 20x1 sample
days (case ID `s20x1`, `s20x1_flat` and `s20x1_decarb`). Cases ending with
`_flat` have no load growth, and cases with `_decarb` have deep decarbonization
($200 national carbon tax).
