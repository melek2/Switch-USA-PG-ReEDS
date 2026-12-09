# Switch-USA-PG-ReEDS: REAM Lab edition

This repository builds [Switch](https://switch-model.org/) capacity-expansion
models of the continental US from [PowerGenome](https://github.com/PowerGenome/PowerGenome)
data, using NREL ReEDS balancing areas (134 "p-regions") as the building blocks.
You choose how to aggregate those p-regions into model zones, and the pipeline
produces a complete set of Switch inputs for your aggregation: existing and
new-build generators, wind and solar sites clustered from hundreds of thousands
of candidate project areas, hourly profiles for the 2007–2013 historical weather
years, loads, fuels, transmission, and policies.

This is the REAM Lab's adaptation of
[switch-model/Switch-USA-PG-ReEDS](https://github.com/switch-model/Switch-USA-PG-ReEDS)
by Matthias Fripp and Greg Schivley. The main additions are a workflow for
defining **your own model regions** with the
[PowerGenome GUI](https://powergenome.github.io/PowerGenome-tools/web/) and the
annotated **`pg/SettingsBuilder.ipynb`** notebook, which turns a GUI export into
a runnable set of PowerGenome settings. If you are comfortable with Switch but
new to PowerGenome, the notebook also serves as a guided tour of every
PowerGenome setting this pipeline uses.

## Contents

- [Pipeline at a glance](#pipeline-at-a-glance)
- [1. Set up software](#1-set-up-software)
- [2. Download PowerGenome data (one time)](#2-download-powergenome-data-one-time)
- [3. Build your own study](#3-build-your-own-study)
- [Repository map](#repository-map)
- [Appendix A: step-by-step install walkthrough](#appendix-a-step-by-step-install-walkthrough)
- [Appendix B: how the PowerGenome scenario system works](#appendix-b-how-the-powergenome-scenario-system-works)

## Pipeline at a glance

1. **Set up** the conda environment and download about 10 GB of PowerGenome
   data (one time).
2. **Define your regions** on Sheet2 of `regions/hierarchy_withanalysis.xlsx`
   and generate the YAML with `regions/make_region_definitions.py`. Then
   **load it into the PowerGenome GUI**, configure technologies, fuels, and
   planning years, and export.
3. **Run `pg/SettingsBuilder.ipynb`** to combine your GUI export with the
   reference settings into a complete settings folder and a matching
   resource-groups folder.
4. **Run `pg_to_switch.py`** to convert PowerGenome data into Switch input
   directories.
5. **Solve with Switch** from the `switch/` folder, locally or on your cluster.

Plan on roughly 25 GB of disk space before you start generating model inputs,
most of it in `pg_data/`.

## 1. Set up software

You need git, a conda distribution
([Miniforge](https://conda-forge.org/download/) recommended), and a solver.
If you are new to VS Code or conda, [Appendix A](#appendix-a-step-by-step-install-walkthrough)
has a step-by-step walkthrough for this whole section.
`environment.yml` installs Gurobi, MOSEK, and HiGHS. Gurobi and MOSEK need
licenses (free for academics); HiGHS works without one. Large models solve
much faster with a commercial barrier solver, so a MOSEK or Gurobi academic
license is worth getting.

Run the commands below in a terminal (VS Code: Terminal > New Terminal). They
clone this repository with its PowerGenome submodule, update conda, create and
activate the `switch-pg-reeds` environment (solving it takes a few minutes),
and install the bundled PowerGenome fork (v0.7 plus ReEDS/Switch patches).

```bash
git clone https://github.com/REAM-lab/Switch-USA-PG-ReEDS --recurse-submodules
cd Switch-USA-PG-ReEDS

conda update -y -n base -c conda-forge conda
conda env create -n switch-pg-reeds -f environment.yml
conda activate switch-pg-reeds

cd PowerGenome
pip install -e .
cd ..
```

The environment installs Switch 2.0.9 from conda-forge and pins Python 3.10 and
the package versions PowerGenome 0.7 needs (pandas 1.4, numpy 1.23, an older
PUDL, and so on). Do not upgrade packages inside this environment. The
`PowerGenome/` submodule points at the lab's patched fork
(`melek2/PowerGenome`, branch `switch-reeds`); `git pull --recurse-submodules`
keeps both in sync later.

To check the installation, run the two commands below. The first should print
2.0.9, and the second should print a path inside the `PowerGenome/` folder.

```bash
switch --version
python -c "import powergenome; print(powergenome.__file__)"
```

## 2. Download PowerGenome data (one time)

```bash
python download_pg_data.py
```

This reads `pg_data.yml` and downloads everything the pipeline needs into
`pg_data/` (git-ignored): a "retro"-schema PUDL database (EIA plant and unit
data), the PowerGenome misc-tables database (ReEDS loads, ATB costs, fuel
prices), hourly wind, solar, and offshore profiles and site maps produced with
NREL's reV tool, NREL distributed-PV data, and the patched resource-group
folders that describe candidate project areas. It also fetches
`pg/extra_inputs/load_adjustments_to2050.csv.zip` (hourly load-adjustment
profiles for US exports and load growth through 2050). It finishes by writing
`pg/settings/env.yml` with absolute paths for your machine, so re-run it if you
move the repository.

Two behaviors are worth knowing. A bare run downloads everything again, but any
command-line words act as a filter: `python download_pg_data.py load_adjustments`
fetches only the entries whose destination contains that text. Plain `.zip`
archives are expanded and deleted after download, except `.csv.zip` files,
which PowerGenome reads directly and which stay compressed.

Then apply announced near-term coal retirements (from Global Energy Monitor's
coal plant tracker, stored in `pg/extra_inputs/`) to the local EIA 860m data:

```bash
python update_coal_closures.py
```

## 3. Build your own study

### 3.1 Define your model regions

Region definition is the first step. The GUI needs a YAML with two keys:
`model_regions` (your zone names) and `region_aggregations` (which of the 134
ReEDS p-regions make up each zone). You can also use the GUI's built-in
region-clustering options. To define your own regions, enter your region
breakdown on Sheet2 of `regions/hierarchy_withanalysis.xlsx`. The file
currently contains a worked example from Melek's 46-region study. Once Sheet2
is ready, run `regions/make_region_definitions.py` to produce a ready-to-use
PowerGenome region-definition YAML. Single-BA zones are fine
(`San_Diego: [p11]`), and BAs you leave unassigned are excluded from the model
(the script lists them), which is useful for WECC-only studies, for example.

The first command below writes `regions/region_definitions.yml` from Sheet2.
The second does the same and also draws a colored map of the zones.

```bash
python regions/make_region_definitions.py
python regions/make_region_definitions.py --map
```

### 3.2 Configure the rest in the PowerGenome GUI

Open <https://powergenome.github.io/PowerGenome-tools/web/>. On the **Regions**
tab, switch to Manual mode, paste your YAML, and click *Load from YAML*. You
can still refine assignments on the map before "Finalize Manual Regions". (The
GUI also offers automatic transmission-based clustering if you want a
machine-suggested aggregation to start from; export its YAML output and save
it with your study.) Then work through the remaining tabs: planning periods
and dollar year, existing-plant clustering, new-build ATB technologies, fuels,
optional RPS/CES policies, interconnection (where you click *Generate Resource
Group Files* to build the wind and solar cost tables for your zones), and
renewables clustering. Export everything as a ZIP.

The export contains seven settings `.yml` files, wind and solar cost tables
recomputed for your zone boundaries (`resource_groups_resource_groups/*.parquet`),
and inter-zone transmission costs. Unzip it to `pg/powergenome_settings/`.

The GUI emits only 7 of the 15 settings files `pg_to_switch.py` needs, and it
targets a newer PowerGenome than the v0.7 this pipeline runs. The notebook
closes that gap. It was written against the March 2026 GUI, which used
PowerGenome v0.8 parameter names. The live GUI now targets v0.10, so a new
export may contain settings the notebook does not yet translate.

### 3.3 Go through `pg/SettingsBuilder.ipynb`

Open the notebook in the `switch-pg-reeds` environment and check the paths in
the Setup cell. `REPO_ROOT` is detected automatically. By default,
`GUI_SETTINGS_DIR` points at the 46-region example export that ships with the
repository, so change it to point at your own export:

```python
GUI_SETTINGS_DIR    = REPO_ROOT / "pg" / "powergenome_settings" / "settings"
OUTPUT_SETTINGS_DIR = REPO_ROOT / "pg" / "my_settings"
```

`OUTPUT_SETTINGS_DIR` can stay `my_settings` (the default) or be any
`settings_<name>`.

Then run the notebook top to bottom, reading as you go. Each section explains
what the file controls, what the notebook takes from your GUI export versus the
reference, and which settings you might change (renewable-site clustering,
retirement ages, transmission limits, time sampling, and others). Along the
way, the notebook:

- translates GUI v0.8 parameter names to the v0.7 names PowerGenome expects;
- builds `pg/my_resource_groups/` (or `pg/resource_groups_<name>/` for a
  `settings_<name>` output folder) from the downloaded reference groups with
  your GUI's zone-specific wind and solar tables swapped in, patches broken
  file references, and validates that PowerGenome can load every group;
- remaps everything keyed by p-region (fuel regions, cost multipliers,
  capacity reserves) onto your zones;
- registers your case in `pg/extra_inputs/scenario_inputs.csv` and
  `scenario_management.yml` so the time sampling, planning years, and case ID
  stay consistent (the auto-add cell shows its plan first; set
  `APPLY_CHANGES = True` there to write it; see the notes on the scenario
  system in section 11 of the notebook);
- prints a `pg_to_switch.py` command for your case at the end.

### 3.4 Generate Switch inputs

```bash
python pg_to_switch.py pg/my_settings switch/in --case-id <case> --year YYYY
```

Repeat `--case-id` and `--year` for multiple cases or years. If you omit them,
the script builds everything defined in `scenario_inputs.csv` (not
recommended). With several years, the default is one multi-year foresight
model (inputs go to `switch/in/foresight/<case>/`). Add `--myopic` for separate
single-year models (`switch/in/<year>/<case>/`) that chain investment decisions
forward through `study_modules.prepare_next_stage`.

After writing each model directory, `pg_to_switch.py` runs
`adjust/clean_inputs.py` (which the notebook registers in your settings'
`switch.yml`). That script enriches `gen_info.csv` with EIA unit details, fills
geothermal capacity caps and waste-biomass supply curves from ReEDS data, and
fixes a few aggregation-related infeasibilities. `pg_to_switch.py` also writes
a scenario file with ready-made solve arguments for each case:
`switch/in/scenarios_<case>_foresight.txt` for a foresight model, or
`switch/in/scenarios_<case>.txt` with `--myopic`.

### 3.5 Solve with Switch

Solve from inside `switch/`. That is where `modules.txt` and `options.txt`
live, and Switch reads them from the working directory. For a foresight model:

```bash
cd switch
switch solve --inputs-dir in/foresight/<case> --outputs-dir out/foresight/<case>
```

For a single year of a myopic case, replace `foresight` with the year (for
example `in/2035/<case>`). You can also run a whole case from the generated
scenario file, which handles myopic chaining for you:

```bash
switch solve-scenarios --scenario-list in/scenarios_<case>_foresight.txt
```

`modules.txt` uses standard Switch 2.0.9 modules. `options.txt` sets MOSEK
barrier by default and contains tested option strings for Gurobi, HiGHS, and
COPT to swap in. `switch/study_modules/` holds extensions developed by
Dr. Matthias Fripp (regional carbon and RPS policies, planning reserves,
capacity limits, infeasibility diagnosis, and others). Add them with
`--include-module study_modules.<name>` or by listing them in `modules.txt`.

## Repository map

| Path | What it is |
| --- | --- |
| `pg/SettingsBuilder.ipynb` | GUI export → complete PowerGenome settings; the core of the workflow |
| `pg/settings/` | Reference settings (the original repository's settings, which use PowerGenome v0.7) that the notebook uses as its skeleton |
| `pg/powergenome_settings_46regions/` | Example GUI export from the 46-region study; the notebook's default input |
| `pg/extra_inputs/` | Shared CSVs: scenario definitions, emission policies, transmission costs and limits, plant→region map, and others |
| `pg_data.yml`, `download_pg_data.py` | Manifest and downloader for external data (`pg_data/`, git-ignored) |
| `pg_to_switch.py`, `conversion_functions.py` | PowerGenome → Switch input conversion |
| `adjust/` | Post-conversion input fixes; `clean_inputs.py` runs automatically, and the rest are the original repository's scripts (disabled) |
| `switch/` | `modules.txt`, `options.txt`, optional `study_modules/`, and (after setup) `in/` and `out/` |
| `regions/` | Region-definition kit: `hierarchy_withanalysis.xlsx` (plan zones on Sheet2) and `make_region_definitions.py` (Sheet2 → GUI-ready YAML, with validation and an optional map) |
| `make_*.py`, `update_coal_closures.py`, `patch_pg_resource_groups.py` | Scripts that created or refresh the data in `pg/extra_inputs/` and on the download server (each script's docstring and `pg_data.yml` document the sources) |
| `compare_switch_inputs.py`, `switch/summarize_inputs.py` | Debugging helpers for comparing and summarizing generated inputs |

## Appendix A: step-by-step install walkthrough

These are the step-by-step instructions from the original repository, kept for
anyone new to VS Code or conda. The actual commands (clone, environment
creation, PowerGenome install) are in [section 1](#1-set-up-software). Run
those; this appendix covers everything around them.

### A.1 Install VS Code and Python extensions

We assume you are using the Visual Studio Code (VS Code) text editor to view and
edit code and data files and run Switch. You can use a different text editor
(and terminal app) if you like, but it should be capable of doing
programming-oriented tasks, like quickly adjusting the indentation of many lines
in a text file. If you prefer, you can also open the .csv data files directly in
your spreadsheet software instead of using VS Code.

Download and install the VS Code text editor from <https://code.visualstudio.com/>.

If you need more information on installing VS Code, see
<https://code.visualstudio.com/docs/setup/setup-overview>. (On a Mac you may need
to double-click on the downloaded zip file to uncompress it, then use the Finder
to move the "Visual Studio Code" app from your download folder to your
Applications folder.)

If you'd like a quick introduction to VS Code, see
<https://code.visualstudio.com/docs>.

Launch Visual Studio Code from the Start menu (Windows) or Applications folder
(Mac). You can choose a color theme and/or work your way through the "Get
Started" steps (it's a scrollable list), or you can skip them if you don't want
to do that now.

Follow these steps to install the Python extension for VS Code:

- Click on the Extensions icon on the Activity Bar on the left side of the
  Visual Studio Code window (or choose View > Extensions from the menu). The
  icon looks like four squares.
- This will open the Extensions pane on the left side of the window. Type
  "Python" in the search box, then click on "Install" next to the Python
  extension that lists Microsoft as the developer.
- After installing the Python extension, you will see a "Get started with Python
  development" tab and a "Get started with Jupyter Notebooks" tab. You can close
  these.

Follow these steps to install two more extensions. These are optional, but they
make it easier to read and edit data stored in text files, such as the .csv
files used by Switch:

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
<https://conda-forge.org/download/>. You may ignore the options to "Add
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
way to install on these platforms is to open VS Code, choose Terminal > New
Terminal, then run the command below. This will download and run the text-based
installer.

```
curl -L -O "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-$(uname)-$(uname -m).sh" && bash Miniforge3-$(uname)-$(uname -m).sh -u && rm Miniforge3-$(uname)-$(uname -m).sh
```

When prompted, say `yes` to the option to "update your shell profile to
automatically initialize conda".

After installation finishes, type `exit` to close the VS Code terminal pane.

If the `curl` command above doesn't work, you could instead follow the
installation instructions at <https://conda-forge.org/download/>.

On macOS, if you prefer a graphical installer instead of the text-based
installer above, you could instead install Miniconda from
<https://www.anaconda.com/docs/getting-started/miniconda/install>. Licensing for
Miniconda is more restrictive than Miniforge and you will need to create an
Anaconda account and receive commercial emails (at least until you unsubscribe).
Or you could avoid the login and emails by installing a Miniconda .pkg file from
<https://repo.anaconda.com/miniconda/>.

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

This is the original repository's explanation of the settings-management
system, lightly edited. It describes the reference folder `pg/settings/`, but
the same mechanics apply to any settings folder the notebook generates. Section
11 of the notebook walks through the same system with worked examples.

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
