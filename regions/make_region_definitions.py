"""
Generate PowerGenome region-definition YAML from hierarchy_withanalysis.xlsx.

Reads Sheet2 of the workbook in this folder -- column A (`region_name`) and
column C (`BAs (comma sep)`) -- and writes a YAML file with `model_regions`
and `region_aggregations`, ready to paste into the PowerGenome GUI
(https://gschivley.github.io/PowerGenome-tools/web/, Regions tab -> Manual
mode -> "Load from YAML").

Workflow: duplicate Sheet2 (or edit it in place), assign each region a name
in column A and its ReEDS balancing areas in column C (e.g. "p63, p64"),
then run this script from the repository root:

    python regions/make_region_definitions.py                  # -> regions/region_definitions.yml
    python regions/make_region_definitions.py --map            # ... plus a colored map of the zones
    python regions/make_region_definitions.py --print          # also print the YAML for copy-paste
    python regions/make_region_definitions.py --xlsx my.xlsx --sheet Sheet2 -o my_regions.yml

Before writing, the script validates the plan against the 134 BAs listed on
the workbook's Hierarchy sheet: unknown or misspelled BA ids, BAs assigned to
more than one region, duplicate region names, and region names that are not
safe identifiers (letters/digits/underscore -- they become PowerGenome region
names, folder names, and CSV columns) are all reported. BAs left unassigned
are listed as a warning but allowed: they are simply excluded from the model,
which is how you set up e.g. a WECC-only study.

The --map option needs geopandas and matplotlib (both in the switch-pg-reeds
environment) and the ReEDS shapefile at pg/extra_inputs/US_PCA_region/.
"""

import argparse
import re
import sys
from pathlib import Path

import openpyxl

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
DEFAULT_XLSX = HERE / "hierarchy_withanalysis.xlsx"
DEFAULT_OUT = HERE / "region_definitions.yml"
SHAPEFILE = REPO_ROOT / "pg" / "extra_inputs" / "US_PCA_region" / "US_PCA_region.shp"

NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")


def p_num(p):
    return int(p.lstrip("p"))


def norm_ba(token):
    """'P63', ' p63 ', or '63' -> 'p63'."""
    t = str(token).strip().lower()
    if t and not t.startswith("p"):
        t = "p" + t
    return t


def read_workbook(xlsx, sheet):
    wb = openpyxl.load_workbook(xlsx, read_only=True, data_only=True)
    if sheet not in wb.sheetnames:
        sys.exit(f"ERROR: sheet {sheet!r} not found in {xlsx} (has: {wb.sheetnames})")

    # known BAs (and their states, for the summary) from the Hierarchy sheet
    known, states = set(), {}
    if "Hierarchy" in wb.sheetnames:
        for row in wb["Hierarchy"].iter_rows(min_row=2, max_col=6, values_only=True):
            if row[0]:
                ba = norm_ba(row[0])
                known.add(ba)
                states[ba] = row[5]  # column F = st
    if not known:  # fall back if someone deleted the Hierarchy sheet
        known = {f"p{i}" for i in range(1, 135)}

    # region plan from columns A and C of the chosen sheet
    regions = []  # list of (name, [bas]) in sheet order
    for i, row in enumerate(wb[sheet].iter_rows(min_col=1, max_col=3, values_only=True), start=1):
        name, _, bas = (row + (None,) * 3)[:3]
        if name is None and bas is None:
            continue
        name = str(name).strip() if name is not None else ""
        if i == 1 and name.lower() in ("region_name", "region", "name"):
            continue  # header row
        bas = [norm_ba(b) for b in str(bas or "").split(",") if str(b).strip()]
        regions.append((name, bas, i))
    if not regions:
        sys.exit(f"ERROR: no region rows found on sheet {sheet!r}.")
    return regions, known, states


def validate(regions, known):
    errors, warnings, assigned = [], [], {}
    seen_names = set()
    for name, bas, rownum in regions:
        where = f"(sheet row {rownum})"
        if not name:
            errors.append(f"row {rownum} has BAs but no region name")
            continue
        if name in seen_names:
            errors.append(f"region name {name!r} appears more than once {where}")
        seen_names.add(name)
        if not NAME_RE.match(name):
            errors.append(
                f"region name {name!r} is not a safe identifier {where} -- "
                "use only letters, digits, and underscores"
            )
        if not bas:
            warnings.append(f"region {name!r} has no BAs in column C {where}")
        for ba in bas:
            if ba not in known:
                errors.append(f"unknown BA {ba!r} in region {name!r} {where}")
            elif ba in assigned:
                errors.append(f"{ba} assigned to both {assigned[ba]!r} and {name!r} {where}")
            else:
                assigned[ba] = name
    unassigned = sorted(known - set(assigned), key=p_num)
    if unassigned:
        warnings.append(
            f"{len(unassigned)} of {len(known)} BAs are unassigned and will be "
            f"EXCLUDED from the model: {', '.join(unassigned)}"
        )
    return errors, warnings, assigned


def to_yaml(regions):
    lines = ["model_regions:"]
    for name in sorted({name for name, _, _ in regions}):
        lines.append(f"- {name}")
    lines.append("region_aggregations:")
    for name, bas, _ in regions:
        lines.append(f"  {name}:")
        for ba in sorted(bas, key=p_num):
            lines.append(f"  - {ba}")
    return "\n".join(lines) + "\n"


def summarize(regions, states):
    print(f"{len(regions)} regions on the sheet:")
    for name, bas, _ in sorted(regions):
        st = sorted({str(states.get(b, "?")) for b in bas})
        print(f"  {name:<32} {len(bas):>3} BAs  [{', '.join(st)}]")


def draw_map(assigned, out_png, title):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import geopandas as gpd
        import matplotlib.pyplot as plt
        from matplotlib import colormaps
    except ImportError as e:
        print(f"--map skipped: {e}. Run inside the switch-pg-reeds environment.")
        return
    if not SHAPEFILE.exists():
        print(f"--map skipped: shapefile not found at {SHAPEFILE}")
        return

    gdf = gpd.read_file(SHAPEFILE)
    gdf["zone"] = gdf["rb"].map(assigned)
    zones = sorted(z for z in gdf["zone"].dropna().unique())
    palette = (
        list(colormaps["tab20"].colors)
        + list(colormaps["tab20b"].colors)
        + list(colormaps["tab20c"].colors)
    )
    color = {z: palette[i % len(palette)] for i, z in enumerate(zones)}

    fig, ax = plt.subplots(figsize=(20, 12))
    gdf.plot(ax=ax, color=[color.get(z, "#eeeeee") for z in gdf["zone"]],
             edgecolor="white", linewidth=0.4)
    dissolved = gdf.dissolve("zone")
    dissolved.boundary.plot(ax=ax, color="black", linewidth=1.0)
    for z, geom in dissolved.geometry.items():
        pt = geom.representative_point()
        ax.annotate(z, (pt.x, pt.y), ha="center", va="center", fontsize=7,
                    fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75))
    for _, row in gdf.iterrows():
        pt = row.geometry.representative_point()
        ax.annotate(row["rb"], (pt.x, pt.y), ha="center", va="center",
                    fontsize=5, color="#333333",
                    xytext=(0, -9), textcoords="offset points")
    ax.set_axis_off()
    ax.set_title(title, fontsize=14)
    fig.savefig(out_png, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out_png}")


def main():
    ap = argparse.ArgumentParser(
        description="Build region-definition YAML for the PowerGenome GUI from the region-planning spreadsheet."
    )
    ap.add_argument("--xlsx", type=Path, default=DEFAULT_XLSX, help="workbook to read")
    ap.add_argument("--sheet", default="Sheet2", help="sheet with region_name (col A) and BAs (col C)")
    ap.add_argument("-o", "--out", type=Path, default=DEFAULT_OUT, help="YAML file to write")
    ap.add_argument("--map", action="store_true", help="also draw a colored map of the zones")
    ap.add_argument("--print", action="store_true", dest="print_yaml",
                    help="also print the YAML to the terminal for copy-paste")
    args = ap.parse_args()

    regions, known, states = read_workbook(args.xlsx, args.sheet)
    errors, warnings, assigned = validate(regions, known)

    summarize(regions, states)
    for w in warnings:
        print(f"\nWARNING: {w}")
    for e in errors:
        print(f"\nERROR: {e}")
    if errors:
        sys.exit(f"\n{len(errors)} error(s) found -- fix the spreadsheet and rerun.")

    yaml_text = to_yaml(regions)
    args.out.write_text(yaml_text)
    print(f"\nwrote {args.out}  ({len(regions)} regions, {len(assigned)} of {len(known)} BAs assigned)")
    print("Paste its contents into the GUI: Regions tab -> Manual mode -> Load from YAML.")

    if args.print_yaml:
        print("\n" + yaml_text)
    if args.map:
        draw_map(assigned, args.out.with_suffix("").as_posix() + "_map.png",
                 f"{args.out.name}: {len(regions)} zones")


if __name__ == "__main__":
    main()