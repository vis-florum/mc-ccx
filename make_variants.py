#!/usr/bin/env python3
import argparse, json, os, random, re, csv
from pathlib import Path

from variant_defs import INP_DIR, X_CENTERS_NOM, Y_CENTERS_NOM, TEMPLATE_INP, LOG_JSON, LOG_CSV, X_RANGE, Y_RANGE


# ----------------------------------------------------------------------
ORI_HDR_RE = re.compile(r"^\s*\*Orientation\s*,", re.IGNORECASE)
NAME_RE    = re.compile(r"name\s*=\s*([^,\s]+)", re.IGNORECASE)
SYS_RE     = re.compile(r"system\s*=\s*([^,\s]+)", re.IGNORECASE)
ORI_IDX_RE = re.compile(r"(\d+)")  # captures the number in Ori-1 etc.

def load_lines(p: Path):
    with p.open("r") as f: return f.readlines()

def write_lines(p: Path, lines):
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w") as f: f.writelines(lines)

def pick_positions(n_variants, seed=None):
    rng = random.Random(seed)
    variants = []  # list of dicts: {1:(x,y),...,5:(x,y)}
    for _ in range(n_variants):
        pos = {}
        for k in range(1, 6):
            x_nom = X_CENTERS_NOM[k]
            y_nom = Y_CENTER_NOM[k]
            x = rng.uniform(x_nom - X_RANGE/2, x_nom + X_RANGE/2)
            y = rng.uniform(y_nom - Y_RANGE/2, y_nom + Y_RANGE/2)
            # round for readability; keep float for formatting
            pos[k] = (round(x, 6), round(y, 6))
        variants.append(pos)
    return variants

def replace_orientations(lines, positions):
    """
    positions: dict {1:(x,y),...,5:(x,y)} used for CYLINDRICAL Ori-<n>
    Replaces the next line with 6 floats: x1,y1,z1,x2,y2,z2 -> set x1,y1,x2,y2 to (x,y).
    """
    out = []
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        if ORI_HDR_RE.match(line):
            name_m = NAME_RE.search(line)
            sys_m  = SYS_RE.search(line)
            out.append(line)  # keep header unchanged
            i += 1
            if i < n:
                vec_line = lines[i]
            else:
                break

            if name_m and sys_m and sys_m.group(1).strip().upper().startswith("CYLINDRICAL"):
                ori_name = name_m.group(1).strip()
                num_m = ORI_IDX_RE.search(ori_name)
                if num_m:
                    idx = int(num_m.group(1))
                    if idx in positions:
                        # parse 6 floats
                        vals = [v.strip() for v in vec_line.strip().split(",")]
                        # pad or trim to 6 entries
                        vals = (vals + ["0"]*6)[:6]
                        try:
                            f = [float(v) for v in vals]
                        except ValueError:
                            # if parsing fails, keep original line
                            out.append(vec_line); i += 1; continue
                        x, y = positions[idx]
                        f[0], f[1] = x, y
                        f[3], f[4] = x, y
                        new_line = "{:10.6f}, {:10.6f}, {:10.6f}, {:10.6f}, {:10.6f}, {:10.6f}\n".format(*f)
                        out.append(new_line)
                        i += 1
                        continue
            # not a targeted cylindrical orientation or no index
            out.append(vec_line)
            i += 1
        else:
            out.append(line)
            i += 1
    return out

def write_logs(log_json_path, log_csv_path, records):
    """
    records: list of dicts with keys:
      variant_id, file, positions={1:(x,y),...,5:(x,y)}
    """
    # JSON
    j = {
        rec["variant_id"]: {
            "file": rec["file"],
            "positions": {str(k): {"x": xy[0], "y": xy[1]} for k, xy in rec["positions"].items()}
        }
        for rec in records
    }
    log_json_path.parent.mkdir(parents=True, exist_ok=True)
    with log_json_path.open("w") as f:
        json.dump(j, f, indent=2)

    # CSV: one row per orientation per variant
    with log_csv_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["variant_id", "file", "orientation", "x", "y"])
        for rec in records:
            for k, (x, y) in rec["positions"].items():
                w.writerow([rec["variant_id"], rec["file"], f"Ori-{k}", x, y])

def main():
    ap = argparse.ArgumentParser(description="Generate CalculiX variants by modifying Ori-1..Ori-5 centers.")
    ap.add_argument("--template", default=str(TEMPLATE_INP), help="template .inp (prototype.inp)")
    ap.add_argument("--outdir", default=str(INP_DIR), help="output directory for variants")
    ap.add_argument("--n", type=int, default=5, help="number of variants to create")
    ap.add_argument("--seed", type=int, default=None, help="random seed for reproducibility")
    ap.add_argument("--prefix", default="var_", help="filename prefix for variants")
    args = ap.parse_args()

    template = Path(args.template)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    
    # Delete all files in outdir:
    for f in outdir.glob("*"):
        f.unlink()

    base_lines = load_lines(template)
    variants = pick_positions(args.n, args.seed)

    records = []
    for i, pos in enumerate(variants, start=1):
        new_lines = replace_orientations(base_lines, pos)
        out_file = outdir / f"{args.prefix}{i}.inp"
        write_lines(out_file, new_lines)
        records.append({"variant_id": i, "file": str(out_file), "positions": pos})
        print(f"wrote {out_file}")

    write_logs(LOG_JSON, LOG_CSV, records)
    print(f"log: {LOG_JSON}")
    print(f"log: {LOG_CSV}")

if __name__ == "__main__":
    main()
