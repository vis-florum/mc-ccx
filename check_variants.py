#!/usr/bin/env python3
# check_variants.py
import re, csv
from pathlib import Path
from variant_defs import *

# --- regexes ---
ORI_HDR = re.compile(r"^\s*\*Orientation\s*,", re.IGNORECASE)
NAME_RE = re.compile(r"name\s*=\s*([^,\s]+)", re.IGNORECASE)
SYS_RE  = re.compile(r"system\s*=\s*([^,\s]+)", re.IGNORECASE)
ORI_IDX = re.compile(r"(\d+)")
VAR_ID  = re.compile(r"var_(\d+)\.inp$", re.IGNORECASE)

SET_HEADERS = {
    "P_TOP_LEFT":        "tl",
    "P_TOP_RIGHT":       "tr",
    "P_RIGHT_INTERFACE": "ri",
}

def parse_oris(inp_path: Path):
    """Return dict {1:(x,y),...,5:(x,y)} from CYLINDRICAL Ori-# blocks."""
    pos = {}
    lines = inp_path.read_text().splitlines()
    i, n = 0, len(lines)
    while i < n:
        line = lines[i]
        if ORI_HDR.match(line):
            name_m = NAME_RE.search(line)
            sys_m  = SYS_RE.search(line)
            i += 1
            if i >= n: break
            vec = lines[i]
            if not (name_m and sys_m): 
                i += 1; continue
            if sys_m.group(1).strip().upper().startswith("CYLINDRICAL"):
                mnum = ORI_IDX.search(name_m.group(1))
                if mnum:
                    idx = int(mnum.group(1))
                    vals = [v.strip() for v in vec.split(",")]
                    vals = (vals + ["0"]*6)[:6]
                    try:
                        f = [float(v) for v in vals]
                        pos[idx] = (f[0], f[1])
                    except ValueError:
                        pass
        else:
            i += 1
            continue
        i += 1
    return pos

def parse_dat_for_sets(dat_path: Path):
    """
    Return dict:
      {'tl': {'nid': int, 'vx': float, 'vy': float},
       'tr': {...}, 'ri': {...}}
    """
    res = {}
    if not dat_path.exists():
        return res
    lines = dat_path.read_text().splitlines()
    i, n = 0, len(lines)
    while i < n:
        line = lines[i]
        if "displacements (vx,vy,vz) for set" in line:
            for setname, key in SET_HEADERS.items():
                if setname in line:
                    # next non-empty line has: id vx vy vz
                    j = i + 1
                    while j < n and not lines[j].strip():
                        j += 1
                    if j < n:
                        parts = lines[j].split()
                        if len(parts) >= 4:
                            try:
                                nid = int(parts[0])
                                vx  = float(parts[1])
                                vy  = float(parts[2])
                                res[key] = {"nid": nid, "vx": vx, "vy": vy}
                            except ValueError:
                                pass
                    break
        i += 1
    return res

def get_coords_for_nodes(mesh_inp: Path, node_ids=None):
    """Scan *NODE section of clt.inp, return dict nid -> (x,y). If node_ids is None, read all."""
    want = set(node_ids) if node_ids else None
    coords = {}
    with mesh_inp.open("r") as f:
        in_nodes = False
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            if line.startswith("*"):
                in_nodes = line.upper().startswith("*NODE")
                continue
            if in_nodes:
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 3:
                    try:
                        nid = int(float(parts[0]))
                        x = float(parts[1]); y = float(parts[2])
                        if want is None or nid in want:
                            coords[nid] = (x, y)
                            if want is not None and len(coords) == len(want):
                                break
                    except ValueError:
                        continue
    return coords

def safe_ratio(num, den, tol=1e-14):
    return "" if abs(den) < tol else num/den

def main():
    INP_DIR.mkdir(exist_ok=True, parents=True)
    OUT_CSV_CHECK.parent.mkdir(exist_ok=True, parents=True)

    files = sorted(INP_DIR.glob(VAR_PATTERN))
    header = build_header()

    rows = []
    NODE_COORDS = get_coords_for_nodes(MESH_INP, None)

    for f in files:
        m = VAR_ID.search(f.name)
        vid = int(m.group(1)) if m else f.stem
        # orientations
        pos = parse_oris(f)
        # dat
        dat = f.with_suffix(".dat")
        sets = parse_dat_for_sets(dat)
        node_ids = [v["nid"] for v in sets.values() if "nid" in v]

        row = [vid, str(f)]
        for k in range(1, 6):
            if k in pos:
                x, y = pos[k]
                row += [f"{x:.6f}", f"{y:.6f}"]
            else:
                row += ["",""]

        # remove per-file coords lookup and compute shrinkage using NODE_COORDS
        for tag in SET_HEADERS.values():
            rec = sets.get(tag, {})
            nid = rec.get("nid")
            ux = rec.get("vx", "")
            uy = rec.get("vy", "")
            shx = shy = ""
            if isinstance(nid, int) and nid in NODE_COORDS and ux != "" and uy != "":
                x, y = NODE_COORDS[nid]
                shx = safe_ratio(ux, x)
                shy = safe_ratio(uy, y)
            def fmt(v):
                return f"{v:.6e}" if isinstance(v, float) else v
            row += [fmt(ux), fmt(uy),
                    fmt(shx) if shx != "" else "",
                    fmt(shy) if shy != "" else ""]
        rows.append(row)

    with OUT_CSV_CHECK.open("w", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(header)
        w.writerows(rows)
    print(f"wrote {OUT_CSV_CHECK} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
