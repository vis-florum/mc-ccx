#!/usr/bin/env python3
# check_mesh.py
import re
import csv
from pathlib import Path
from typing import List, Dict, Any
import matplotlib.pyplot as plt

MESH_DIR = Path("meshstudy")
OUT_DIR = Path("out/mesh")
OUT_CSV = OUT_DIR / "meshstudy.csv"   # per your requested path

# --- regexes ---
DISP_HDR = re.compile(r"displacements\s*\(\s*vx\s*,\s*vy\s*,\s*vz\s*\)", re.IGNORECASE)

def mesh_size_from_name(p: Path) -> float:
    """
    Convert ..._0010.dat -> 0.0010
    Rule: take the token after the last underscore, drop the extension,
    interpret as an integer N of digits d, return N / 10^d.
    """
    stem = p.stem
    if "_" not in stem:
        raise ValueError(f"No underscore token to parse mesh size in {p.name}")
    token = stem.rsplit("_", 1)[1]
    if not token.isdigit():
        raise ValueError(f"Mesh-size token is not all digits in {p.name}")
    d = len(token)
    return int(token) / (10 ** d)

def parse_three_nodes(dat_path: Path) -> List[Dict[str, Any]]:
    """
    Find up to three blocks that start with a line containing
    'displacements (vx,vy,vz)'. For each block, the next non-empty
    line is expected to be: nid vx vy vz.
    Returns a list of dicts: [{'nid': int, 'vx': float, 'vy': float}, ...] (len 0..3)
    """
    res: List[Dict[str, Any]] = []
    if not dat_path.exists():
        return res
    lines = dat_path.read_text(errors="ignore").splitlines()
    i, n = 0, len(lines)
    while i < n and len(res) < 3:
        line = lines[i]
        if DISP_HDR.search(line):
            # next non-empty line
            j = i + 1
            while j < n and not lines[j].strip():
                j += 1
            if j < n:
                parts = lines[j].split()
                if len(parts) >= 4:
                    try:
                        nid = int(float(parts[0]))
                        vx = float(parts[1])
                        vy = float(parts[2])
                        res.append({"nid": nid, "vx": vx, "vy": vy})
                    except ValueError:
                        pass
            i = j + 1
            continue
        i += 1
    return res

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    files = sorted(MESH_DIR.glob("*.dat"))
    if not files:
        print(f"No .dat files in {MESH_DIR}")
        return

    rows = []
    # Collect data keyed by mesh size for plotting
    series = {
        1: {"vx": [], "vy": [], "h": []},
        2: {"vx": [], "vy": [], "h": []},
        3: {"vx": [], "vy": [], "h": []},
    }

    for f in files:
        try:
            h = mesh_size_from_name(f)
        except ValueError as e:
            # Skip files that do not match the naming rule
            print(f"skip {f.name}: {e}")
            continue

        nodes = parse_three_nodes(f)
        # Pad to length 3 with blanks if fewer than 3 found
        while len(nodes) < 3:
            nodes.append({"nid": "", "vx": "", "vy": ""})

        row = [h, f.name]
        # Append Node1/2/3 data
        for idx in range(3):
            nid = nodes[idx]["nid"]
            vx = nodes[idx]["vx"]
            vy = nodes[idx]["vy"]
            row += [nid, vx, vy]

        rows.append(row)

    # Sort by mesh size ascending (finer meshes later if numbers shrink)
    rows.sort(key=lambda r: r[0])

    # Build header
    header = ["mesh_size", "file",
              "node1_id", "node1_vx", "node1_vy",
              "node2_id", "node2_vx", "node2_vy",
              "node3_id", "node3_vx", "node3_vy"]

    # Write CSV
    with OUT_CSV.open("w", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(header)
        for r in rows:
            # Format floats for readability
            fmt_row = []
            for k, val in enumerate(r):
                if isinstance(val, float):
                    # mesh size with 6 decimals, displacements in scientific
                    fmt_row.append(f"{val:.6f}" if k == 0 else f"{val:.6e}")
                else:
                    fmt_row.append(val)
            w.writerow(fmt_row)

    print(f"wrote {OUT_CSV} ({len(rows)} rows)")

    # Prepare series for plots
    # Re-parse rows so we plot exactly what we wrote
    for r in rows:
        h = float(r[0])
        for node_idx in (1, 2, 3):
            base = 2 + (node_idx - 1) * 3
            vx = r[base + 1]
            vy = r[base + 2]
            if isinstance(vx, float) and isinstance(vy, float):
                series[node_idx]["h"].append(h)
                series[node_idx]["vx"].append(vx)
                series[node_idx]["vy"].append(vy)
            else:
                # Attempt to coerce if they are strings from earlier formatting
                try:
                    vx_f = float(vx)
                    vy_f = float(vy)
                    series[node_idx]["h"].append(h)
                    series[node_idx]["vx"].append(vx_f)
                    series[node_idx]["vy"].append(vy_f)
                except Exception:
                    pass

    # Plot: one figure per node and component
    for node_idx in (1, 2, 3):
        for comp in ("vx", "vy"):
            h = series[node_idx]["h"]
            y = series[node_idx][comp]
            if len(h) < 2:
                # Not enough data to plot trend
                continue
            # normalize to largest mesh (max h) so reference = 1
            ref_idx = max(range(len(h)), key=lambda k: h[k])
            ref = y[ref_idx]
            y = [yi / ref if ref != 0 else float("nan") for yi in y]

            # map node index to tag from SET_HEADERS order used before
            tags = ["tl", "tr", "ri"]
            tag = tags[node_idx - 1]

            # # normalize to largest mesh (max h) so reference = 1
            # ref_idx = max(range(len(h)), key=lambda k: h[k])
            # ref = y[ref_idx]
            # y = [yi / ref if ref != 0 else float("nan") for yi in y]

            # plt.figure()
            # plt.plot(h, y, marker="o")
            # plt.xlabel("mesh size h")
            # plt.ylabel(f"{tag} {comp} (normalized, ref=1)")
            # plt.grid(True)
            
            # out_png = OUT_DIR / f"{tag}_{comp}.png"

            # sort coarse->fine so each point compares to the previous coarser mesh
            order = sorted(range(len(h)), key=lambda k: h[k], reverse=True)
            h_sorted = [h[k] for k in order]
            y_sorted = [y[k] for k in order]

            # compute stepwise relative change |y_i - y_{i-1}| / |y_{i-1}|
            eps = 1e-30
            h_fine, rel = [], []
            for i in range(1, len(h_sorted)):
                prev = y_sorted[i - 1]
                cur  = y_sorted[i]
                denom = abs(prev) if abs(prev) > eps else eps
                h_fine.append(h_sorted[i])  # attach change to the finer mesh size
                rel.append(abs(cur - prev) / denom)

            plt.figure()
            plt.plot(h_fine, rel, marker="o")
            plt.yscale("log")
            plt.xlabel("mesh size h (finer)")
            plt.ylabel(f"{tag} {comp} stepwise rel. change")
            plt.grid(True)
            out_png = OUT_DIR / f"{tag}_{comp}_stepwise.png"

            plt.savefig(out_png, dpi=160, bbox_inches="tight")
            plt.close()
            print(f"wrote {out_png}")

if __name__ == "__main__":
    main()
