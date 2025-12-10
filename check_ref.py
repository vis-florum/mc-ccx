import re, csv
from pathlib import Path
from variant_defs import *

from check_variants import parse_dat_for_sets, get_coords_for_nodes, safe_ratio

def main():
    OUT_REF_CSV_CHECK.parent.mkdir(exist_ok=True, parents=True)

    files = sorted(INP_REF_DIR.glob("*.inp"))
    header = build_header(oris=False)

    rows = []
    NODE_COORDS = get_coords_for_nodes(MESH_INP, None)

    for f in files:
        vid = f.stem
        dat = f.with_suffix(".dat")
        sets = parse_dat_for_sets(dat)

        row = [vid, str(f)]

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

    with OUT_REF_CSV_CHECK.open("w", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(header)
        w.writerows(rows)
    print(f"wrote {OUT_REF_CSV_CHECK} ({len(rows)} rows)")
    
    
if __name__ == "__main__":
    main()