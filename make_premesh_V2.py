#!/usr/bin/env python3
import gmsh
import math
import sys
from pathlib import Path

def generate_mesh(target_h, out_inp):

    # ---------------------- parameters ----------------------
    ELORDER = 1
    h_top     = 0.030     # height of each top rectangle
    h_bot     = 0.015     # height of bottom rectangle
    w_top     = 0.150     # width of each top rectangle
    depth     = 0.001    # extrusion in z
    tol = 1e-5          # tolerance for plane matching
    out_inp = Path(out_inp)
    #
    name_top_prefix = "lam"     # volume and set base name for top blocks => TOP_1..TOP_5
    name_bottom     = "trans"   # volume and set name for bottom block
    name_s_left     = "sym_yz"
    name_s_right    = "sideface_yz"
    name_s_bottom   = "sym_xz"
    name_s_top      = "topface_xz"
    name_s_back     = "back_xy"
    name_p_top_left = "p_top_left"
    name_p_top_right= "p_top_right"
    name_p_right_if = "p_right_interface"
    # --------------------------------------------------------

    gmsh.initialize()
    gmsh.model.add("six_block")

    occ = gmsh.model.occ

    # grid nodes
    xs = [i * w_top for i in range(6)]          # x0..x5
    ys = [0.0, h_bot, h_bot + h_top]            # y0..y2

    # build all points
    pt = {}
    for i, x in enumerate(xs):
        for j, y in enumerate(ys):
            pt[(i, j)] = occ.addPoint(x, y, 0.0)

    # vertical lines (columns 0..5)
    v01 = {}  # between y0->y1
    v12 = {}  # between y1->y2
    for i in range(6):
        v01[i] = occ.addLine(pt[(i, 0)], pt[(i, 1)])
        v12[i] = occ.addLine(pt[(i, 1)], pt[(i, 2)])

    # horizontal lines
    h0 = occ.addLine(pt[(0, 0)], pt[(5, 0)])  # bottom long edge y=y0
    h1 = {}  # middle segments y=y1
    h2 = {}  # top segments y=y2
    for i in range(5):
        h1[i] = occ.addLine(pt[(i, 1)], pt[(i + 1, 1)])
        h2[i] = occ.addLine(pt[(i, 2)], pt[(i + 1, 2)])

    # build surfaces
    top_surf = []
    for k in range(5):
        loop = occ.addCurveLoop([h1[k], v12[k + 1], -h2[k], -v12[k]])
        top_surf.append(occ.addPlaneSurface([loop]))

    mid_chain = [-h1[i] for i in reversed(range(5))]
    loop_bot = occ.addCurveLoop([h0, v01[5], *mid_chain, -v01[0]])
    bot_surf = occ.addPlaneSurface([loop_bot])

    occ.synchronize()

    # transfinite divisions
    nx_cell = max(1, int(round(w_top / target_h)))
    nx_bot  = 5 * nx_cell
    ny_top  = max(1, int(round(h_top / target_h)))
    ny_bot  = max(1, int(round(h_bot / target_h)))
    nz      = max(1, int(round(depth / target_h)))  # likely 1

    # assign transfinite to curves
    for i in range(5):
        gmsh.model.mesh.setTransfiniteCurve(h2[i], nx_cell + 1)
        gmsh.model.mesh.setTransfiniteCurve(h1[i], nx_cell + 1)
    gmsh.model.mesh.setTransfiniteCurve(h0, nx_bot + 1)
    for i in range(6):
        gmsh.model.mesh.setTransfiniteCurve(v12[i], ny_top + 1)
        gmsh.model.mesh.setTransfiniteCurve(v01[i], ny_bot + 1)

    # transfinite surfaces and recombination to quads
    def set_tf_surface(sid, corners):
        gmsh.model.mesh.setTransfiniteSurface(sid, cornerTags=corners)
        gmsh.model.mesh.setRecombine(2, sid)

    for i, sid in enumerate(top_surf):
        set_tf_surface(sid, [pt[(i, 1)], pt[(i + 1, 1)], pt[(i + 1, 2)], pt[(i, 2)]])
    set_tf_surface(bot_surf, [pt[(0, 0)], pt[(5, 0)], pt[(5, 1)], pt[(0, 1)]])

    occ.synchronize()

    # --- replace the whole "extrude each surface" block with this ---

    # one batched extrusion to guarantee shared topology and shared nodes
    to_extrude = [(2, sid) for sid in top_surf] + [(2, bot_surf)]
    out = occ.extrude(to_extrude, 0, 0, depth, numElements=[nz], recombine=True)
    occ.synchronize()

    # volumes come back in the same order as inputs: 5 top, then 1 bottom
    new_vols_all = [e[1] for e in out if e[0] == 3]
    assert len(new_vols_all) == 6, "unexpected extrusion result"

    all_vols = []
    phys_vol_tags = []
    vol_groups = {}

    def pv(name, vols):
        tag = gmsh.model.addPhysicalGroup(3, vols)
        gmsh.model.setPhysicalName(3, tag, name)
        return tag

    # top blocks: lam1..lam5
    for i in range(5):
        vid = new_vols_all[i]
        all_vols.append(vid)
        name_i = f"{name_top_prefix}{i+1}"
        phys_vol_tags.append(pv(name_i, [vid]))
        vol_groups[name_i] = [vid]

    # bottom block
    bot_vid = new_vols_all[5]
    all_vols.append(bot_vid)
    phys_vol_tags.append(pv(name_bottom, [bot_vid]))
    vol_groups[name_bottom] = [bot_vid]


    occ.synchronize()

    # physical point node sets in z=0 plane
    p_tl = gmsh.model.addPhysicalGroup(0, [pt[(0, 2)]]); gmsh.model.setPhysicalName(0, p_tl, name_p_top_left)
    p_tr = gmsh.model.addPhysicalGroup(0, [pt[(5, 2)]]); gmsh.model.setPhysicalName(0, p_tr, name_p_top_right)
    p_rj = gmsh.model.addPhysicalGroup(0, [pt[(5, 1)]]); gmsh.model.setPhysicalName(0, p_rj, name_p_right_if)

    # identify outer surfaces robustly by plane
    xL, xR = 0.0, 5.0 * w_top
    yB, yT = 0.0, h_bot + h_top

    surf_all = [t for (d, t) in gmsh.model.getEntities(2)]
    def _surfs_at_plane(axis, val):
        out = []
        for s in surf_all:
            xmin, ymin, zmin, xmax, ymax, zmax = gmsh.model.getBoundingBox(2, s)
            if axis == "x" and abs(xmin - val) < tol and abs(xmax - val) < tol: out.append(s)
            if axis == "y" and abs(ymin - val) < tol and abs(ymax - val) < tol: out.append(s)
            if axis == "z" and abs(zmin - val) < tol and abs(zmax - val) < tol: out.append(s)
        return out

    left_surfs   = _surfs_at_plane("x", xL)
    right_surfs  = _surfs_at_plane("x", xR)
    bottom_surfs = _surfs_at_plane("y", yB)
    top_surfs    = _surfs_at_plane("y", yT)
    back_surfs   = _surfs_at_plane("z", 0.0)

    # meshing options
    gmsh.option.setNumber("Mesh.RecombineAll", 1)
    gmsh.option.setNumber("Mesh.Algorithm", 8)              # DelQuad
    gmsh.option.setNumber("Mesh.ElementOrder", ELORDER)           # 2nd order
    gmsh.option.setNumber("Mesh.SecondOrderIncomplete", 1)  # serendipity -> C3D20/C3D20R
    gmsh.option.setNumber("Mesh.Format", 2)                 # msh2
    gmsh.option.setNumber("Mesh.SaveAll", 0)  # only highest-dimension elements in .msh/.inp
    gmsh.option.setNumber("Mesh.SaveGroupsOfElements", 1)


    # generate mesh
    gmsh.model.mesh.generate(3)

    # export
    gmsh.write(str(out_inp))    # gmsh wants a string

    # helper to gather unique node ids on entities
    def _unique_nodes_of_entities(dim, tags):
        acc = []
        for tg in tags:
            nt, _, _ = gmsh.model.mesh.getNodes(dim, tg, includeBoundary=True)
            acc.extend(nt.tolist())
        return sorted(set(int(n) for n in acc))

    # global sets of all nodes and all 3D elements
    all_nodes, _, _ = gmsh.model.mesh.getNodes()
    all_elems = []
    elem_types, elem_tags, _ = gmsh.model.mesh.getElements(dim=3)
    for tags in elem_tags:
        all_elems.extend(tags)

    # physical groups for ALL
    pgN = gmsh.model.addPhysicalGroup(0, [])  # dummy for consistency
    gmsh.model.setPhysicalName(0, pgN, "ALLNODES")
    pgE = gmsh.model.addPhysicalGroup(3, [])  # dummy for consistency
    gmsh.model.setPhysicalName(3, pgE, "ALLELEMENTS")


    # also export node sets for volumes, surfaces, and the three points
    with open(out_inp, "a") as f:
        # per-volume node sets. name matches ELSET/physical name.
        for name, vols in vol_groups.items():
            nset = _unique_nodes_of_entities(3, vols)
            f.write(f"*NSET, NSET={name}\n")
            for i in range(0, len(nset), 16):
                f.write(",".join(str(n) for n in nset[i:i+16]) + "\n")

        # surface node sets
        surf_map = {
            name_s_top:    top_surfs,
            name_s_right:  right_surfs,
            name_s_bottom: bottom_surfs,
            name_s_left:   left_surfs,
            name_s_back:   back_surfs
        }
        for sname, surfs in surf_map.items():
            if not surfs:
                continue
            nset = _unique_nodes_of_entities(2, surfs)
            f.write(f"*NSET, NSET={sname}\n")
            for i in range(0, len(nset), 16):
                f.write(",".join(str(n) for n in nset[i:i+16]) + "\n")

        # single-node sets from physical points
        point_map = {
            name_p_top_left:  [pt[(0, 2)]],
            name_p_top_right: [pt[(5, 2)]],
            name_p_right_if:  [pt[(5, 1)]],
        }
        for pname, pts in point_map.items():
            nset = _unique_nodes_of_entities(0, pts)
            f.write(f"*NSET, NSET={pname}\n")
            for i in range(0, len(nset), 16):
                f.write(",".join(str(n) for n in nset[i:i+16]) + "\n")
                
        # global node set
        f.write("*NSET, NSET=ALLNODES\n")
        for i in range(0, len(all_nodes), 16):
            f.write(",".join(str(int(n)) for n in all_nodes[i:i+16]) + "\n")

        # global element set
        f.write("*ELSET, ELSET=ALLELEMENTS\n")
        for i in range(0, len(all_elems), 16):
            f.write(",".join(str(int(e)) for e in all_elems[i:i+16]) + "\n")


    # console report
    print(f"nx_cell={nx_cell}, nx_bot={nx_bot}, ny_top={ny_top}, ny_bot={ny_bot}, nz={nz}")
    print(f"W total = {5*w_top:.6f}, H total = {h_bot + h_top:.6f}, depth = {depth:.6f}")
    print(f"Saved: {out_inp}")

    gmsh.finalize()

    return


if __name__ == "__main__":
    # Normal
    # out_dir = Path(".")
    # out_file = out_dir / f"clt-test.inp"
    # h = .0025
    # generate_mesh(h, out_file)

    # Mesh study
    sizes = [.001, .0025, .005, .0075, .01, .025, .05]
    size_strings = [f"{int(s*10000):04d}" for s in sizes]

    # out_dir = Path("meshes")
    # for i in range(len(sizes)):
    #     h = sizes[i]
    #     hstr = size_strings[i]
    #     out_file = out_dir / f"clt_{hstr}.inp"
    #     generate_mesh(h, out_file)
    

    template_path = Path("inp-ref/RinX.inp")
    out_dir = Path("meshstudy")

    for size_str in size_strings:
        # Read the original file
        lines = template_path.read_text().splitlines()
        # Replace the first line
        lines[0] = f"*INCLUDE, Input=../meshes/clt_{size_str}.inp"
        # Write to new file (e.g., Rin0010.inp)
        new_filename = out_dir / f"RinX_{size_str}.inp"
        Path(new_filename).write_text("\n".join(lines) + "\n")
        print(f"Wrote {new_filename}")
