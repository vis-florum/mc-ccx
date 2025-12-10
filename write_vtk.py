import os
import numpy as np
import logging
import vtk
from pyfrd import FrdReader
from pyevtk.hl import imageToVTK


def fe_result_to_vtk(frd_file, output_filename):
    res = FrdReader()
    res.read(frd_file)

    # Node number mapping since VTK needs starting at zero-index and contingency
    node_ids = list(res.nodes.keys())
    # node_id_map = {nid: i for i, nid in enumerate(node_ids)}
    number_of_points = len(node_ids)
    number_of_cells = len(res.elements)

    # FE Model requires unstructured grid in VTK
    my_vtk_dataset = vtk.vtkUnstructuredGrid()

    # Points
    points = vtk.vtkPoints()
    for frd_node in res.nodes.values():
        # vtk_id = node_id_map[frd_node.id]
        vtk_id = frd_node.id - 1
        coords = [frd_node.x, frd_node.y, frd_node.z]
        points.InsertPoint(vtk_id, coords)
    my_vtk_dataset.SetPoints(points)

    # Cells
    my_vtk_dataset.Allocate(number_of_cells)
    for el in res.elements.values():
        connex = el.indices
        # connlist = np.array([node_id_map[nid] for nid in connex], dtype=np.int64)
        connlist = connex - np.ones_like(connex)  # zero-based
        my_vtk_dataset.InsertNextCell(vtk.VTK_HEXAHEDRON, len(connlist), connlist)  # Todo: adapt to type

    # Cache all result fields flat for fast lookup
    field_data = {}
    main_keys = list(res.values[1].keys())
    for group in [res.values[1][k] for k in main_keys]:
        field_data.update(group)
        
    
    # Field specifications: (vtk_array_name, [source_field_keys], num_components)
    field_specs = []
    for mk in main_keys:
        sk = list(res.values[1][mk].keys())
        ncomp = len(sk)
        field_specs.append( (mk, sk, ncomp) )
        
    # field_specs = [
    #     ("disp", ["D1", "D2", "D3"], 3),
    #     ("stress_global", ["SXX", "SYY", "SZZ", "SXY", "SZX", "SYZ"], 6),
        # ("strain_global", ["EXX", "EYY", "EZZ", "EXY", "EZX", "EYZ"], 6),
        # ("stress_local", ["SDV1", "SDV2", "SDV3", "SDV4", "SDV5", "SDV6"], 6),
        # ("strain_local", ["SDV7", "SDV8", "SDV9", "SDV10", "SDV11", "SDV12"], 6),
        # ("rho", ["SDV13"], 1),
        # ("dir_longit", ["SDV14", "SDV15", "SDV16"], 3),
        # ("dir_radial", ["SDV17", "SDV18", "SDV19"], 3),
    # ]
    

    for name, keys, ncomp in field_specs:
        vtk_arr = vtk.vtkDoubleArray()
        vtk_arr.SetName(name)
        vtk_arr.SetNumberOfComponents(ncomp)
        vtk_arr.SetNumberOfTuples(number_of_points)

        for nid in res.nodes:
            # vtk_id = node_id_map[nid]
            vtk_id = nid-1
            values = [field_data[k][nid] for k in keys]
            if ncomp == 1:
                vtk_arr.SetTuple1(vtk_id, values[0])
            else:
                vtk_arr.SetTuple(vtk_id, values)

        my_vtk_dataset.GetPointData().AddArray(vtk_arr)

    # Write VTK file
    writer = vtk.vtkXMLUnstructuredGridWriter()
    writer.SetFileName(output_filename + ".vtu")
    writer.SetInputData(my_vtk_dataset)
    writer.Write()

    return 0

def main(frd_file,out_path):
    output_filename = os.path.splitext(frd_file)[0]
    output_filename = os.path.join(out_path, os.path.basename(output_filename))
    fe_result_to_vtk(frd_file, output_filename)
    
if __name__ == "__main__":
    import sys
    if len(sys.argv) != 3:
        print("Usage: python write_vtk.py <frd_file> <output_path>")
        sys.exit(1)
    frd_file = sys.argv[1]
    out_path = sys.argv[2]
    main(frd_file,out_path)