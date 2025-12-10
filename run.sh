# python make_premesh.py -nopopup

# python make_variants.py --n 10000
# python run_ccx_variants.py 


variants=(5301 9666 9068 8226)
for v in "${variants[@]}"; do
    python write_vtk.py ./inp/var_${v}.frd ./out/paraview/
done

# python write_vtk.py ./inp/var_17.frd ./out/
