
# variants=(5301 9666 9068 8226)
# for v in "${variants[@]}"; do
#     python write_vtk.py ./inp/var_${v}.frd ./out/paraview/
# done

python write_vtk.py ./inp-ref/RinX.frd ./out/paraview/
python write_vtk.py ./inp-ref/TinX.frd ./out/paraview/