SWC specific:

ssh username@hpc-gw2.hpc.swc.ucl.ac.uk

SLURM:

sbatch my_script.

----------
on hpc node (login node DO THIS ONCE)

module load miniconda <br>
conda create -n kilosort4 python=3.12 

conda activate kilosort4<br>

pip install kilosort <br>
pip install pyyaml <br>

------
### kilosort outputs

to access the sorting parameters after sorting, there is a `ops.py` file in the output folder

ops = np.load('ops.py')
ops = ops.tolist() --> this returns a dict

then can view parameters where my scripts may not use the default, e.g.:
such as ops['nblocks'], ops['kcoords'], ops['templates_from_data']



