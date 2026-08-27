import os
import shutil
import kilosort as ks
import kilowrap as kilo
from datetime import datetime
import argparse

anim_name = "EC19"
session = "2025-10-19_11-19-44"
ks_folder = "for_ks_zeroes"
SETTINGS_FN = "camb128_nodrift_dminx22.yaml"



"""
parser = argparse.ArgumentParser()
parser.add_argument(
    "--settings",
    required=True,
    help="YAML settings filename in ephys/configs/sorting/"
)

args = parser.parse_args()
SETTINGS_FN = args.settings
"""



ephys_base = "/ceph/akrami/Edmund/Data/Touchscreen_pSWM/ephys/"
#ephys_base = "Y:/Edmund/Data/Touchscreen_pSWM/ephys/"

sorting_base = os.path.join(ephys_base, "sorting")


probemaps_fd = os.path.join(ephys_base, "configs/probemaps") #folder where KS probemaps stored
settings_fd  = os.path.join(ephys_base, "configs/sorting") # spikesorting settings files

settings_path = os.path.join(settings_fd, SETTINGS_FN)


runtime_settings = {'ks_ver': ks.__version__}

slurm_settings = {'slurm_job_id': os.environ.get("SLURM_JOB_ID"),
                  'slurm_node': os.environ.get("SLURMD_NODENAME"),
                  'slurm_run_time':	str(datetime.now()),
                  'slurm_partition':os.environ.get("SLURM_JOB_PARTITION")}


# -------------------------
# Derived paths on Ceph
# -------------------------
session_path = os.path.join(sorting_base, anim_name, session)
ks_bin_path_ceph = os.path.join(session_path, ks_folder)
raw_fn_ceph = os.path.join(ks_bin_path_ceph, "data.bin")

results_dir = kilo.get_next_sorted_dir(ks_bin_path_ceph, prefix='sorted_', width=2)
os.makedirs(results_dir)




# -------------------------
# Stage inputs locally if in Slurm
# -------------------------



if slurm_settings['slurm_job_id']:
    user = os.environ.get("USER", "user")

    local_root = f"/tmp/{user}/{slurm_settings['slurm_job_id']}"
    ks_bin_path_local = os.path.join(local_root, ks_folder)

    os.makedirs(ks_bin_path_local, exist_ok=True)

    raw_fn_local = os.path.join(ks_bin_path_local, "data.bin")

    print(f"Staging to local: {ks_bin_path_local}")
    print("Copying data.bin (this can take ~minutes) ...")
    shutil.copyfile(raw_fn_ceph, raw_fn_local)

    raw_fn = raw_fn_local

    # copy also settings file
    settings_path_local = os.path.join(local_root, os.path.basename(settings_path))
    print(f"Copying settings yaml to local: {settings_path_local}")
    shutil.copyfile(settings_path, settings_path_local)
    settings_path = settings_path_local


else:
    print("Not in Slurm; using Ceph paths directly")
    raw_fn = raw_fn_ceph



settings = kilo.load_settings(settings_path)
ks_settings = {k: v for k, v in settings.items() if k in kilo.KILOSORT_SETTING_NAMES}

probemap = "_".join(settings['probes']) + '.json'
probe_fn = os.path.join(probemaps_fd, probemap)

settings = settings | runtime_settings
settings = settings | slurm_settings

kilo.save_settings(settings,results_dir,filename="settings.yaml")

print("raw_fn:", raw_fn)
print("probe_fn:", probe_fn)
print("results_dir (Ceph):", results_dir)

myprobe = ks.io.load_probe(probe_fn)

# Run
kilo.run_kilosort(
    filename=raw_fn,
    probe=myprobe,
    settings=ks_settings,
    results_dir=results_dir,
    save_preprocessed_copy=True
)

settings['slurm_end_time'] = datetime.now()
kilo.save_settings(settings,results_dir,filename="settings.yaml")



# Cleanup local staging (optional but recommended)
if slurm_settings['slurm_job_id']:
    print(f"Cleaning up local staging: {local_root}")
    shutil.rmtree(local_root, ignore_errors=True)


