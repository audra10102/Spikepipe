import yaml
import pandas as pd
from pathlib import Path
import os

import spikepipe.core.loaders as loaders

PROJECT_ROOT = Path(__file__).parent


def _load_config(filename):
    """Load config from yaml file."""
    config_path = PROJECT_ROOT / "configs" / f"{filename}.yaml"
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def main(config_file):

    config = _load_config(config_file)
    recording_keys = pd.read_csv(config['recording_keys'])
    print(recording_keys.to_string())



    rec_key = recording_keys.iloc[0].to_dict()

    session_folder = os.path.join(config['base_dir'], rec_key['anim_name'], rec_key['session'])
    anim_folder    = os.path.join(config['base_dir'], rec_key['anim_name'])

    config['anim_folder'], config['session_folder'] = session_folder, anim_folder

    anim_folder = Path(anim_folder)
    session_list = [p for p in anim_folder.iterdir() if p.is_dir()]

    fd = "Y:/Edmund/Data/Touchscreen_pSWM/ephys/EC19/2025-10-19_11-19-44/"
    found = loaders.search_streams(fd)

    all_recs = {}
    for s in session_list:
        sess_name = s.name
        found = loaders.search_streams(s)
        all_recs[sess_name] = found

    loaders.read_oephys(config['session_folder'], rec_key)
    pass



if __name__ == "__main__":
    CONFIG_FILE = "touch_v01"
    expt = main(CONFIG_FILE)

    #Openephys format: need to provide path to record node
    #if multiple experiments, exist, need to specify in se.read_openephys(), experiment_name=
    #stream id= ... corresponds to second probe, or, auxillary channels-->manually specify, or auto discover?


    pass