import spikeinterface.extractors as se
from pathlib import Path
from typing import Iterable
from dataclasses import dataclass

import ast


def _sorted_dirs(glob_iter: Iterable[Path]) -> list[Path]:
    return sorted([p for p in glob_iter if p.is_dir()], key=lambda p: p.name)

@dataclass(frozen=True)
class RecordingLocation:
    base_dir: Path
    record_node: str
    experiment: str
    recording: str


def populate_recording_keys(session_path, keys_path, append=False):
    #append=False: start from scratch




def search_streams(session_path):
    """
    Discover Open Ephys recordings under a session (date) path
      session_path/
        Record Node 101/
          experiment1/
            recording1/
              continuous/continuous.dat

    returns found_streams
    {experiment id: {stream_id: stream type ('aux' or 'brain'}}

    """

    session_path = Path(session_path)

    if not session_path.exists():
        raise FileNotFoundError(f"base_dir does not exist: {session_path}")
    if not session_path.is_dir():
        raise NotADirectoryError(f"base_dir is not a directory: {session_path}")

    record_nodes = _sorted_dirs(session_path.glob("Record Node *"))
    if not record_nodes:
        raise FileNotFoundError(f"No 'Record Node *' directories found under: {session_path}")



    # look for different experiment numbers
    found_experiments = []

    for rn_dir in record_nodes:
        for exp_dir in _sorted_dirs(rn_dir.glob("experiment*")):
            for rec_dir in _sorted_dirs(exp_dir.glob("recording*")):
                continuous_dir = rec_dir / "continuous"
                if continuous_dir.is_dir():
                    expt_num = exp_dir.name.replace('experiment', '')

                    if expt_num not in found_experiments:
                        found_experiments.append(expt_num)


    found_streams = {}

    for expt_id in found_experiments:

        stream_ids = [None] # Every recording must have at least one stream.
                            # And if there is only one stream, then just setting stream_id=None will read that one stream.
                            # The issue is that I have seen single streams either be stream id=0, or 1, or god knows what else


        # try to load recording with specifying stream id. This works if there is only one stream. Otherwise, it throws an error
        # and from the error message we can extract the available stream ids. Unfortunately I could not find any spike interface functions
        # that tell you how many streams there are (!!!)
        try:
            se.read_openephys(session_path, experiment_name = f"experiment{expt_id}")

        except ValueError as e:
            msg = str(e)
            stream_ids_str = _extract_stream_ids_from_exception(msg)
            stream_ids     = ast.literal_eval(stream_ids_str)


        # now iterate through stream_ids
        stream_info = {}
        for s in stream_ids:
            recording = se.read_openephys(session_path, experiment_name=f"experiment{expt_id}", stream_id=s)

            if recording.get_num_channels() in [8,12]: # openephys aux has 8 channels, onebox aux has 12
                stream_type = 'aux'
            else:
                stream_type = 'brain'

            stream_info[s] = stream_type

        found_streams[expt_id] = stream_info


    return found_streams


def _extract_stream_ids_from_exception(msg):
    for line in msg.splitlines():
        if "stream_ids" in line:
            _, _, rest = line.partition(":")
            return rest.strip().rstrip(".")


def read_oephys(session_folder,rec_key):
    """
    wrapper for spikeinterface's read_openephys()


    """

    expt_name = "experiment"+str(rec_key['expt'])
    stream_id = str(rec_key['stream_id'])

    recording = se.read_openephys(session_folder,
                                  experiment_name =expt_name,
                                  stream_id       =stream_id)

    se.read_openephys()
    pass
