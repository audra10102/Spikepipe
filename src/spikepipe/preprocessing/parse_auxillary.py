import spikeinterface.extractors as se
import yaml
import pandas as pd
import numpy as np
import os
import argparse

from pathlib import Path



class TrialNumProcessor:
    def __init__(self, recording, fs, threshold, path_config, baudrate=300,):
        self.recording = recording
        self.fs = fs
        self.threshold = threshold # threshold to use to extract high vs low states
        self.baudrate = baudrate
        self.ch = path_config['trialnum_channel']
        self.path_config = path_config

        self.segment = self.path_config['segment']

    def parse_and_save(self):

        if self.path_config['debug_mode']:
            debug_duration=300
            dur = self.recording.get_duration()
            middle = self.recording.get_start_time() + dur / 2

            if dur < debug_duration:  # then get entire recording
                t1, t2 = self.recording.get_start_time(), self.recording.get_end_time()
            else:
                t1, t2 = middle, middle + debug_duration
        else: #get whole recording
            t1,t2 = self.recording.get_start_time(), self.recording.get_end_time()

        df = self.parse_serial_sample(t1,t2)

        fn = os.path.join(self.path_config['output_folder'], 'trialnum.csv')
        df.to_csv(fn, index=False)



    def parse_serial_sample(self, t1, t2):
        f1, f2 = self.recording.time_to_sample_index(t1), self.recording.time_to_sample_index(t2)

        traces = self.recording.get_traces(
            segment_index=self.segment,
            start_frame=f1,
            end_frame=f2,
            channel_ids=[self.ch],
            return_in_uV=False,
        )
        found_serial = _parse_serial(serial_stream = traces,
                                     fs = self.fs,
                                     word_len=2,
                                     baudrate=self.baudrate,
                                     threshold=self.threshold)

        found_serial['sample_num'] += f1  # convert from sample num relative to provided chunk, to absolute sample num in whole recording

        return found_serial

    def initial_check(self, sample_duration=300):
        """
        recording: spikeinterface recording object
        take a small sample of recording in the middle and try to find serial
        default sample duration: 300s because the longest time between trials is 5 min (fixation timeout)
        """

        dur = self.recording.get_duration()
        middle = self.recording.get_start_time() + dur/2



        if dur < sample_duration:  # then get entire recording
            t1, t2 = self.recording.get_start_time(), self.recording.get_end_time()
        else:
            t1, t2 = middle, middle + sample_duration

        f1 = self.recording.time_to_sample_index(t1)
        f2 = self.recording.time_to_sample_index(t2)

        sample_traces = self.recording.get_traces(
            segment_index=self.segment,
            start_frame=f1,
            end_frame=f2,
            channel_ids=[self.ch],
            return_in_uV=False,
        )

        print(self.parse_serial_sample(t1, t2))
        print()
        print('stream value range:', sample_traces.min(), ',', sample_traces.max())


class FixationCompletedProcessor:
    #defaults
    PULSE_WIDTH = 1500 #0.05s if 30000fps
    WIDTH_TOL = 10

    def __init__(self, recording, threshold, path_config):
        self.recording = recording
        self.threshold = threshold # threshold to use to extract high vs low states
        self.ch = path_config['fixdone_channel']
        self.path_config = path_config
        self.segment = self.path_config['segment']

    def parse_and_save(self):

        if self.path_config['debug_mode']:
            debug_duration = 300
            dur = self.recording.get_duration()
            middle = self.recording.get_start_time() + dur / 2

            if dur < debug_duration:  # then get entire recording
                t1, t2 = self.recording.get_start_time(), self.recording.get_end_time()
            else:
                t1, t2 = middle, middle + debug_duration
        else:  # get whole recording
            t1, t2 = self.recording.get_start_time(), self.recording.get_end_time()

        df = self.find_onsets_sample(t1, t2)

        fn = os.path.join(self.path_config['output_folder'], 'fixdone.csv')
        df.to_csv(fn, index=False)

    def find_onsets_sample(self, t1, t2):
        f1, f2 = self.recording.time_to_sample_index(t1), self.recording.time_to_sample_index(t2)

        traces = self.recording.get_traces(
            segment_index=self.segment,
            start_frame=f1,
            end_frame=f2,
            channel_ids=[self.ch],
            return_in_uV=False,
        )

        found_pulses = _find_pulses(stream=traces,
                                    thresh=self.threshold,
                                    pulse_width=self.PULSE_WIDTH,
                                    width_tol=self.WIDTH_TOL

                                    )

        found_pulses['sample_num'] += f1 #convert from sample num relative to provided chunk, to absolute sample num in whole recording


        found_onsets = found_pulses[found_pulses['sign'] == 'up']
        found_onsets = found_onsets['sample_num']
        return found_onsets





# TODO: consider moving these to another module and importing
def _parse_serial(serial_stream, fs=30000., word_len=2, baudrate=300, threshold=None):
    """
    # Chris Wilson 2018

    :param serial_stream: array containing serial stream.
    :param fs: sampling frequency of serial stream
    :param word_len: number of bytes per word (ie 16 bit int is 2 bytes)
    :param baudrate: baudrate of serial transmission.
    :param threshold: threshold to use to extract high vs low states.
    :return: list of tuples [(time, decoded_number)]
    """

    # NOTE: The bit spacing here is only approximately right due to a problem with arduino timing that makes the endbit
    # between bytes longer than they should be (20% for 300 baud). Ideally we should parse bytes individually, but this
    # works (at least with this baudrate). You would have to be 50% off before this should cause a problem because it is
    # reading the bits from the center of where they should be.

    if serial_stream.ndim == 2:
        try:
            shortdim = serial_stream.shape.index(1)
            if shortdim == 1:
                serial_stream = serial_stream[:, 0]
            else:
                serial_stream = serial_stream[0, :]
        except ValueError:
            raise ValueError('_parse_serial input must be a 1d array or 2d with dimension of length 1.')

    start_bit = 1
    end_bit = 1
    bit_len = float(fs) / baudrate

    log_stream = (serial_stream > threshold)
    edges = np.convolve(log_stream, [1, -1])
    ups = np.where(edges == 1)[0]
    downs = np.where(edges == -1)[0]

    # check to see if baudrate/fs combo is reasonable by looking for bits of the length specified by them in the stream.
    diff = (downs - ups) / bit_len
    cl = 0
    for i in range(1, 4):  # look for bit widths of 1,2,3 consecutive.
        diff -= 1.
        g = diff > -.1
        l = diff < .1
        cl += np.sum(g * l)
    if cl < 4:
        print('WARNING: bits do not appear at timings consistent with selected \nsampling frequency and baud rate ' \
              'combination: (fs: %i, baud: %i). This warning may be erroneous for short recordings.' % (fs, baudrate))

    start_id = downs - ups > int(bit_len * word_len * (8 + start_bit + end_bit))
    start_samples = downs[start_id]

    # Arduino software serial can start initially low before the first transmission, so the start detector above will fail.
    # This means that the initial start bit is masked, as the signal is already low. We're going to try to find the
    # end bit of this ridiculous first word, and work backward to find where this masked start bit occured.
    if not log_stream[0]:
        try:
            for i in range(len(ups) - 1):
                if (ups[i + 1] - ups[i]) > (bit_len * word_len * (8 + start_bit + end_bit)):
                    firstword_end = ups[i]
                    break
        except IndexError:
            raise ValueError('Serial parsing error: stream starts low, but cannot find end of first word.')
        bts = word_len * (8 + start_bit + end_bit) - 1  # end bit of the last byte IS the up, so we shouldn't count it.
        firstword_start = firstword_end - (bts * bit_len)
        firstword_start = int(firstword_start)
        start_samples = np.concatenate(([firstword_start], start_samples))

    word_bits = bit_len * word_len * (8 + start_bit + end_bit)
    bit_sample_spacing = np.linspace(bit_len / 2, word_bits - bit_len / 2, word_len * 10)
    bit_sample_spacing = bit_sample_spacing.round().astype(int)

    _bytes = np.empty((word_len, 8), dtype=bool)

    trial_times = []
    for start in start_samples[:-1]:
        bit_samples = bit_sample_spacing + start
        bits = log_stream[bit_samples]
        for i in range(word_len):
            # This strips serial protocol bits assuming that a serial byte looks like: [startbit, 0, 1, ..., 7, endbit]
            # as per normal serial com protocol. In other words: returned _bytes are 8 bit payloads.
            _bytes[i, :] = bits[i * 10 + 1:i * 10 + 9]
        number = _bytes_to_int(_bytes)
        trial_times.append((start, number))

    found_serial = pd.DataFrame(trial_times, columns=['TrialStart_sample', 'TrialNum'])

    return found_serial


def _bytes_to_int(bytes, endianness='little'):
    """

    :param bytes: np boolean array with shape == (number_bytes, 8)
    :param endianness of the encoded bytes
    :return:
    """
    bits = bytes.ravel()
    if endianness == 'big':
        bits = np.flipud(bits)
    num = 0
    for e, bit in enumerate(bits):
        num += bit * 2 ** e
    return num

def _find_pulses(stream, thresh, pulse_width=None, width_tol=0):
    """
    Find up/down edges in a 1D signal using level thresholding and run detection.

    Parameters
    ----------
    stream : array-like
        1D array or 2D array with one singleton dimension.
    thresh : float
        Level threshold in signal units.
    pulse_width : int or None
        Expected pulse width in samples. If provided, runs are filtered by width.
    width_tol : int
        Allowed +/- tolerance on pulse_width.

    Returns
    -------
    DataFrame with columns:
        sample_num : int
        sign : {'up', 'down'}
    """
    x = np.asarray(stream)

    # Normalize input to 1D
    if x.ndim == 2:
        if 1 not in x.shape:
            raise ValueError("input must be 1D or 2D with a singleton dimension.")
        x = x.reshape(-1)

    # Boolean mask of "high" samples
    above = x >= thresh

    # Rising edges: False -> True
    starts = np.flatnonzero(above & ~np.r_[False, above[:-1]])

    # Falling edges (exclusive): True -> False
    ends_excl = np.flatnonzero(above & ~np.r_[above[1:], False]) + 1

    if starts.size == 0:
        return pd.DataFrame(columns=["sample_num", "sign"])

    # Optional width filtering
    if pulse_width is not None:
        widths = ends_excl - starts
        lo = max(1, pulse_width - width_tol)
        hi = pulse_width + width_tol
        keep = (widths >= lo) & (widths <= hi)
        starts = starts[keep]
        ends_excl = ends_excl[keep]

    # Define edges
    up = starts
    down = ends_excl - 1   # last sample still above threshold

    result = pd.concat(
        [
            pd.DataFrame({"sample_num": up, "sign": "up"}),
            pd.DataFrame({"sample_num": down, "sign": "down"}),
        ],
        ignore_index=True,
    )

    result = result.sort_values("sample_num").reset_index(drop=True)
    return result



def load_config(config_path ='.'):
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    return config

def form_paths(config):
    session_folder = os.path.join(config['raw_basedir'], config['anim_name'], config['session'])
    #anim_folder    = os.path.join(config['raw_basedir'], config['anim_name'])

    config['session_folder'] = session_folder

    if config['experiment_id'] is None:
        i = 0
    else:
        i = int(config['experiment_id'])



    output_folder = os.path.join(config['output_basedir'],
                                 config['anim_name'],
                                 config['session'],
                                 f"experiment{i}")

    config['output_folder'] = output_folder

    path = Path(output_folder)
    path.mkdir(parents=True, exist_ok=True) #create output folder

    return config

def load_recording(config):

    if config['experiment_id'] is None:
        experiment_name = None
    else:
        experiment_name = f"experiment{config['experiment_id']}"

    rec = se.read_openephys(config['session_folder'],
                            stream_id = str(config['stream_id']),
                            experiment_name = experiment_name)

    return rec




def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to YAML config file")
    args = parser.parse_args()

    config = load_config(args.config)
    config = form_paths(config)

    rec = load_recording(config)


    # get trial numbers
    trialnum_reader = TrialNumProcessor(rec, fs=30000., threshold=10000., path_config=config)
    trialnum_reader.parse_and_save()

    # get fixation completed pulses
    fixdone_reader = FixationCompletedProcessor(rec, threshold=15000,path_config=config)
    fixdone_reader.parse_and_save()


if __name__ == "__main__":
    main()
    pass