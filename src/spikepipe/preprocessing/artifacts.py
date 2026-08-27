import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy
import spikeinterface as si
import os


from tqdm.auto import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed



def plot_psd(recording, ax, pcolor, label, chunk_duration="5s"):
    data_chunk = si.get_random_data_chunks(
        recording,
        num_chunks_per_segment=20,
        chunk_duration=chunk_duration,
    )

    f, p = scipy.signal.welch(data_chunk, fs=recording.sampling_frequency, axis=0)  # p: (freqs, channels)
    p_mean = p.mean(axis=1)  # (freqs,)
    ax.semilogy(f, p_mean, label=label, color=pcolor)


    return ax

class NoiseRegionDetector:
    """
    Detect *per-channel* threshold crossings and build per-channel Noise
    regions from a (single-segment) RecordingExtractor.

    Typical usage
    -------------
    detector = NoiseRegionDetector(...)
    detector.detect_crossings()
    regions = detector.crossings_to_regions(...)

    # or one-shot:
    (crossings_out, regions) = detector.run(...)

    NOTE: Returned regions are [start, end] sample intervals with inclusive end.
    """

    def __init__(
        self,
        recording,
        abs_threshold_uV,
        direction="both",
        chunk_size=None,
        channel_ids=None,
        show_progress=False,
        n_jobs=1,
    ):
        assert direction in ("upper", "lower", "both")

        self.recording = recording
        fs = recording.get_sampling_frequency()
        self.fs = fs

        self.recording_debug = self._get_debug_slice()

        self.abs_threshold_uV = float(abs_threshold_uV)
        self.direction = direction
        self.show_progress = bool(show_progress)
        self.n_jobs = int(n_jobs)



        num_segments = recording.get_num_segments()
        if num_segments != 1:
            raise NotImplementedError(
                f"NoiseRegionDetector currently assumes 1 segment, "
                f"but recording has {num_segments} segments."
            )
        self.segment_index = 0



        if chunk_size is None:
            chunk_size = int(fs * 1.0)
        self.chunk_size = int(chunk_size)

        if channel_ids is None:
            self.channel_ids = np.asarray(recording.get_channel_ids())
        else:
            self.channel_ids = np.asarray(channel_ids)
        self.num_channels = len(self.channel_ids)

        thr = self.abs_threshold_uV

        if direction == "both":
            def _is_bad(x):
                return np.abs(x) >= thr
        elif direction == "upper":
            def _is_bad(x):
                return x >= thr
        else:
            def _is_bad(x):
                return x <= -thr

        self._is_bad = _is_bad


        # produced by detect_crossings(), consumed by crossings_to_regions()
        self.crossings = None
        self.crossing_values = None

        # produced by crossings_to_regions()
        self.regions = None

    # =========================
    # Public API
    # =========================

    def detect_crossings(self, return_values: bool = False, debug=False):
        """
        PASS 1: Scan the recording for per-channel threshold-violating samples.

        Produces:
          - self.crossings
          - self.crossing_values
        """
        if debug:
            rec = self.recording_debug
        else:
            rec = self.recording

        seg = self.segment_index # TODO: currently unused, but may need in future
        num_frames = rec.get_num_frames(self.segment_index)

        windows = []
        for start_frame in range(0, num_frames, self.chunk_size):
            end_frame = min(start_frame + self.chunk_size, num_frames)
            windows.append((start_frame, end_frame))

        crossings_buffer = {i: [] for i in range(self.num_channels)} #intermediate container for crossing indices (per channel)
        crossing_values_buffer = {i: [] for i in range(self.num_channels)} #ditto, but for crossing values (e.g. voltage)

        if self.n_jobs <= 1:
            win_iter = windows
            if self.show_progress:
                win_iter = tqdm(win_iter, desc="Detecting Noise crossings")

            for start_frame, end_frame in win_iter:
                results = self._detect_crossings_in_window(start_frame, end_frame, rec)
                for chan_idx, idxs, vals in results:
                    crossings_buffer[chan_idx].append(idxs)
                    crossing_values_buffer[chan_idx].append(vals)
        else:
            pbar = tqdm(total=len(windows), desc="Detecting Noise crossings") \
                if self.show_progress else None

            with ThreadPoolExecutor(max_workers=self.n_jobs) as ex:
                futures = {
                    ex.submit(self._detect_crossings_in_window, s, e, rec): (s, e)
                    for (s, e) in windows
                }
                for fut in as_completed(futures):
                    results = fut.result()
                    for chan_idx, idxs, vals in results:
                        crossings_buffer[chan_idx].append(idxs)
                        crossing_values_buffer[chan_idx].append(vals)
                    if pbar is not None:
                        pbar.update(1)

            if pbar is not None:
                pbar.close()

        crossings = {}
        crossing_values = {}

        for chan_idx, chan_id in enumerate(self.channel_ids):
            idx_lists = crossings_buffer[chan_idx]
            val_lists = crossing_values_buffer[chan_idx]

            if idx_lists:
                all_idx = np.concatenate(idx_lists).astype(np.int64)
                all_val = np.concatenate(val_lists)

                order = np.argsort(all_idx)
                all_idx = all_idx[order]
                all_val = all_val[order]

                crossings[chan_id] = all_idx
                crossing_values[chan_id] = all_val
            else:
                crossings[chan_id] = np.zeros((0,), dtype=np.int64)
                crossing_values[chan_id] = np.zeros((0,), dtype=float)

        self.crossings = crossings
        self.crossing_values = crossing_values

        return (crossings, crossing_values) if return_values else crossings

    def crossings_to_regions(
        self,
        join_size_ms,
        min_region_len_ms=0.0,
        return_times=False,
        pad_pre_ms=0.0,
        pad_post_ms=0.0,
        clip_to_recording=True,
        debug=False
    ):
        """
        PASS 2: Convert cached crossings into per-channel Noise regions.

        Returns
        -------
        regions : dict
            {channel_id: np.ndarray of shape (n_regions, 2)}
        """
        crossings = self.crossings
        fs = self.fs

        join_size = int(round(join_size_ms * fs / 1000.0))
        min_region_len = int(round(min_region_len_ms * fs / 1000.0))
        pad_pre = int(round(pad_pre_ms * fs / 1000.0))
        pad_post = int(round(pad_post_ms * fs / 1000.0))

        if debug:
            rec = self.recording_debug
        else:
            rec = self.recording

        if clip_to_recording:
            num_frames = rec.get_num_frames(self.segment_index)

        regions = {}

        #containers for start time of earliest region, and end time of latest region
        min_start = np.inf
        max_end   = -np.inf

        for chan_id, indices in crossings.items():
            base_regions = self._indices_to_regions(indices, join_size, min_region_len)

            if base_regions.size == 0:
                regions[chan_id] = base_regions.astype(float) if return_times else base_regions
                continue

            padded_regions = base_regions.copy()
            padded_regions[:, 0] -= pad_pre
            padded_regions[:, 1] += pad_post

            if clip_to_recording:
                padded_regions[:, 0] = np.clip(padded_regions[:, 0], 0, num_frames - 1)
                padded_regions[:, 1] = np.clip(padded_regions[:, 1], 0, num_frames - 1)

            valid = padded_regions[:, 1] >= padded_regions[:, 0]
            padded_regions = padded_regions[valid]

            if padded_regions.size == 0:
                regions[chan_id] = padded_regions
                continue

            padded_regions = padded_regions[np.argsort(padded_regions[:, 0])]
            merged = [padded_regions[0].tolist()]

            for start, end in padded_regions[1:]:
                last_start, last_end = merged[-1]
                if start <= last_end + 1:
                    merged[-1][1] = max(last_end, end)
                else:
                    merged.append([start, end])

            merged = np.asarray(merged, dtype=padded_regions.dtype)
            min_start = min(min_start, merged[0,  0])
            max_end   = max(max_end,   merged[-1, 1])


            if return_times:
                regions[chan_id] = merged.astype(float) / fs + rec.get_start_time()
            else:
                regions[chan_id] = merged



        self.regions = regions
        self.region_bounds = [min_start, max_end]

        return regions

    def calc_region_centers(self):
        """
        note: centers are specified in samples
        :return:
        """
        centers_by_channel = {}
        region_membership = {}
        active_channels = []

        for ch in self.channel_ids:
            arr = np.asarray(self.regions[ch])

            if arr.size==0:
                continue

            region_membership[ch] = np.full(arr.shape[0], -1, dtype=int)


            ctrs = (arr[:, 0] + arr[:, 1]).astype(float) / 2.0
            centers_by_channel[ch] = ctrs
            active_channels.append(ch)

        self.centers =  {'by_channel': centers_by_channel,
                         'region_membership': region_membership,
                         'active_channels': active_channels}


        return self.centers

    def plot_centers_hist(self, ax, bins=50, x_limits=None):
        """
        basic stats on centers
        :return:
        """
        flat_centers = np.hstack(list(self.centers['by_channel'].values()))
        flat_centers_diff = np.diff(flat_centers)

        if x_limits: #not xlim for plots, but for data (affects auto-binning)
            flat_centers_diff = flat_centers_diff[
                (flat_centers_diff > x_limits[0]) &
                (flat_centers_diff < x_limits[1])
                ]

        ax.hist(flat_centers_diff, bins=bins)
        ax.set_xlabel('diff(flat centers), in samples')
        ax.set_ylabel('count')
        ax.set_title('Distribution of inter-center spacing')


        return ax, flat_centers, flat_centers_diff

    def run(self, *, return_values=False, **region_kwargs):
        """
        Convenience pipeline:
          1) detect_crossings()
          2) crossings_to_regions()
        """
        out = self.detect_crossings(return_values=return_values)
        regions = self.crossings_to_regions(**region_kwargs)
        return out, regions

    # Backward compatibility
    crossings_to_chunks = crossings_to_regions
    make_chunks = crossings_to_regions

    # =========================
    # Internals
    # =========================

    def save_crossings(self, output_folder, file_label, overwrite=False):
        """
        Save detected crossings to disk.
        """
        if self.crossings is None:
            raise RuntimeError("No crossings detected. Run detect_crossings() first.")

        os.makedirs(output_folder, exist_ok=True)
        fn = os.path.join(output_folder, file_label + '.npz')

        if os.path.exists(fn) and not overwrite:
            raise FileExistsError(f"{fn} already exists. Set overwrite=True to replace it.")

        np.savez(
            fn,
            crossings=self.crossings,
            crossing_values=self.crossing_values,
        )

        print("Crossings saved to", fn)
        return fn

    def load_crossings(self, output_folder, file_label, overwrite=False):
        """
        Load detected crossings from disk.
        """

        if (self.crossings is not None) and (not overwrite):
            raise RuntimeError("Crossings already exist in object. Set overwrite=True to replace.")

        fn = os.path.join(output_folder, file_label + '.npz')

        if not os.path.exists(fn):
            raise FileNotFoundError(f"Crossings file {fn} does not exist")

        data = np.load(fn, allow_pickle=True)

        self.crossings = data["crossings"].item()
        self.crossing_values = data["crossing_values"].item()

        print("Crossings loaded from", fn)
        return fn

    def plot_crossings_hist(self, ax, bins=50):
        """
        sanity check for found crossings

        :param ax:
        :param bins:
        :return:
        """


        crossing_vals = np.concatenate(list(self.crossing_values.values()))

        ax.hist(crossing_vals, bins=bins)

        # Separate positive and negative crossings
        pos_vals = crossing_vals[crossing_vals > 0]
        neg_vals = crossing_vals[crossing_vals < 0]

        if pos_vals.size > 0:
            min_pos = np.min(pos_vals)
            ax.axvline(min_pos, color='r', linestyle='--', linewidth=2)
            ax.annotate(
                f"{min_pos:.2f}",
                xy=(min_pos, ax.get_ylim()[1]),
                xytext=(5, -10),
                textcoords="offset points",
                color='r',
                va='top'
            )

        if neg_vals.size > 0:
            max_neg = np.max(neg_vals)
            ax.axvline(max_neg, color='b', linestyle='--', linewidth=2)
            ax.annotate(
                f"{max_neg:.2f}",
                xy=(max_neg, ax.get_ylim()[1]),
                xytext=(5, -10),
                textcoords="offset points",
                color='b',
                va='top'
            )

        ax.axvline(0, color='k', linewidth=1)

        ax.set_xlabel('uV')
        ax.set_ylabel('count')
        ax.set_title('Voltage values for threshold-crossing timepoints')


        return ax

    def plot_regions_hist(self, ax, bins=50):
        vals = list(self.regions.values())
        vals = np.vstack(vals)

        region_len_samples = vals[:, 1] - vals[:, 0] + 1 # +1 because end-inclusive


        region_len_ms = region_len_samples / self.fs * 1000

        ax.hist(region_len_ms, bins=bins)

        ax.set_xlabel('region duration (ms)')
        ax.set_ylabel('count')
        ax.set_title('Duration values for threshold-crossing regions')

        return ax




    def _detect_crossings_in_window(self, start_frame: int, end_frame: int, rec):
        seg = self.segment_index

        traces = rec.get_traces(
            segment_index=seg,
            start_frame=start_frame,
            end_frame=end_frame,
            channel_ids=self.channel_ids,
            return_in_uV=True,
        )

        results = []
        is_bad = self._is_bad

        for chan_idx in range(self.num_channels):
            signal = traces[:, chan_idx]
            bad_local = np.flatnonzero(is_bad(signal))

            if bad_local.size:
                bad_global = start_frame + bad_local
                results.append((chan_idx, bad_global.astype(np.int64), signal[bad_local]))

        return results

    @staticmethod
    def _indices_to_regions(indices, join_size, min_region_len):
        if indices.size == 0:
            return np.zeros((0, 2), dtype=np.int64)

        regions = []
        start = indices[0]
        prev = indices[0]

        for idx in indices[1:]:
            if idx - prev <= join_size:
                prev = idx
            else:
                if prev - start + 1 >= min_region_len:
                    regions.append((start, prev))
                start = idx
                prev = idx

        if prev - start + 1 >= min_region_len:
            regions.append((start, prev))

        return np.array(regions, dtype=np.int64) if regions else np.zeros((0, 2), dtype=np.int64)

    def _get_debug_slice(self, slice_dur=300):
        """
        :param recording:
        :param slice_dur: in seconds
        :return:
        """

        dur = self.recording.get_duration()

        if dur < slice_dur:
            slice_dur = 0.99 * dur
        fs = self.fs

        return self.recording.frame_slice(start_frame=0, end_frame=int(slice_dur * fs))


class ArtifactDetector:
    """
    Stage A (anchor) artifact detector from per-channel threshold-crossing regions.

    Key design choices vs original:
      - NO local view dicts per epoch (no _grab_regions_in_epoch)
      - One-time global flatten + sort of all region centers: (centers_all, ch_idx_all, reg_idx_all)
      - Per epoch: slice those arrays by time using searchsorted (already sorted)
      - Variant B seeding: sweep-line window with span <= 2*center_tolerance_samp
      - Event building: at most ONE region per channel for a seed, refine by overlap
      - Thread-safe: epoch workers return assignments; merge happens in main thread
    """

    def __init__(self, thresh_detector, bin_width_samples):
        """
        :param thresh_detector: NoiseRegionDetector object which has been executed
        :param bin_width_samples: bin width (in samples) to count region centers for artifact building
        """

        self.regions = thresh_detector.regions
        self.region_bounds = thresh_detector.region_bounds
        self.channels = list(self.regions.keys())

        self.fs = thresh_detector.fs

        self.bin_width_samples = bin_width_samples
        self.bin_width_ms      = bin_width_samples / self.fs * 1000


        self.total_samples = thresh_detector.recording.get_num_samples()
        self.rec_start_ms = thresh_detector.recording.get_start_time() * 1000

    # -------------------------
    # Public API
    # -------------------------

    def detect_artifacts(
        self,
        n_shared_channels=0.8,
        epoch_size_ms=100.0,
        n_jobs_epochs=1,
        show_progress=True,
        min_artifact_separation_ms=10,
        pad_pre_ms=1,
        pad_post_ms=1,
    ):
        """
        Detect artifact events from per-channel noise regions.

        Returns
        -------
        events : list of dict
        region_membership : dict {channel_id: np.ndarray (n_regions,) -> event_id or -1}
        """
        if not self.regions:
            raise ValueError("No threshold crossing regions, no artifacts to detect")



        min_num_channels = self._calc_min_num_channels(
            n_shared_channels, n_active=len(self.channels)
        )

        self.min_num_channels = min_num_channels #criteria for support

        # define epochs to parallelize over later
        epoch_size_samp = self._ms_to_samples(epoch_size_ms, self.fs)
        epochs, epochs_bin = self._define_epochs(epoch_size_samp)
        self.epochs_bin = epochs_bin #useful for debugging / sanitychecking later


        self.regions_samp2bin()

        """
        # flatten and sort all centers (linked to channel and region ids)
        self._flatten_centers()

        # If nothing to process:
        if self.centers_flat['in_samples'].size == 0:
            return [], self.centers['region_membership']

        center_tolerance_samp = self._ms_to_samples(center_tolerance_ms, self.fs)
        tol_bins = int(np.ceil(center_tolerance_samp / self.bin_width_samples))
        """

        support_calc = ChannelSupportCurve(regions_bin=self.regions_bin,
                                           bin_width=self.bin_width_samples,
                                           total_samples=self.total_samples)

        self.support_calc = support_calc

        min_artifact_separation_bin = int(np.ceil(min_artifact_separation_ms / self.bin_width_ms))

        min_artifact_len_bin = 1

        ctx_bin = {
            "epochs": epochs_bin,
            "support_curve": support_calc.support,
            "min_support": min_num_channels,
            "min_len": min_artifact_len_bin,
            "min_separation": min_artifact_separation_bin,
        }

        self.ctx_bin = ctx_bin

        epoch_results = self._run_epochs_parallel(
            ctx_bin,
            n_jobs_epochs=n_jobs_epochs,
            show_progress=show_progress,
        )

        artifacts = {}
        artifacts['bin'], epoch_indices = self._collect_epoch_artifacts(epoch_results)

        artifacts['bin_unmerged'] = artifacts['bin']
        artifacts['bin_unmerged_epoch_id'] = epoch_indices


        # merge across epochs
        artifacts["bin"], artifacts["bin_epoch_id"] = self._merge_artifacts(artifacts["bin"], epoch_indices, ctx_bin["min_separation"])

        artifacts['samples'] = artifacts['bin'] * self.bin_width_samples
        artifacts['ms'] = artifacts['samples'] / self.fs * 1000 + self.rec_start_ms

        # add padding
        pad_pre_samples  = int(round(pad_pre_ms / 1000 * self.fs))
        pad_post_samples = int(round(pad_post_ms / 1000 * self.fs))

        pad_pre_bins  = int(round(pad_pre_samples / self.bin_width_samples))
        pad_post_bins = int(round(pad_post_samples / self.bin_width_samples))


        artifacts['ms'][:, 0] -= pad_pre_ms
        artifacts['ms'][:, 1] += pad_post_ms

        artifacts['samples'][:, 0] -= pad_pre_samples
        artifacts['samples'][:, 1] += pad_post_samples

        artifacts['samples'][:, 0] = np.maximum(0,artifacts['samples'][:, 0])

        artifacts['bin'][:, 0] -= pad_pre_bins
        artifacts['bin'][:, 1] += pad_post_bins

        self.artifacts = artifacts


    def save_artifacts(self, output_folder, file_prefix = 'artifacts', overwrite=False):
        """
        Save detected artifacts to disk.
        """
        if self.artifacts is None:
            raise RuntimeError("No artifacts detected. Run detect_artifacts() first.")

        os.makedirs(output_folder, exist_ok=True)
        fn = os.path.join(output_folder, file_prefix + '.csv')

        df = pd.DataFrame(self.artifacts['samples'], columns=['start_sample','end_sample'])


        if os.path.exists(fn) and not overwrite:
            raise FileExistsError(f"{fn} already exists. Set overwrite=True to replace it.")

        df.to_csv(fn, index=False)

        print("artifacts saved to", fn)

    # -------------------------
    # Utilities
    # -------------------------

    @staticmethod
    def _ms_to_samples(ms, fs):
        return int(round(float(ms) * float(fs) / 1000.0))

    @staticmethod
    def _calc_min_num_channels(n_shared_channels, n_active):
        if 0 < n_shared_channels <= 1:
            required = int(np.ceil(float(n_shared_channels) * int(n_active)))
        else:
            required = int(n_shared_channels)
        return max(1, required)

    # -------------------------
    # Precompute / setup
    # -------------------------

    def _define_epochs(self, epoch_size_samp):
        """
        define epoch views to parallelize over later
        do in both sample coordinates (epochs) and and bin ids (epochs_bin)
        :param self:
        :param epoch_size_samp:
        :return:
        """

        bw = int(self.bin_width_samples)
        epoch_size_samp = int(epoch_size_samp)

        t_min,  t_max = self.region_bounds

        epochs = []
        epoch_start = t_min
        while epoch_start <= t_max:
            epoch_end = epoch_start + epoch_size_samp
            epochs.append((epoch_start, epoch_end))
            epoch_start = epoch_end  # so we will take [epoch_start, epoch_end) later

        epochs_bin = [ #end-exclusive
            (int(s // bw), int((e + bw - 1) // bw))
            for (s, e) in epochs
        ]

        return epochs, epochs_bin

    def regions_samp2bin(self):
        """
        Convert regions from sample coordinates (inclusive end)
        to bin coordinates [start_bin, end_bin_exclusive).
        """

        regions_bin = {}

        for ch_id, r in self.regions.items():

            if r.size == 0:
                regions_bin[ch_id] = r.copy()
                continue

            r = r.astype(np.int64, copy=True)  # <-- safe copy here

            r[:, 0] //= self.bin_width_samples
            r[:, 1] = (r[:, 1] // self.bin_width_samples) + 1

            regions_bin[ch_id] = r

        self.regions_bin = regions_bin


    def _flatten_centers(self):
        """
        Flatten and sort all centers across channels
        """

        centers_by_channel = self.centers['by_channel']
        channel_ids        = self.centers['active_channels']


        ch_to_i = {ch: i for i, ch in enumerate(channel_ids)}

        # Count total
        total = 0
        n_by_ch = {}
        for ch in channel_ids:
            ctrs = np.asarray(centers_by_channel.get(ch, []))
            n = int(ctrs.size)
            n_by_ch[ch] = n
            total += n

        if total == 0:
            return (
                np.zeros((0,), dtype=np.float64),
                np.zeros((0,), dtype=np.int32),
                np.zeros((0,), dtype=np.int32),
            )

        centers_all = np.empty((total,), dtype=np.float64)
        ch_idx_all = np.empty((total,), dtype=np.int32)
        reg_idx_all = np.empty((total,), dtype=np.int32)

        k = 0
        for ch in channel_ids:
            n = n_by_ch[ch]
            if n == 0:
                continue
            ctrs = np.asarray(centers_by_channel[ch], dtype=np.float64)
            centers_all[k:k + n] = ctrs
            ch_idx_all[k:k + n] = np.int32(ch_to_i[ch])
            reg_idx_all[k:k + n] = np.arange(n, dtype=np.int32)
            k += n

        order = np.argsort(centers_all, kind="mergesort")

        centers_all_bin = centers_all // self.bin_width_samples

        self.centers_flat = {'in_samples': centers_all[order],
                            'in_bins'   :  centers_all_bin[order].astype(np.int32),
                            'ch_ids'    :  ch_idx_all[order],
                            'region_ids':  reg_idx_all[order]}

        return


    def _build_bin_idx(self):
        """
        Returns:
            centers_bin_idx[ch] = bin index for each center occurrence
            (same length as centers_by_channel[ch])
        """

        centers_by_channel = self.centers_by_channel
        active_channels = self.active_channels

        centers_bin_idx = {}

        for ch in active_channels:
            ctrs = centers_by_channel[ch]
            if ctrs.size == 0:
                centers_bin_idx[ch] = np.empty(0, dtype=np.int32)
                continue

            bins = (ctrs // self.bin_width_samples).astype(np.int32)
            centers_bin_idx[ch] = bins

        return centers_bin_idx



    # -------------------------
    # Core math helper
    # -------------------------

    @staticmethod
    def _overlap_fraction(region, template):
        s, e = region
        S, E = template

        inter_start = max(s, S)
        inter_end = min(e, E)
        if inter_end < inter_start:
            return 0.0

        inter_len = inter_end - inter_start + 1
        len_region = e - s + 1
        len_template = E - S + 1
        return inter_len / float(min(len_region, len_template))

    # -------------------------
    # Epoch execution
    # -------------------------

    def _run_epochs_parallel(self, ctx_bin, n_jobs_epochs, show_progress):
        n_epochs = len(ctx_bin["epochs"])
        epoch_results = [None] * n_epochs

        if n_jobs_epochs <= 1:
            epoch_iter = range(n_epochs)
            if show_progress:
                epoch_iter = tqdm(epoch_iter, desc="Epochs (global artifacts)")
            for e_idx in epoch_iter:
                epoch_results[e_idx] = self._run_epoch(e_idx, ctx_bin)
        else:
            pbar = tqdm(total=n_epochs, desc="Epochs (global artifacts)") if show_progress else None
            with ThreadPoolExecutor(max_workers=n_jobs_epochs) as ex:
                futures = {ex.submit(self._run_epoch, e_idx, ctx_bin): e_idx for e_idx in range(n_epochs)}
                for fut in as_completed(futures):
                    e_idx = futures[fut]
                    epoch_results[e_idx] = fut.result()
                    if pbar is not None:
                        pbar.update(1)
            if pbar is not None:
                pbar.close()

        return epoch_results

    def _run_epoch(self, e_idx, ctx_bin):
        epochs = ctx_bin["epochs"]
        support = ctx_bin["support_curve"]
        min_support = ctx_bin["min_support"]
        min_len = ctx_bin["min_len"]
        min_sep = ctx_bin["min_separation"]

        start, end = epochs[e_idx]  # end-exclusive
        if end <= start:
            return []

        s = support[start:end] # **END-EXCLUSIVE**
        offset = start

        # Step 1: threshold mask
        mask = (s >= min_support)

        if not np.any(mask):
            return []

        # Step 2: find contiguous True runs
        # pad with False at both ends for clean diff logic
        padded = np.concatenate(([False], mask, [False]))
        diff = np.diff(padded.astype(np.int8))

        run_starts = np.where(diff == 1)[0]
        run_ends = np.where(diff == -1)[0]

        # Convert to global intervals
        intervals = []
        for l0, l1 in zip(run_starts, run_ends):
            g0 = l0 + offset
            g1 = l1 + offset  # already end-exclusive

            if (g1 - g0) >= min_len:
                intervals.append([g0, g1])

        if not intervals:
            return []

        # Step 3: merge close intervals
        merged = [intervals[0]]

        for cur_start, cur_end in intervals[1:]:
            prev_start, prev_end = merged[-1]

            gap = cur_start - prev_end

            if gap <= min_sep:
                merged[-1][1] = max(prev_end, cur_end)
            else:
                merged.append([cur_start, cur_end])

        return merged

    def _collect_epoch_artifacts(self, epoch_results):
        intervals = []
        epoch_indices = []

        for epoch_index, epoch_intervals in enumerate(epoch_results):
            for interval in epoch_intervals:
                intervals.append(interval)
                epoch_indices.append(epoch_index)

        if not intervals:
            return np.empty((0, 2), dtype=int), []

        return np.asarray(intervals, dtype=int), epoch_indices


    def _run_epoch_centers(self, epoch_idx, ctx):
        """
          - slice global sorted centers by epoch extended window
          - sweep-line to propose seed times (high distinct-channel support)
          - build events from seeds (≤1 region per channel), refine by overlap
          - return assignments to merge in main thread
        """
        core_start, core_end = ctx["epoch_cores"][epoch_idx]
        ext_start, ext_end   = ctx["epoch_cores_ext"][epoch_idx]

        sup = ctx["suppression_samp"]


        centers_all = ctx["centers_all"]
        centers_all_bin_idx = ctx['centers_all_bin_idx']
        ch_idx_all = ctx["ch_idx_all"]
        region_idx_all = ctx["region_idx_all"]


        bin_w = self.bin_width_samples
        tol = ctx['center_tolerance_samp']

        # -------------------------
        # 0) slice centers
        # -------------------------

        L = int(np.searchsorted(centers_all, ext_start, side="left"))
        R = int(np.searchsorted(centers_all, ext_end, side="right"))

        if R <= L:
            return epoch_idx, [], []

        c = centers_all[L:R]
        ch = ch_idx_all[L:R]
        ri = region_idx_all[L:R]

        # -------------------------
        # 1) Sweep-line to find seed times
        # -------------------------
        min_num_channels = ctx["min_num_channels"]

        counts = np.zeros(ctx["num_channels"], dtype=np.int32)
        support = 0
        left = 0

        best = None  # (best_support, best_left, best_right)
        seeds = []
        last_seed = -np.inf

        for right in range(c.size):
            chR = ch[right] #which channel is on this right edge?
            if counts[chR] == 0: # is this channel existing in the count already?
                support += 1 # if no, then add it to the support count
            counts[chR] += 1 # and then, add it to the count
            # TODO must be able to do an array op instead of loop

            # enforce span <= 2*tol
            while c[right] - c[left] > 2 * tol: #reduce the size until it meets the center tolerance level
                chL = ch[left]
                counts[chL] -= 1
                if counts[chL] == 0:
                    support -= 1
                left += 1

            if support >= min_num_channels:
                t0 = 0.5 * (c[left] + c[right])
                if core_start <= t0 <= core_end:
                    if (best is None) or (support > best[0]):
                        best = (support, left, right)

            # Commit when window moved past best
            if best is not None:
                _, bestL, bestR = best
                t_best = 0.5 * (c[bestL] + c[bestR])
                if c[left] > c[bestR] + tol:
                    if t_best - last_seed > sup:
                        seeds.append(float(t_best))
                        last_seed = t_best
                    best = None

        if best is not None:
            _, bestL, bestR = best
            t_best = 0.5 * (c[bestL] + c[bestR])
            if (core_start <= t_best <= core_end) and (t_best - last_seed > sup):
                seeds.append(float(t_best))

        if not seeds:
            return epoch_idx, [], []

        # -------------------------
        # 2) Build events from seeds
        #    Use per-channel searchsorted on centers_by_channel (fast) to pick ≤1 region per channel.
        # -------------------------
        centers_by_channel = ctx["centers_by_channel"]
        regions = self.regions
        channel_ids = ctx["channel_ids"]
        region_overlap = ctx["region_overlap"]

        events_epoch = []
        assignments = []  # list of (ch_idx, reg_idx, ev_local)

        for seed_center in seeds:
            # Choose best (closest center) region per channel within ±tol
            cand = []      # (ch_idx, reg_idx, start, end)
            starts = []
            ends = []

            for ch_i, ch_id in enumerate(channel_ids):
                ctrs = centers_by_channel[ch_id]
                if ctrs.size == 0:
                    continue

                lo = np.searchsorted(ctrs, seed_center - tol, side="left")
                hi = np.searchsorted(ctrs, seed_center + tol, side="right")
                if hi <= lo:
                    continue

                # choose closest center within [lo, hi)
                # (scan is typically small; if not, you can binary-neighbor check instead)
                best_j = -1
                best_d = None
                for j in range(int(lo), int(hi)):
                    d = abs(float(ctrs[j]) - float(seed_center))
                    if (best_d is None) or (d < best_d):
                        best_d = d
                        best_j = j

                if best_j < 0:
                    continue

                s, e = regions[ch_id][best_j]
                cand.append((ch_i, int(best_j), int(s), int(e)))
                starts.append(int(s))
                ends.append(int(e))

            if len(cand) < min_num_channels:
                continue

            # robust template: median start/end
            S0 = int(np.median(np.asarray(starts, dtype=float)))
            E0 = int(np.median(np.asarray(ends, dtype=float)))
            if E0 < S0:
                continue

            matched = []
            matched_intervals = []
            matched_channels = set()

            for ch_i, r_i, s, e in cand:
                frac = self._overlap_fraction((s, e), (S0, E0))
                if frac >= region_overlap:
                    matched.append((ch_i, r_i, s, e))
                    matched_intervals.append((s, e))
                    matched_channels.add(channel_ids[ch_i])

            if len(matched_channels) < min_num_channels:
                continue

            S = min(s for (s, _) in matched_intervals)
            E = max(e for (_, e) in matched_intervals)
            center_final = 0.5 * (S + E)

            # Seed center is already constrained to core; no extra ownership rejection.
            event_dict = {
                "start_sample": int(S),
                "end_sample": int(E),
                "center_sample": float(center_final),
                "channels": sorted(matched_channels),
                "n_channels": int(len(matched_channels)),
            }

            ev_local = len(events_epoch)
            events_epoch.append(event_dict)

            for ch_i, r_i, _, _ in matched:
                assignments.append((int(ch_i), int(r_i), int(ev_local)))

        return epoch_idx, events_epoch, assignments

    # -------------------------
    # Merge results
    # -------------------------

    @staticmethod
    def _merge_epoch_results(epoch_results, channel_ids, region_membership):
        events = []

        for epoch_idx, events_epoch, assignments in epoch_results:
            if not events_epoch:
                continue

            offset = len(events)
            events.extend(events_epoch)

            # write assignments to global membership
            for ch_i, r_i, ev_local in assignments:
                ch_id = channel_ids[int(ch_i)]
                if region_membership[ch_id][int(r_i)] == -1:
                    region_membership[ch_id][int(r_i)] = offset + int(ev_local)

        return events, region_membership

    def _merge_artifacts(
            self,
            intervals: np.ndarray,
            epoch_indices,
            min_sep: int
    ):
        """
        Merge end-exclusive intervals [start, end) if the gap between consecutive
        intervals is <= min_sep.

        Returns
        -------
        merged : (m, 2) np.ndarray
            Merged intervals, sorted by start.
        merged_epoch_indices : list[list[int]]
            For each merged interval, the epoch indices of the original intervals
            that contributed to it (multiple if merges occurred).
        """
        intervals = np.asarray(intervals, dtype=np.int64)

        if intervals.size == 0:
            return np.empty((0, 2), dtype=np.int64), []

        epoch_indices = np.asarray(epoch_indices, dtype=np.int64)
        if len(epoch_indices) != len(intervals):
            raise ValueError("epoch_indices must have the same length as intervals")

        # stable sort by start, and apply same permutation to indices
        order = np.argsort(intervals[:, 0], kind="mergesort")
        intervals = intervals[order]
        epoch_indices = epoch_indices[order]

        merged = [intervals[0].tolist()]
        merged_idxs = [[int(epoch_indices[0])]]

        for (start, end), idx in zip(intervals[1:], epoch_indices[1:]):
            prev_start, prev_end = merged[-1]
            gap = start - prev_end

            if gap <= min_sep:
                merged[-1][1] = max(prev_end, end)
                merged_idxs[-1].append(int(idx))
            else:
                merged.append([int(start), int(end)])
                merged_idxs.append([int(idx)])

        return np.asarray(merged, dtype=np.int64), merged_idxs


class ChannelSupportCurve:
    """
    Calculate a single curve over time which counts number of unique active channels
    in each time bin. Does this fast by using boolean operations on bit words.

    Inputs:
        - regions_bin: dict keyed by channel id/name.
            Each value is an array of shape (n_regions, 2) with columns [start_bin,  end_bin_exclusive)
            representing above-threshold regions for that channel.

        - total_samples: total number of samples in the time slice
        - bin_width: number of samples per time bin

        - Up to user to pre-define what constitutes active channels.
            - E.g. threshold crossing regions

    Calculates from start to finish upon init


    Conceptual explanation of algorithm:
    -operate on representations e.g. 10111000...., number of bits corresponding to channels
    -1 or 0 indicates channel active or not
    -we call these `channel_states`
    -there is one per time bin
    -can set up and combine quickly using bit OR (faster than python loops)

    For each channel, every bin overlapped by one of its regions is marked active
    using fast slice-based OR operations.

    Finally, calculate number of ON bits per bin

    Output:
    support[b] = number of distinct channels whose regions overlap bin b.

    By default stores only:
      - support (num_bins,)

    Optionally store intermediate representations for debugging.
    """

    def __init__(
        self,
        regions_bin,
        total_samples: int,
        bin_width: int,
        store_channel_states: bool = False,
    ):
        self.regions_bin = regions_bin
        self.num_channels = len(self.regions_bin)
        self.bin_width = int(bin_width)


        self.num_bins = (total_samples + self.bin_width - 1) // self.bin_width if total_samples > 0 else 0
                        # we do (a+b-1) / b because it's equivalent to ceil(a / b), while staying completely in integers.
                        # doing this instead of np.ceil(a/b), which may have float conversion issues esp when the numbers are large

        self.W = (self.num_channels + 63) // 64  # uint64 words per bin

        channel_states = self._build_channel_states(self.regions_bin, self.num_bins, self.W)
        support = self._popcount_support(channel_states)

        self.support = support
        self.channel_states = channel_states if store_channel_states else None

    @staticmethod
    def _build_channel_states(regions_bin, num_bins, W):
        """
        Build channel_states (num_bins, W) bitset matrix directly from
        per-channel bin regions.

        regions_bin[ch_id] : array shape (n_regions, 2)
            Each row is [start_bin, end_bin_exclusive)

        For each region, marks:
            channel_states[start_bin:end_bin_exclusive, word] |= mask
        """

        if num_bins < 0:
            raise ValueError("num_bins must be >= 0")
        if W <= 0:
            raise ValueError("W must be >= 1")

        channel_states = np.zeros((num_bins, W), dtype=np.uint64)
        if num_bins == 0:
            return channel_states

        channel_ids = list(regions_bin.keys())

        for ch_idx, ch_id in enumerate(channel_ids):

            r = regions_bin.get(ch_id, None)
            if r is None or r.size == 0:
                continue

            # compute bit location for this channel
            word = ch_idx // 64
            bit = ch_idx % 64
            mask = np.uint64(1) << np.uint64(bit)

            # r is already [start_bin, end_bin_exclusive)
            starts = r[:, 0]
            ends = r[:, 1]

            # optionally clip to bounds (safe guard)
            starts = np.clip(starts, 0, num_bins)
            ends = np.clip(ends, 0, num_bins)

            for lo, hi in zip(starts, ends):
                if hi > lo:
                    channel_states[lo:hi, word] |= mask

        return channel_states

    @staticmethod
    def _popcount_support(channel_states: np.ndarray) -> np.ndarray:
        if hasattr(np, "bit_count"):
            return np.bit_count(channel_states).sum(axis=1, dtype=np.int32)

        # Fallback LUT (rarely needed)
        lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
        return lut[channel_states.view(np.uint8)].sum(axis=1, dtype=np.int32)


class SupportPlotter():
    def __init__(self, artifacts, detection_params):

        self.artifacts = artifacts
        self.artifact_namemap = {'merged': 'bin',
                                 'unmerged': 'bin_unmerged', }

        self.support_curve = detection_params['support_curve']
        self.epochs_bin = detection_params['epochs'] #epochs in bin ids
        self.detection_params = {'support_threshold': detection_params['min_support'],
                                 'min_len': detection_params['min_len'],
                                 'min_separation': detection_params['min_separation']}



    def plot_artifact(self, ax, artifact_id, artifact_type, padding=10):
        if artifact_type == 'merged':
            b0, b1 = self.artifacts['bin'][artifact_id]
        elif artifact_type == 'unmerged':
            b0, b1 = self.artifacts['bin_unmerged'][artifact_id]

        # Apply padding
        b0_pad = max(0, b0 - padding)
        b1_pad = min(len(self.support_curve), b1 + padding)

        # Slice signal
        y = self.support_curve[b0_pad:b1_pad]

        # Plot local segment
        ax.plot(range(b0_pad, b1_pad), y, '.-')
        ax.axhline(y=self.detection_params['support_threshold'], linewidth=0.5, color='r')


        # Highlight artifact region
        ax.axvspan(b0, b1, alpha=0.3)

        ax.set_title(f"{artifact_type} #{artifact_id}, \n[{b0},{b1}]")

    def plot_merged_with_unmerged(self, merged_i, padding=10):
        """
        take as input an artifact id to plot (merged artifacts)
        plot that + pre_merge artifacts
        """
        epoch_ids = self.artifacts['bin_epoch_id'][merged_i]

        unmerged_i_all = []
        for e in epoch_ids:
            unmerged_i_all += [i for i, x in enumerate(self.artifacts['bin_unmerged_epoch_id']) if x == e]

        num_plots = len(unmerged_i_all) + 1

        fig, axes = plt.subplots(1, num_plots, sharex=True, sharey=True, figsize=(3 * num_plots, 3))
        self.plot_artifact(axes[0], merged_i, artifact_type='merged', padding=10)

        for plot_i, unmerged_i in enumerate(unmerged_i_all):
            ax = axes[plot_i + 1]
            self.plot_artifact(ax, unmerged_i, artifact_type='unmerged', padding=10)

    def plot_random_id(self, ax, artifact_type, padding=10):
        artifact_key = self.artifact_namemap[artifact_type]
        artifact_id = np.random.randint(self.artifacts[artifact_key].shape[0])

        self.plot_artifact(ax, artifact_id, artifact_type, padding)


class ChannelSupportCurve_centers:
    """
    DEPRECATED: previously used when region centers were used as channel support
    Calculate a single curve over time which counts number of unique active channels
    in each time bin. Does this fast by using boolean operations on bit words.
    Inputs:
        - active_bin_idx: across the entire time slice, vector of bin numbers where some given channel was active
            - e.g. [0, 5, 5...] means bin 0 was active, then 5, then 5 again
        - active_channel_idx: same indices as active_bin_index. The corresponding channel generating the activity in active_bin_idx
            - e.g. [1, 2, 3...]: channel 1 was active in bin 0, 2 in bin 5, 3 in bin 5
        - up to user to pre-define what constitutes active channels (function is agnostic).
            - E.g. threshold crossing, center of threshold crossing regions

    Calculates from start to finish upon init


    Conceptual explanation of algorithm:
    -operate on representations e.g. 10111000...., number of bits corresponding to channels
    -1 or 0 indicates channel active or not
    -each time bin has one of these
        - `channel_states`
    -can set up and combine quickly using bit OR (faster than python loops)

    Tolerance is in bins (tol_bins): i.e. for a given bin, want to ultimately count channel participation from +-tol_bins
    - first calculate `channel_states_expanded` from `channel_states`, again from bit OR of neighboring time bins

    Finally, calculate number of ON bits per bin

    Output:
    support[b] = number of distinct channels active
    within bins [b - tol_bins, b + tol_bins].

    By default stores only:
      - support (num_bins,)

    Optionally store intermediate representations for debugging.

    """

    def __init__(
        self,
        active_bin_idx: np.ndarray,
        active_channel_idx: np.ndarray,
        num_channels: int,
        tol_bins: int,
        store_channel_states: bool = False,
        store_channel_states_expanded: bool = False,
    ):
        self.num_channels = int(num_channels)
        self.tol_bins = int(tol_bins)
        if self.tol_bins < 0:
            raise ValueError("tol_bins must be >= 0")

        b = np.asarray(active_bin_idx, dtype=np.int64)
        ch = np.asarray(active_channel_idx, dtype=np.int64)

        #quick parameter range checks
        if b.shape != ch.shape:
            raise ValueError("active_bin_idx and active_channel_idx must have the same shape")

        if ch.size:
            ch_min = int(ch.min())
            ch_max = int(ch.max())
            if ch_min < 0 or ch_max >= self.num_channels:
                raise ValueError(
                    f"active_channel_idx out of range: min={ch_min}, max={ch_max}, num_channels={self.num_channels}")




        self.num_bins = int(b.max()) + tol_bins + 1 if b.size else 0
        self.W = (self.num_channels + 63) // 64  # uint64 words per bin

        channel_states = self._build_channel_states(b, ch, self.num_bins, self.W)
        channel_states_expanded = self._expand_channel_effects(channel_states, self.tol_bins)
        support = self._popcount_support(channel_states_expanded)

        self.support = support
        self.channel_states = channel_states if store_channel_states else None
        self.channel_states_expanded = channel_states_expanded if store_channel_states_expanded else None

    @staticmethod
    def _build_channel_states(b: np.ndarray, ch: np.ndarray, num_bins: int, W: int) -> np.ndarray:
        channel_states = np.zeros((num_bins, W), dtype=np.uint64)
        if b.size == 0 or num_bins == 0:
            return channel_states

        word = (ch // 64).astype(np.int64)
        bit  = (ch % 64).astype(np.int64)
        val  = (np.uint64(1) << bit.astype(np.uint64))

        key = b * W + word

        order = np.argsort(key, kind="mergesort")
        key_s = key[order]
        val_s = val[order]

        uniq, first = np.unique(key_s, return_index=True)
        reduced = np.bitwise_or.reduceat(val_s, first)

        bins_out = (uniq // W).astype(np.int64)
        word_out = (uniq %  W).astype(np.int64)

        channel_states[bins_out, word_out] = reduced
        return channel_states

    @staticmethod
    def _expand_channel_effects(channel_states: np.ndarray, k: int) -> np.ndarray:
        k = int(k)
        if k <= 0:
            return channel_states.copy()

        num_bins, W = channel_states.shape
        channel_states_expanded = np.zeros((num_bins, W), dtype=np.uint64)

        for s in range(-k, k + 1):
            if s < 0:
                channel_states_expanded[-s:] |= channel_states[: num_bins + s]
            elif s > 0:
                channel_states_expanded[: num_bins - s] |= channel_states[s:]
            else:
                channel_states_expanded |= channel_states

        return channel_states_expanded

    @staticmethod
    def _popcount_support(channel_states: np.ndarray) -> np.ndarray:
        if hasattr(np, "bit_count"):
            return np.bit_count(channel_states).sum(axis=1, dtype=np.int32)

        # Fallback LUT (rarely needed)
        lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
        return lut[channel_states.view(np.uint8)].sum(axis=1, dtype=np.int32)


#for debugging
def main():


    session_path = 'D:\\spikepipe_temp\\raw\\EC19\\2025-10-19_11-19-44\\'
    filepath = os.path.join(session_path, 'hp_filt')
    rec = si.load(filepath)

    thresh = 200
    det = NoiseRegionDetector(
        recording=rec,
        abs_threshold_uV=thresh,
        direction="both",
        chunk_size=None,
        channel_ids=rec.get_channel_ids()[0:128],
        show_progress=True,
        n_jobs=4,
    )

    det.load_crossings(output_folder=session_path, file_label=f"{thresh}uV");
    det.crossings_to_regions(join_size_ms=2, pad_pre_ms=1, pad_post_ms=1, debug=True)

    detart = ArtifactDetector(det, bin_width_samples=50)
    detart.detect_artifacts(n_shared_channels=0.8,
                            epoch_size_ms=100.0,
                            n_jobs_epochs=8,
                            show_progress=True)


if __name__ == "__main__":
    main()
