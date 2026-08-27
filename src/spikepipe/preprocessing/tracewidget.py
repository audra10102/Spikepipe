from spikeinterface.widgets.traces import TracesWidget
import matplotlib.pyplot as plt
import ipywidgets.widgets as widgets
from IPython.display import display
import ipywidgets.widgets as W
import numpy as np
import pandas as pd
from pathlib import Path
import threading

from spikeinterface.widgets.utils_ipywidgets import (
    check_ipywidget_backend,
    TimeSlider,
    ChannelSelector,
    ScaleWidget,
    EventSelector,
)

class ArtifactPlotter:
    """
    Wraps plot_traces for artifact browsing.

    Parameters
    ----------
    rec : spikeinterface Recording
    artifacts_fn : path to artifacts.csv
         CSV must be 2 columns: start_sample, end_sample
    """

    def __init__(self, rec, artifacts_fn,  output_fn=None):
        self.rec = rec
        self.artifacts_fn = artifacts_fn
        self.output_fn = output_fn


        self.artifacts = pd.read_csv(self.artifacts_fn).to_numpy()

        # Convert to spikeinterface-style events
        self.events = self._convert_to_events(self.artifacts)

    def _convert_to_events(self, artifacts):
        if isinstance(self.rec, dict):
            k = list(self.rec.keys())[0]
            rec = self.rec[k]
        else:
            rec = self.rec

        fs = rec.get_sampling_frequency()
        t0 = rec.get_start_time()

        start_samples = artifacts[:, 0].astype(np.int64)
        end_samples = artifacts[:, 1].astype(np.int64)

        start_times = start_samples / fs + t0
        durations = (end_samples - start_samples) / fs

        events = np.zeros(
            len(artifacts),
            dtype=[("time", "float64"),
                   ("duration", "float64"),
                   ("label", "U64")]
        )

        events["time"] = start_times
        events["duration"] = durations
        events["label"] = np.array([str(i) for i in range(len(artifacts))])

        return events

    def plot(self, time_range=(0, 10), mode="line", backend="ipywidgets", **kwargs):
        return plot_traces(
            self.rec,
            time_range=list(time_range),
            events=self.events,
            mode=mode,
            return_in_uV=True,
            backend=backend,
            artifacts_fn=self.artifacts_fn,
            output_fn=self.output_fn,
            **kwargs,
        )

def plot_traces(*args, **kwargs):
    return MyTracesWidget(*args, **kwargs)

class MyTracesWidget(TracesWidget):
    """
    Overwrites Spikeinterface.widgets.TracesWidget
    Has extra pair of editable boxes (Start/End time in seconds)
    shown under the EventSelector (ipywidgets backend only).

    Assumption: every event has start+end (duration exists).
    """

    def __init__(self, *args, **kwargs):
        print("MyTracesWidget is being used")

        # NEW: paths
        self.artifacts_fn = kwargs.pop("artifacts_fn", None)
        self.output_fn = kwargs.pop("output_fn", None)
        self.curated_fn = self._compute_curated_fn(self.artifacts_fn, self.output_fn)


        self.selected_event_color = kwargs.pop("selected_event_color", "C0")
        self.selected_event_alpha = kwargs.pop("selected_event_alpha", 0.4)

        self.other_event_color = kwargs.pop("other_event_color", "lightgray")
        self.other_event_alpha = kwargs.pop("other_event_alpha", 0.3)

        self._selected_event_index = None
        self._suppress_event_recentering = False

        # --- UNDO/REDO (jumping snapshots) ---
        self._undo_history_max = int(kwargs.pop("undo_history_max", 5))
        self._undo_stack = []
        self._redo_stack = []

        self._freeze_redraw = False

        super().__init__(*args, **kwargs)

    @staticmethod
    def _compute_curated_fn(artifacts_fn, output_fn):
        if output_fn is not None:
            return str(output_fn)
        if artifacts_fn is None:
            return None
        p = Path(str(artifacts_fn))
        # append "_curated" before suffix
        return str(p.with_name(p.stem + "_curated" + p.suffix))

    def _get_layers(self):
        if getattr(self, "layer_selector", None) is None:
            layer_keys = self.data_plot["layer_keys"]
        else:
            layer = self.layer_selector.value
            if layer == "ALL":
                layer_keys = self.data_plot["layer_keys"]
            else:
                layer_keys = [layer]

        if getattr(self, "mode_selector", None) is not None and self.mode_selector.value == "map":
            layer_keys = layer_keys[:1]

        return layer_keys

    def _update_event_time_boxes(self):
        """Refresh Start/End boxes from the currently selected event."""
        if getattr(self, "event_selector", None) is None:
            return
        if getattr(self, "event_start_box", None) is None or getattr(self, "event_end_box", None) is None:
            return

        events = self.event_selector.events
        if events is None or len(events) == 0:
            self.event_start_box.value = ""
            self.event_end_box.value = ""
            return

        idx = self.event_selector.value
        if idx is None:
            self.event_start_box.value = ""
            self.event_end_box.value = ""
            return

        idx = int(idx)
        if idx < 0 or idx >= len(events):
            self.event_start_box.value = ""
            self.event_end_box.value = ""
            return

        t0 = float(events["time"][idx])
        t1 = t0 + float(events["duration"][idx]) if "duration" in events.dtype.names else t0

        self.event_start_box.value = f"{t0:.6f}"
        self.event_end_box.value = f"{t1:.6f}"

    def _set_active_event(self, idx: int):
        if self.event_selector is None:
            return

        events = self.event_selector.events
        if events is None or len(events) == 0:
            return

        idx = int(np.clip(int(idx), 0, len(events) - 1))
        self._selected_event_index = idx

        self._suppress_event_recentering = True
        try:
            self.event_selector.value = idx
            if getattr(self, "_event_dropdown", None) is not None:
                self._event_dropdown.value = f"{idx} ({idx})"
        finally:
            self._suppress_event_recentering = False

        self._update_event_time_boxes()
        self._update_plot()

    def _current_events_array(self):
        events_list = None
        if hasattr(self, "next_data_plot"):
            events_list = self.next_data_plot.get("events", None)
        if events_list is None:
            events_list = self.data_plot.get("events", None)
        if events_list is None:
            return None, None
        seg_index = 0
        return events_list, seg_index

    def _recache_event_dropdown(self):
        """Cache the inner Dropdown widget from EventSelector (after set_events(), children can rebuild)."""
        self._event_dropdown = None
        for ch in getattr(self.event_selector, "children", ()):
            if hasattr(ch, "options") and hasattr(ch, "value"):
                self._event_dropdown = ch
                break

    def _set_events_array(self, new_events):
        """Replace the current segment’s events everywhere and refresh UI/plot.
        IMPORTANT: set_events() may rebuild children and reset selection -> recache dropdown AFTER set_events,
        then re-assert selection to prevent UI jumping to 0.
        """
        events_list, seg_index = self._current_events_array()
        if events_list is None:
            return

        events_list[seg_index] = new_events

        if "events" in self.data_plot and self.data_plot["events"] is not None:
            self.data_plot["events"][seg_index] = new_events
        if hasattr(self, "next_data_plot") and "events" in self.next_data_plot and self.next_data_plot["events"] is not None:
            self.next_data_plot["events"][seg_index] = new_events

        # update EventSelector FIRST (may reset selection internally)
        if getattr(self, "event_selector", None) is not None:
            if hasattr(self.event_selector, "set_events"):
                self.event_selector.set_events(new_events)
            else:
                self.event_selector.events = new_events

        # recache dropdown AFTER set_events()
        if getattr(self, "event_selector", None) is not None:
            self._recache_event_dropdown()

        # clamp selection
        if self._selected_event_index is not None:
            if len(new_events) == 0:
                self._selected_event_index = None
            else:
                self._selected_event_index = int(np.clip(int(self._selected_event_index), 0, len(new_events) - 1))

        # re-assert selection (prevents selector UI snapping to 0)
        if self.event_selector is not None and self._selected_event_index is not None:
            self._suppress_event_recentering = True
            try:
                self.event_selector.value = int(self._selected_event_index)
                if self._event_dropdown is not None:
                    self._event_dropdown.value = f"{self._selected_event_index} ({self._selected_event_index})"
            finally:
                self._suppress_event_recentering = False

        # keep internal selection in sync
        if self.event_selector is not None:
            v = self.event_selector.value
            self._selected_event_index = int(v) if v is not None and 0 <= int(v) < len(new_events) else None

        self._update_event_time_boxes()
        self._update_plot()

    def _update_plot(self, change=None):
        if getattr(self, "_freeze_redraw", False):
            return
        super()._update_plot(change=change)

    def _push_history(self):
        events_list, seg_index = self._current_events_array()
        if events_list is None:
            return
        cur = events_list[seg_index]
        if cur is None:
            return

        snap = {
            "events": cur.copy(),
            "slider": getattr(self, "time_slider", None).value if getattr(self, "time_slider", None) is not None else None,
            "selected": self._selected_event_index,
        }

        self._undo_stack.append(snap)
        if len(self._undo_stack) > self._undo_history_max:
            self._undo_stack.pop(0)

        self._redo_stack.clear()

    def undo(self):
        if len(self._undo_stack) == 0:
            return

        events_list, seg_index = self._current_events_array()
        if events_list is None:
            return
        cur = events_list[seg_index]
        if cur is None:
            return

        self._freeze_redraw = True
        try:
            self._redo_stack.append({
                "events": cur.copy(),
                "slider": self.time_slider.value,
                "selected": self._selected_event_index,
            })
            if len(self._redo_stack) > self._undo_history_max:
                self._redo_stack.pop(0)

            prev = self._undo_stack.pop()

            self._selected_event_index = prev.get("selected", None)
            self._set_events_array(prev["events"])

            if prev.get("slider", None) is not None:
                self.time_slider.value = prev["slider"]

            # restore selection LAST (and dropdown string)
            if prev.get("selected", None) is not None and self.event_selector is not None:
                self._suppress_event_recentering = True
                try:
                    self._selected_event_index = int(prev["selected"])
                    self.event_selector.value = int(prev["selected"])
                    if getattr(self, "_event_dropdown", None) is not None:
                        self._event_dropdown.value = f"{int(prev['selected'])} ({int(prev['selected'])})"
                finally:
                    self._suppress_event_recentering = False

        finally:
            self._freeze_redraw = False

        self._retrieve_traces()
        self._update_event_time_boxes()
        self._update_plot()
        self._update_event_count_label()

    def redo(self):
        if len(self._redo_stack) == 0:
            return

        events_list, seg_index = self._current_events_array()
        if events_list is None:
            return
        cur = events_list[seg_index]
        if cur is None:
            return

        self._freeze_redraw = True
        try:
            self._undo_stack.append(
                {
                    "events": cur.copy(),
                    "slider": self.time_slider.value if getattr(self, "time_slider", None) is not None else None,
                    "selected": self._selected_event_index,
                }
            )
            if len(self._undo_stack) > self._undo_history_max:
                self._undo_stack.pop(0)

            nxt = self._redo_stack.pop()

            self._selected_event_index = nxt.get("selected", None)
            self._set_events_array(nxt["events"])

            if nxt.get("slider", None) is not None and getattr(self, "time_slider", None) is not None:
                self.time_slider.value = nxt["slider"]

            if nxt.get("selected", None) is not None and self.event_selector is not None:
                self._suppress_event_recentering = True
                try:
                    self._selected_event_index = int(nxt["selected"])
                    self.event_selector.value = int(nxt["selected"])
                    if getattr(self, "_event_dropdown", None) is not None:
                        self._event_dropdown.value = f"{int(nxt['selected'])} ({int(nxt['selected'])})"
                finally:
                    self._suppress_event_recentering = False

        finally:
            self._freeze_redraw = False

        self._retrieve_traces()
        self._update_event_time_boxes()
        self._update_plot()
        self._update_event_count_label()

    def consume(self):
        """
        Merge the currently selected event with all events that overlap it
        (NO chaining). Keep the current view window unchanged and select
        the merged event after reindex.
        """
        if getattr(self, "event_selector", None) is None:
            return

        events = self.event_selector.events
        if events is None or len(events) == 0:
            return
        if "time" not in events.dtype.names or "duration" not in events.dtype.names:
            return

        idx = self.event_selector.value
        if idx is None:
            return
        idx = int(idx)

        slider_before = self.time_slider.value if getattr(self, "time_slider", None) is not None else None

        starts = events["time"].astype(float)
        ends = starts + events["duration"].astype(float)

        S0 = float(starts[idx])
        S1 = float(ends[idx])

        mask = (starts < S1) & (ends > S0)
        overlap_count = int(np.count_nonzero(mask))
        if overlap_count <= 1:
            return

        M0 = float(np.min(starts[mask]))
        M1 = float(np.max(ends[mask]))
        dur = float(M1 - M0)

        self._push_history()

        keep = events[~mask]

        merged = np.zeros(1, dtype=events.dtype)
        merged["time"][0] = M0
        merged["duration"][0] = dur
        merged["label"][0] = "MERGED__TEMP__"

        new_events = np.concatenate([keep, merged], axis=0)

        order = np.argsort(new_events["time"].astype(float), kind="mergesort")
        new_events = new_events[order]

        merged_idx_arr = np.where(new_events["label"] == "MERGED__TEMP__")[0]
        merged_idx = int(merged_idx_arr[0]) if len(merged_idx_arr) else 0

        for i in range(len(new_events)):
            new_events["label"][i] = str(i)

        self._freeze_redraw = True
        self._suppress_event_recentering = True
        try:
            self._selected_event_index = merged_idx
            self._set_events_array(new_events)

            if slider_before is not None:
                self.time_slider.value = slider_before

            if self.event_selector is not None:
                self.event_selector.value = int(merged_idx)
                if getattr(self, "_event_dropdown", None) is not None:
                    self._event_dropdown.value = f"{merged_idx} ({merged_idx})"

        finally:
            self._suppress_event_recentering = False
            self._freeze_redraw = False

        self._retrieve_traces()
        self._update_event_time_boxes()
        self._update_plot()
        self._update_event_count_label()

    def add_event(self, offset_frac=0.10, width_frac=0.08, min_frames=20):
        """
        Add a new event slightly left of view center.
        Duration scales with current view width (zoom-aware).
        Keeps current view unchanged and selects new event.
        """
        if getattr(self, "event_selector", None) is None:
            return

        events = self.event_selector.events
        if events is None:
            return
        if "time" not in events.dtype.names or "duration" not in events.dtype.names or "label" not in events.dtype.names:
            return

        # Save current view window (prevents jumping)
        slider_before = self.time_slider.value if getattr(self, "time_slider", None) is not None else None

        # Determine current visible time range in seconds
        if hasattr(self, "_time_range") and self._time_range is not None:
            t_view_start, t_view_end = float(self._time_range[0]), float(self._time_range[1])
            seg_index = self.time_slider.value[2] if slider_before is not None else 0
        else:
            start_frame, end_frame, seg_index = self.time_slider.value
            fs = float(self.rec0.get_sampling_frequency())
            t0_seg = float(self.rec0.get_start_time(segment_index=seg_index))
            t_view_start = start_frame / fs + t0_seg
            t_view_end = end_frame / fs + t0_seg

        W = float(t_view_end - t_view_start)
        if W <= 0:
            return

        fs = float(self.rec0.get_sampling_frequency())
        t0_seg = float(self.rec0.get_start_time(segment_index=seg_index))
        nframes = int(self.rec0.get_num_samples(segment_index=seg_index))
        t_seg_end = t0_seg + nframes / fs

        # Place slightly left of center; duration scales with zoom
        center = 0.5 * (t_view_start + t_view_end)
        t_anchor = center - offset_frac * W

        dur = max(min_frames / fs, width_frac * W)
        t0 = t_anchor - 0.5 * dur
        t1 = t_anchor + 0.5 * dur

        # Clamp to segment bounds and enforce minimum duration
        t0 = max(t0, t0_seg)
        t1 = min(t1, t_seg_end)
        if t1 - t0 < (min_frames / fs):
            t1 = min(t0 + (min_frames / fs), t_seg_end)
            if t1 <= t0:
                return

        # Undo snapshot
        self._push_history()

        # Append new event with temporary label, then sort + relabel
        new_evt = np.zeros(1, dtype=events.dtype)
        new_evt["time"][0] = float(t0)
        new_evt["duration"][0] = float(t1 - t0)
        new_evt["label"][0] = "NEW__TEMP__"

        new_events = np.concatenate([events, new_evt], axis=0)

        order = np.argsort(new_events["time"].astype(float), kind="mergesort")
        new_events = new_events[order]

        new_idx_arr = np.where(new_events["label"] == "NEW__TEMP__")[0]
        new_idx = int(new_idx_arr[0]) if len(new_idx_arr) else (len(new_events) - 1)

        for i in range(len(new_events)):
            new_events["label"][i] = str(i)

        # Apply without changing view
        self._freeze_redraw = True
        self._suppress_event_recentering = True
        try:
            self._selected_event_index = new_idx
            self._set_events_array(new_events)

            if slider_before is not None:
                self.time_slider.value = slider_before

            if self.event_selector is not None:
                self.event_selector.value = int(new_idx)
                if getattr(self, "_event_dropdown", None) is not None:
                    self._event_dropdown.value = f"{new_idx} ({new_idx})"
        finally:
            self._suppress_event_recentering = False
            self._freeze_redraw = False

        # One clean redraw
        self._retrieve_traces()
        self._update_event_time_boxes()
        self._update_plot()
        self._update_event_count_label()

    def delete_selected_event(self):
        """
        Delete the currently selected event. Reindex labels. Keep the current
        view window unchanged. Selection becomes a nearby valid index.
        """
        if getattr(self, "event_selector", None) is None:
            return

        events = self.event_selector.events
        if events is None or len(events) == 0:
            return
        if "time" not in events.dtype.names:
            return

        idx = self.event_selector.value
        if idx is None:
            return
        idx = int(idx)

        slider_before = self.time_slider.value if getattr(self, "time_slider", None) is not None else None

        self._push_history()

        if len(events) == 1:
            new_events = events[:0].copy()
        else:
            new_events = np.delete(events, idx)

        if "label" in new_events.dtype.names:
            for i in range(len(new_events)):
                new_events["label"][i] = str(i)

        if len(new_events) == 0:
            new_idx = None
        else:
            new_idx = min(idx, len(new_events) - 1)

        self._freeze_redraw = True
        self._suppress_event_recentering = True
        try:
            self._selected_event_index = new_idx
            self._set_events_array(new_events)

            if slider_before is not None and getattr(self, "time_slider", None) is not None:
                self.time_slider.value = slider_before

            if new_idx is not None and self.event_selector is not None:
                self.event_selector.value = int(new_idx)
                if getattr(self, "_event_dropdown", None) is not None:
                    self._event_dropdown.value = f"{new_idx} ({new_idx})"
            else:
                self._selected_event_index = None

        finally:
            self._suppress_event_recentering = False
            self._freeze_redraw = False

        self._retrieve_traces()
        self._update_event_time_boxes()
        self._update_plot()
        self._update_event_count_label()

    def save_curated(self):
        """Save current events to curated CSV as start_sample,end_sample (int64)."""
        if self.curated_fn is None:
            print("No curated_fn available (artifacts_fn/output_fn not set).")
            return
        if getattr(self, "event_selector", None) is None:
            print("No event selector / events.")
            return

        events = self.event_selector.events
        if events is None:
            print("No events to save.")
            return

        # segment index from slider (single-seg ok)
        seg_index = 0
        if getattr(self, "time_slider", None) is not None:
            try:
                seg_index = int(self.time_slider.value[2])
            except Exception:
                seg_index = 0

        fs = float(self.rec0.get_sampling_frequency())
        t0_seg = float(self.rec0.get_start_time(segment_index=seg_index))

        starts = events["time"].astype(float)
        durs = events["duration"].astype(float)

        start_samples = np.round((starts - t0_seg) * fs).astype(np.int64)
        end_samples = start_samples + np.round(durs * fs).astype(np.int64)

        df = pd.DataFrame({"start_sample": start_samples, "end_sample": end_samples})

        # ensure parent directory exists
        Path(self.curated_fn).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(self.curated_fn, index=False)
        self._flash_status(f"{self.curated_fn} saved")



    def load_curated(self):
        """Load curated CSV and replace current events. Keeps view unchanged; pushes undo snapshot."""
        if self.curated_fn is None:
            print("No curated_fn available (artifacts_fn/output_fn not set).")
            return
        if not Path(self.curated_fn).exists():
            print(f"Curated file not found: {self.curated_fn}")
            return
        if getattr(self, "event_selector", None) is None:
            print("No event selector / events.")
            return

        slider_before = self.time_slider.value if getattr(self, "time_slider", None) is not None else None

        df = pd.read_csv(self.curated_fn)
        arr = df.to_numpy()
        if arr.shape[1] < 2:
            print("Curated CSV must have at least 2 columns: start_sample,end_sample")
            return

        start_samples = arr[:, 0].astype(np.int64)
        end_samples = arr[:, 1].astype(np.int64)

        seg_index = 0
        if slider_before is not None:
            try:
                seg_index = int(slider_before[2])
            except Exception:
                seg_index = 0

        fs = float(self.rec0.get_sampling_frequency())
        t0_seg = float(self.rec0.get_start_time(segment_index=seg_index))

        start_times = start_samples / fs + t0_seg
        durations = (end_samples - start_samples) / fs

        new_events = np.zeros(
            len(start_samples),
            dtype=[("time", "float64"), ("duration", "float64"), ("label", "U64")],
        )
        new_events["time"] = start_times.astype(np.float64)
        new_events["duration"] = durations.astype(np.float64)
        new_events["label"] = np.array([str(i) for i in range(len(new_events))], dtype="U64")

        # undo snapshot BEFORE replacing
        self._push_history()

        # apply without jumping view
        self._freeze_redraw = True
        self._suppress_event_recentering = True
        try:
            # select first event if exists, else None
            self._selected_event_index = 0 if len(new_events) > 0 else None
            self._set_events_array(new_events)

            if slider_before is not None:
                self.time_slider.value = slider_before

            if self._selected_event_index is not None and self.event_selector is not None:
                self.event_selector.value = int(self._selected_event_index)
                if getattr(self, "_event_dropdown", None) is not None:
                    self._event_dropdown.value = f"{self._selected_event_index} ({self._selected_event_index})"
        finally:
            self._suppress_event_recentering = False
            self._freeze_redraw = False

        self._retrieve_traces()
        self._update_event_time_boxes()
        self._update_plot()
        if hasattr(self, "_update_event_count_label"):
            self._update_event_count_label()

        self._flash_status(f"{self.curated_fn} loaded")

    def _flash_status(self, text, duration=4.0):
        """Show a temporary status message that disappears after `duration` seconds."""
        if getattr(self, "status_label", None) is None:
            return

        self.status_label.value = text

        def clear():
            # clear on main thread safely
            try:
                self.status_label.value = ""
            except Exception:
                pass

        t = threading.Timer(duration, clear)
        t.daemon = True
        t.start()

    def _update_event_count_label(self):
        """Update 'Events' label to show current count."""
        if getattr(self, "event_selector", None) is None:
            return

        events = self.event_selector.events
        n = len(events) if events is not None else 0

        if getattr(self, "_event_count_label", None) is not None:
            self._event_count_label.value = f"{n} Events"

    def _redraw_event_shading(self):
        if getattr(self, "event_selector", None) is None:
            return
        idx = self.event_selector.value
        if idx is None:
            return
        idx = int(idx)
        self._selected_event_index = idx

        events = self.event_selector.events
        if events is None or len(events) == 0:
            return
        if "time" not in events.dtype.names or "duration" not in events.dtype.names:
            return

        if self.event_start_box is None or self.event_end_box is None:
            return

        t0 = float(self.event_start_box.value)
        t1 = float(self.event_end_box.value)

        self._push_history()

        if t1 < t0:
            t0, t1 = t1, t0
            self.event_start_box.value = f"{t0:.6f}"
            self.event_end_box.value = f"{t1:.6f}"

        events["time"][idx] = t0
        events["duration"][idx] = t1 - t0

        self._update_plot()

    def _select_earliest_event_in_view(self):
        if getattr(self, "event_selector", None) is None:
            return

        events = self.event_selector.events
        if events is None or len(events) == 0:
            return
        if "time" not in events.dtype.names:
            return

        if hasattr(self, "_time_range") and self._time_range is not None:
            t_start, t_end = float(self._time_range[0]), float(self._time_range[1])
        else:
            start_frame, end_frame, seg_index = self.time_slider.value
            fs = self.rec0.get_sampling_frequency()
            t0 = self.rec0.get_start_time(segment_index=seg_index)
            t_start = start_frame / fs + t0
            t_end = end_frame / fs + t0

        starts = events["time"].astype(float)
        ends = starts + events["duration"].astype(float) if "duration" in events.dtype.names else starts

        mask = (starts < t_end) & (ends > t_start)
        if not np.any(mask):
            return

        idx_candidates = np.flatnonzero(mask)
        idx = int(idx_candidates[np.argmin(starts[idx_candidates])])

        self._suppress_event_recentering = True
        try:
            self.event_selector.value = idx
        finally:
            self._suppress_event_recentering = False

    # ---- KEY FIX: keep selection + shading + boxes in sync after slider moves ----
    def _retrieve_traces(self, change=None):
        super()._retrieve_traces(change=change)
        if getattr(self, "event_selector", None) is not None:
            v = self.event_selector.value
            try:
                v = int(v) if v is not None else None
            except Exception:
                v = None
            events = self.event_selector.events
            if events is None or v is None or v < 0 or v >= len(events):
                self._selected_event_index = None
            else:
                self._selected_event_index = v
        self._update_event_time_boxes()

    def _event_changed(self, change=None):
        if getattr(self, "event_selector", None) is not None:
            self._selected_event_index = self.event_selector.value

        self._update_event_time_boxes()

        if getattr(self, "_freeze_redraw", False):
            return

        if getattr(self, "_suppress_event_recentering", False):
            self._update_plot()
            return

        super()._event_changed(change=change)

    def _segment_changed(self, change=None):
        super()._segment_changed(change=change)
        if getattr(self, "event_selector", None) is not None:
            self._selected_event_index = self.event_selector.value
        self._update_event_time_boxes()

    def plot_ipywidgets(self, data_plot, **backend_kwargs):
        check_ipywidget_backend()

        self.next_data_plot = data_plot.copy()
        self.recordings = data_plot["recordings"]
        rec0 = self.rec0 = self.recordings[self.data_plot["layer_keys"][0]]

        cm = 1 / 2.54

        width_cm = backend_kwargs["width_cm"]
        height_cm = backend_kwargs["height_cm"]
        ratios = [0.07, 0.79, 0.14]

        with plt.ioff():
            output = widgets.Output()
            with output:
                self.figure, self.ax = plt.subplots(
                    figsize=(0.9 * ratios[1] * width_cm * cm, height_cm * cm),
                    layout="constrained",
                )
                self.figure.canvas.header_visible = False
                plt.show()

        if not self.rec0.has_time_vector(segment_index=data_plot["segment_index"]):
            times = None
            t_starts = [
                rec0.get_start_time(segment_index=segment_index) for segment_index in range(rec0.get_num_segments())
            ]
        else:
            times = [
                np.array(self.rec0.get_times(segment_index=segment_index))
                for segment_index in range(rec0.get_num_segments())
            ]
            t_starts = None

        self.time_slider = TimeSlider(
            durations=[rec0.get_duration(s) for s in range(rec0.get_num_segments())],
            sampling_frequency=rec0.sampling_frequency,
            time_range=data_plot["time_range"],
            times=times,
            t_starts=t_starts,
        )

        seg_index = data_plot["segment_index"]
        fs = rec0.sampling_frequency

        t_start, t_end = data_plot["time_range"]

        t0_seg = rec0.get_start_time(segment_index=seg_index)
        start_frame = int(round((t_start - t0_seg) * fs))
        end_frame = int(round((t_end - t0_seg) * fs))

        nframes = rec0.get_num_samples(segment_index=seg_index)
        start_frame = max(0, min(start_frame, nframes - 1))
        end_frame = max(start_frame + 1, min(end_frame, nframes))

        self.time_slider.value = (start_frame, end_frame, seg_index)

        if data_plot["events"] is not None:
            events_segment = data_plot["events"][data_plot["segment_index"]]
            self.event_selector = EventSelector(events=events_segment, time_slider=self.time_slider)
            self._selected_event_index = self.event_selector.value
            self._recache_event_dropdown()

            # Capture the "Events" label so we can update it dynamically
            self._event_count_label = None
            for ch in getattr(self.event_selector, "children", ()):
                if isinstance(ch, W.Label):
                    self._event_count_label = ch
                    break

            # Initialize label text
            self._update_event_count_label()

        else:
            self.event_selector = None

        self.colorbar = W.Checkbox(
            value=data_plot["with_colorbar"],
            description="Colorbar",
            indent=False,
            layout=W.Layout(width="90%"),
            align_items="center",
        )

        _layer_keys = data_plot["layer_keys"]
        if len(_layer_keys) > 1:
            _layer_keys = ["ALL"] + _layer_keys
            self.layer_selector = W.Dropdown(
                options=_layer_keys,
                layout=W.Layout(width="95%"),
            )
        else:
            self.layer_selector = None

        self.mode_selector = W.Dropdown(
            options=["line", "map"],
            value=data_plot["mode"],
            layout=W.Layout(width="95%"),
        )
        self.scaler = ScaleWidget()
        channel_ids = list(data_plot["channel_ids"])
        self.channel_selector = ChannelSelector(channel_ids)
        self.channel_selector.value = channel_ids

        # event action buttons (RIGHT SIDEBAR)
        buttons_col = None
        if self.event_selector is not None:
            self.consume_btn = W.Button(description="Consume", layout=W.Layout(width="95%"))
            self.add_btn = W.Button(description="Add", layout=W.Layout(width="95%"))
            self.del_btn = W.Button(description="Del", layout=W.Layout(width="95%"))
            self.save_btn = W.Button(description="Save", layout=W.Layout(width="90px"))
            self.load_btn = W.Button(description="Load", layout=W.Layout(width="90px"))

            self.status_label = W.Label(value="", layout=W.Layout(width="500px"))

            self.consume_btn.on_click(lambda _: self.consume())
            self.add_btn.on_click(lambda _: self.add_event())
            self.del_btn.on_click(lambda _: self.delete_selected_event())
            self.save_btn.on_click(lambda _: self.save_curated())
            self.load_btn.on_click(lambda _: self.load_curated())


            buttons_col = W.VBox(
                [self.consume_btn, self.add_btn, self.del_btn],
                layout=W.Layout(width="100%"),
                align_items="stretch",
            )

        def _on_key(event):
            k = getattr(event, "key", None)
            if not k:
                return
            if k in ("ctrl+left", "control+left"):
                self.time_slider.move_left()
            elif k in ("ctrl+right", "control+right"):
                self.time_slider.move_right()
            elif k in ("e", "E"):
                self._select_earliest_event_in_view()
            elif k in ("q", "Q"):
                self.add_event()


        self._on_key = _on_key
        self._mpl_key_cid = self.figure.canvas.mpl_connect("key_press_event", self._on_key)

        if self.event_selector is not None:
            self.event_start_box = W.Text(
                value="",
                description="t0",
                disabled=False,
                layout=W.Layout(width="100%"),
                style={"description_width": "80px"},
            )
            self.event_end_box = W.Text(
                value="",
                description="t1",
                disabled=False,
                layout=W.Layout(width="100%"),
                style={"description_width": "80px"},
            )
        else:
            self.event_start_box = None
            self.event_end_box = None

        def _on_click(event):
            if event.inaxes != self.ax:
                return
            if event.xdata is None:
                return

            x = float(event.xdata)
            x = f"{x:.8f}"

            if event.button == 1 and not getattr(event, "key", None):
                if self.event_start_box is not None:
                    self.event_start_box.value = x
                    self._redraw_event_shading()
            elif event.button == 3:
                if self.event_end_box is not None:
                    self.event_end_box.value = x
                    self._redraw_event_shading()
            elif event.button == 1 and getattr(event, "key", None) == "shift":
                if self.event_end_box is not None:
                    self.event_end_box.value = x
                    self._redraw_event_shading()

        if self.layer_selector is None:
            left_sidebar_elements = []
        else:
            left_sidebar_elements = [W.Label(value="layer"), self.layer_selector]

        left_sidebar_elements += [
            W.Label(value="Mode"),
            self.mode_selector,
            self.scaler,
            self.colorbar,
        ]
        left_sidebar = W.VBox(children=left_sidebar_elements, align_items="center")

        if self.event_selector is None:
            right_sidebar = self.channel_selector
        else:
            right_sidebar = W.VBox(
                children=[
                    self.channel_selector,
                    self.event_selector,
                    buttons_col
                ],
                align_items="center",
            )

        self.return_in_uV = data_plot["return_in_uV"]

        # Footer: ONLY start/end + undo/redo + slider (do NOT recreate consume/del here)
        if self.event_selector is not None:
            def _box_submitted(widget):
                self._redraw_event_shading()

            self.event_start_box.on_submit(_box_submitted)
            self.event_end_box.on_submit(_box_submitted)

            self.event_start_box.layout = W.Layout(width="260px")
            self.event_end_box.layout = W.Layout(width="260px")

            self.undo_btn = W.Button(description="Undo", layout=W.Layout(width="90px"))
            self.redo_btn = W.Button(description="Redo", layout=W.Layout(width="90px"))

            self.undo_btn.on_click(lambda _: self.undo())
            self.redo_btn.on_click(lambda _: self.redo())

            start_end_row = W.HBox(
                [self.event_start_box, self.event_end_box,
                        self.undo_btn, self.redo_btn, self.save_btn, self.load_btn
                        ],
                layout=W.Layout(width="100%", justify_content="flex-start", gap="12px"),
                align_items="center",


            )

            status_row = W.HBox(
                [self.status_label],
                layout=W.Layout(width="100%"),
                align_items="center",
            )
        else:
            start_end_row = W.Box()

        footer_box = W.VBox(
            [start_end_row, status_row, self.time_slider],
            layout=W.Layout(width="100%"),
            align_items="stretch",
        )

        self.widget = widgets.AppLayout(
            center=self.figure.canvas,
            footer=footer_box,
            left_sidebar=left_sidebar,
            right_sidebar=right_sidebar,
            pane_heights=[0, 6, 2.3],
            pane_widths=ratios,
        )

        self._mpl_click_cid = self.figure.canvas.mpl_connect("button_press_event", _on_click)

        self._retrieve_traces()
        self._update_plot()
        self._update_event_time_boxes()

        if self.layer_selector is not None:
            self.layer_selector.observe(self._retrieve_traces, names="value", type="change")

        self.time_slider.observe(self._retrieve_traces, names="value", type="change")
        self.channel_selector.observe(self._retrieve_traces, names="value", type="change")

        self.scaler.observe(self._update_plot, names="value", type="change")
        self.colorbar.observe(self._update_plot, names="value", type="change")

        self.mode_selector.observe(self._mode_changed, names="value", type="change")

        if self.event_selector is not None:
            self.event_selector.observe(self._event_changed, names="value", type="change")

        self.time_slider.segment_selector.observe(self._segment_changed, names="value", type="change")

        if backend_kwargs.get("display", True):
            display(self.widget)

    def plot_matplotlib(self, data_plot, **backend_kwargs):
        dp2 = dict(data_plot)
        dp2["events"] = None
        super().plot_matplotlib(dp2, **backend_kwargs)

        events = data_plot.get("events", None)
        if events is None:
            return

        seg_index = data_plot["segment_index"]
        events_segment = events[seg_index]
        if events_segment is None or len(events_segment) == 0:
            return

        ax = backend_kwargs.get("ax", None) or getattr(self, "ax", None)
        if ax is None:
            return

        for line in ax.lines:
            line.set_zorder(1)

        tmin, tmax = data_plot["time_range"]
        times = events_segment["time"]

        evt_mask = (times >= tmin) & (times < tmax)
        visible_indices = np.where(evt_mask)[0]

        selected_idx = getattr(self, "_selected_event_index", None)
        has_duration = (events_segment.dtype.names is not None) and ("duration" in events_segment.dtype.names)

        for idx in visible_indices:
            evt = events_segment[idx]
            t0 = float(evt["time"])

            is_selected = (selected_idx is not None) and (idx == selected_idx)

            color = self.selected_event_color if is_selected else self.other_event_color
            alpha = self.selected_event_alpha if is_selected else self.other_event_alpha

            if has_duration and evt["duration"] is not None:
                dur = float(evt["duration"])
                t1 = t0 + dur
                l = max(t0, tmin)
                r = min(t1, tmax)
                if r > l:
                    ax.axvspan(l, r, alpha=alpha, color=color, zorder=10)
            else:
                ax.axvline(t0, alpha=alpha, color=color)