"""
setup_patches.py
Run this once after setting up the environment to apply bug fixes to
third-party packages.
"""

import sys
import os


def patch_spikeinterface_utils_ipywidgets():
    """
    Fix for SpikeInterface bug where np.diff returns a tuple/array instead
    of a scalar, causing a TypeError in the ipywidgets backend.
    """
    try:
        import spikeinterface.widgets.utils_ipywidgets as u
        filepath = u.__file__

        with open(filepath, 'r') as f:
            content = f.read()

        old = 'delta_s = np.diff(self.frame_range) / sampling_frequency'
        new = 'delta_s = (self.frame_range[1] - self.frame_range[0]) / sampling_frequency'

        if new in content:
            print('[SKIP] spikeinterface utils_ipywidgets — already patched')
            return

        if old in content:
            content = content.replace(old, new)
            with open(filepath, 'w') as f:
                f.write(content)
            print(f'[OK]   spikeinterface utils_ipywidgets patched: {filepath}')
        else:
            print(f'[WARN] spikeinterface utils_ipywidgets — pattern not found, may already be fixed upstream')

    except ImportError:
        print('[SKIP] spikeinterface not installed — skipping')


def patch_viewephys_data_model():
    """
    Fix for viewephys bug where shank_ids is called as a property instead
    of a method, causing AttributeError with Neuropixels probes.
    Also fixes empty string shank_ids that cannot be converted to int.
    """
    try:
        import viewephys.data_model as dm
        filepath = dm.__file__

        with open(filepath, 'r') as f:
            content = f.read()

        # Fix 1 — missing parentheses on get_probe()
        old1 = 'or self.first_recording.get_probe.shank_ids[0] == ""'
        new1 = 'or self.first_recording.get_probe().shank_ids[0] == ""'

        # Fix 2 — empty string shank_ids cannot be cast to int
        old2 = '"shank": probe.shank_ids.astype(int),'
        new2 = '"shank": np.array([int(s) if s != "" else 0 for s in probe.shank_ids]),'

        changed = False

        if old1 in content:
            content = content.replace(old1, new1)
            changed = True
            print(f'[OK]   viewephys data_model get_probe() parentheses fixed')
        elif new1 in content:
            print('[SKIP] viewephys data_model get_probe() — already patched')
        else:
            print('[WARN] viewephys data_model get_probe() — pattern not found')

        if old2 in content:
            content = content.replace(old2, new2)
            changed = True
            print(f'[OK]   viewephys data_model shank_ids int conversion fixed')
        elif new2 in content:
            print('[SKIP] viewephys data_model shank_ids — already patched')
        else:
            print('[WARN] viewephys data_model shank_ids — pattern not found')

        if changed:
            with open(filepath, 'w') as f:
                f.write(content)
            print(f'       File updated: {filepath}')

    except ImportError:
        print('[SKIP] viewephys not installed — skipping')


def patch_viewephys_view():
    """
    Fix for viewephys Qt inheritance bug where Ui_MainWindow does not call
    super().__init__() before calling Qt methods, causing RuntimeError on
    some Qt backends.
    """
    try:
        import viewephys.viewer.view as v
        filepath = v.__file__

        with open(filepath, 'r') as f:
            content = f.read()

        old = '    def __init__(self):\n        self.setObjectName'
        new = '    def __init__(self):\n        super().__init__()\n        self.setObjectName'

        if new in content:
            print('[SKIP] viewephys viewer/view.py — already patched')
            return

        if old in content:
            content = content.replace(old, new)
            with open(filepath, 'w') as f:
                f.write(content)
            print(f'[OK]   viewephys viewer/view.py Qt __init__ fixed: {filepath}')
        else:
            print('[WARN] viewephys viewer/view.py — pattern not found, may already be fixed upstream')

    except ImportError:
        print('[SKIP] viewephys not installed — skipping')


if __name__ == '__main__':
    print('Applying patches...\n')
    patch_spikeinterface_utils_ipywidgets()
    patch_viewephys_data_model()
    patch_viewephys_view()
    print('\nDone. Please restart your Jupyter kernel.')
