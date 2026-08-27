import json
import numpy as np
from copy import deepcopy

from jedi.inference.utils import to_list


def form_si_probe(contact_positions_per_shank, contact_ids_per_shank, shank_template):
    """
    Build a SpikeInterface-friendly probe dict from multiple shanks' contact positions and contact IDs.

    Parameters
    ----------
    contact_positions_per_shank : list[list[list[float]]]
        Outer list: shanks. Inner list: contact positions for a shank.
        Each contact position is [x, y] or [x, y, z].

    contact_ids_per_shank : list[list[int]]
        Outer list: shanks. Inner list: contact IDs for that shank.
        Must match length of each contact_positions entry.

    shank_template : dict
        Template dict containing fields like 'contact_shapes',
        'contact_shape_params', 'contact_plane_axes', etc.

    Returns
    -------
    dict
        Probe dictionary with:
          - 'contact_positions' : flattened list of all contacts
          - 'contact_ids'       : flattened list of all IDs
          - 'shank_ids'         : per-contact shank ID (0, 1, 2, ...)
          - broadcasted fields  : e.g. 'contact_shapes', 'contact_shape_params',
                                  'contact_plane_axes' replicated to match contact count
    """

    # --- Flatten positions, ids, and create shank_ids ---
    all_positions = []
    all_contact_ids = []
    all_shank_ids = []

    for sid, (positions, ids) in enumerate(zip(contact_positions_per_shank, contact_ids_per_shank)):
        if len(positions) != len(ids):
            raise ValueError(f"Shank {sid} has mismatched positions ({len(positions)}) and ids ({len(ids)}).")
        for pos, cid in zip(positions, ids):
            all_positions.append(list(pos))
            all_contact_ids.append(cid)
            all_shank_ids.append(sid)

    n_total = len(all_positions)
    if n_total == 0:
        raise ValueError("No contact positions provided.")
    ndim = len(all_positions[0])

    # --- Build probe dict ---
    probe = deepcopy(shank_template)
    probe["contact_positions"] = all_positions
    probe["contact_ids"] = all_contact_ids
    probe["shank_ids"] = all_shank_ids
    probe["ndim"] = ndim

    # --- Helper to broadcast template fields ---
    def broadcast_field(field):
        if field not in probe:
            return
        val = probe[field]
        if isinstance(val, list) and len(val) == n_total:
            probe[field] = [deepcopy(v) for v in val]
        else:
            probe[field] = [deepcopy(val) for _ in range(n_total)]

    for field in ("contact_shapes", "contact_shape_params", "contact_plane_axes"):
        broadcast_field(field)

    # --- Default contact_plane_axes ---
    if ndim == 2:
        axes = [[1.0, 0.0], [0.0, 1.0]]
    elif ndim == 3:
        axes = [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]  # X–Z plane
    probe["contact_plane_axes"] = [deepcopy(axes) for _ in range(n_total)]

    return probe

def generate_V_sites(
    bottom_xyz,
    num_sites=32,
    dz=25,
    spacing_bottom=22,
    spacing_top=52,
    is_2d=True
):
    """
    Returns a list of [x, y, z] (3D) or [x, z] (2D) for 'num_sites' channels.
    for V shaped site layout e.g. ASSY-325D-H7 where the sites zig-zag their way to the top but with increasing horizontal width

    - Bottom channel starts at bottom_xyz.
    - Each next channel is +dz in z.
    - spacing_bottom: horizontal distance between the lowest (offset by dz) pair of sites, bottom of V
    - spacing_top: horizontal distance between the highest (offset by dz) pair of sites, top of V
      alternating left/right each step.
            by knowing spacing start and spacing end + num total sites, we calculate with each zig/zag
            what is the increment in horizontal width compared to previous

    - If is_2d=True, y is ignored and the output is [x, z].
      bottom_xyz may be length 2 (x, z) or 3 (x, y, z) in that case.
    """

    # Resolve starting coordinates
    if is_2d:
        if len(bottom_xyz) == 3:
            x0, _, z0 = bottom_xyz
        elif len(bottom_xyz) == 2:
            x0, z0 = bottom_xyz
        else:
            raise ValueError("For is_2d=True, bottom_xyz must be (x, z) or (x, y, z).")
    else:
        if len(bottom_xyz) != 3:
            raise ValueError("For 3D output, bottom_xyz must be (x, y, z).")
        x0, y0, z0 = bottom_xyz

    # Handle trivial case
    if num_sites < 2:
        if is_2d:
            return [[int(round(x0)), int(round(z0))]]
        else:
            return [[int(round(x0)), int(round(y0)), int(round(z0))]]

    # Build step sizes (linear from spacing_start to spacing_end)
    n_steps = num_sites - 1
    if n_steps == 1:
        step_sizes = [spacing_bottom]
    else:
        inc = (spacing_top - spacing_bottom) / (n_steps - 1)
        step_sizes = [spacing_bottom + i * inc for i in range(n_steps)]

    # Initialize
    if is_2d:
        x, z = float(x0), float(z0)
        coords = [[int(round(x)), int(round(z))]]
    else:
        x, y, z = float(x0), float(y0), float(z0)
        coords = [[int(round(x)), int(round(y)), int(round(z))]]

    # Generate positions
    for k, s in enumerate(step_sizes, start=1):
        z += dz  # vertical along z
        if k % 2 == 1:
            x -= s  # odd: left
        else:
            x += s  # even: right

        if is_2d:
            coords.append([int(round(x)), int(round(z))])
        else:
            coords.append([int(round(x)), int(round(y)), int(round(z))])

    return coords


from copy import deepcopy
import numpy as np


def duplicate_probe(shank_sites, shank_site_ids, n=2, x_offset=0):
    """Used by initial probe generating scripts (in probe_scripts)
    to create a probe map that is multiple copies of the same probe
    (e.g. dual implants).

    Parameters
    ----------
    shank_sites : list
        One entry per shank, containing xy coordinates.
    shank_site_ids : list
        One entry per shank, containing site ids in the recording system.
    n : int, default=2
        Number of times to duplicate the probe.
    x_offset : int or float, default=0
        X offset to add for each duplicate. The original copy gets 0 offset,
        the first duplicate gets 1 * x_offset, the second gets 2 * x_offset, etc.

    Returns
    -------
    shank_sites_n : list
        Duplicated shank_sites with independent copies and shifted x positions.
    shank_site_ids_n : list
        Duplicated shank_site_ids with unique channel ids for each copy.
    """
    if n < 1:
        raise ValueError("n must be >= 1")
    if not shank_site_ids:
        raise ValueError("shank_site_ids must not be empty")

    shank_site_ids = [np.asarray(s) for s in shank_site_ids]
    last_channel_id = np.concatenate(shank_site_ids).max()
    channel_block_size = last_channel_id + 1

    shank_sites_n = []
    shank_site_ids_n = []

    for i in range(n):
        for sites, ids in zip(shank_sites, shank_site_ids):
            sites_copy = deepcopy(sites)

            # add x offset to first column
            sites_copy = np.asarray(sites_copy).copy()
            sites_copy[:, 0] += i * x_offset

            shank_sites_n.append(sites_copy.tolist())
            shank_site_ids_n.append((ids + i * channel_block_size).tolist())

    return shank_sites_n, shank_site_ids_n



def check_channel_ids(shank_site_ids):
    """
    Check that channel IDs are contiguous from 0 to max_id.

    Parameters
    ----------
    shank_site_ids : list
        List (per shank) of channel id arrays/lists.

    Raises
    ------
    ValueError
        If channel IDs are not exactly [0, ..., max_id].
    """

    ids = np.array(shank_site_ids).flatten()
    max_id = ids.max()

    expected = np.arange(max_id + 1)

    if not np.array_equal(np.sort(ids), expected):
        raise ValueError(
            f"Channel IDs must be contiguous from 0 to {max_id}, "
            f"but got {np.sort(ids)}"
        )
    else:
        print("check_channel_ids() passed. ids are contiguous from 0 to max")



def spikeface2ks(fn, savepath=None):
    #load json file formatted for spikeinterface/probeinterface,
    #and convert it to kilosort format. current spikeinterface format is out of date, e.g. no kcoords arg


    with open(fn, "r", encoding="utf-8") as f:
        spikeface = json.load(f)

    spikeface = spikeface['probes']

    if len(spikeface) > 1:
        raise ValueError("More than one probe detected. Currently cannot handle")
    else:
        spikeface = spikeface[0]



    kilosort = {}

    kilosort['chanMap'] = spikeface['contact_ids'] #  channel indices, 1D np.array

    xy = np.array(spikeface['contact_positions'])
    kilosort['xc'] = xy[:, 0].tolist() # x coords (in um) of contact centers, 1D np.array
    kilosort['yc'] = xy[:, 1].tolist() # y-coords

    kilosort['kcoords'] = spikeface['shank_ids'] # shank / channel group of each contact. !!restricts sorting templates from KS >= 4.0.11
    kilosort['n_chan'] = len(spikeface['shank_ids']) # the number of channels.

    if savepath:
        pass


    return kilosort

def main(probe_name):
    fn = 'spikeface/'+probe_name+ '.json'
    probe=spikeface2ks(fn)

    fn = 'kilosort/'+probe_name + '.json'

    with open(fn, 'w') as f:
        json.dump(probe, f, indent=4)

if __name__ == "__main__":
    probe_name = '325D-H7_325D-H7'
    main(probe_name)