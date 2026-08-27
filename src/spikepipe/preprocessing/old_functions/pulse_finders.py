import scipy.signal as scisig


def find_pulses(stream, pulse_width, thresh):
    """
    find pulses 1D channel
    pulse_width: expected width of pulse (number of samples)

    """
    if stream.ndim == 2:
        try:
            shortdim = stream.shape.index(1)
            if shortdim == 1:
                stream = stream[:, 0]
            else:
                stream = stream[0, :]
        except ValueError:
            raise ValueError('input must be a 1d array or 2d with dimension of length 1.')

    pulses = scisig.find_peaks(stream, plateau_size=pulse_width, height=thresh)

    crossing_idx = {'up': pulses[1]['left_edges'],
                    'down': pulses[1]['right_edges']}

    result = pd.DataFrame([])

    for label, idxs in crossing_idx.items():
        df = pd.DataFrame({'sample_num': idxs,
                           'sign': np.repeat(label, len(idxs))})

        result = pd.concat([result, df])

    result = result.sort_values('sample_num')
    result = result.reset_index(drop=True)

    return result

def find_xings(stream, thresh=None):
    """
    find threshold crossings in 1D channel
    """
    if stream.ndim == 2:
        try:
            shortdim = stream.shape.index(1)
            if shortdim == 1:
                stream = stream[:, 0]
            else:
                stream = stream[0, :]
        except ValueError:
            raise ValueError('input must be a 1d array or 2d with dimension of length 1.')


    stream_diff = np.diff(stream)

    crossing_idx = {'up': np.where(stream_diff > thresh)[0],
                    'down': np.where(stream_diff < -thresh)[0]}

    for k in crossing_idx:
        crossing_idx[k] += 1  # sample 0 in stream_diff corresponds to sample 1 in stream

    result = pd.DataFrame([])

    for label, idxs in crossing_idx.items():
        df = pd.DataFrame({'sample_num': idxs,
                           'sign': np.repeat(label, len(idxs))})

        result = pd.concat([result, df])

    result = result.sort_values('sample_num')
    result = result.reset_index(drop=True)

    return result

def find_pulses_gpt(stream, thresh, pulse_width=None, width_tol=0):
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