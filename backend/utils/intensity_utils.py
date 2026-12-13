"""Point intensities as CLAIM's dataset prepares them: equalized by rank, then every 0
lifted, since the kernels read an intensity of 0 as an empty pixel."""

import numpy as np

# The CUDA kernels read an intensity of 0 as a pixel without a LiDAR point.
ZERO_INTENSITY = 1e-3


def equalize_intensity(intensity: np.ndarray, bins: int = 256) -> np.ndarray:
    """Histogram equalization of point intensities by rank: the point of rank r among N
    takes floor(bins * r / N) / bins, the rank formula of DVL [18].

    Points of equal intensity share the mid-rank of their group (the average of the ranks
    they occupy), so the equalized value is a function of the intensity. This tie rule is
    the fork's own: the released loop ranked ties by their position in the array and DVL's
    code by whatever order std::sort leaves them, both giving equal intensities different
    values. Without ties every point keeps the value the released loop gave it.

    Args:
        intensity: Intensities of the points, any shape (e.g. Open3D's N x 1), which the
            result keeps.
        bins: Levels the values are equalized to.
    """
    values = intensity.reshape(-1)
    count = len(values)
    order = np.argsort(values, kind="stable")
    ordered = values[order]
    starts = np.flatnonzero(np.r_[True, ordered[1:] != ordered[:-1]])
    ends = np.r_[starts[1:], count]
    ranks = np.repeat((starts + ends - 1) / 2.0, ends - starts)
    equalized = np.empty_like(values)
    equalized[order] = np.floor(ranks / count * bins) / bins
    return equalized.reshape(intensity.shape)


def lift_zero_intensity(intensity: np.ndarray) -> np.ndarray:
    """The intensities with every 0 raised to ZERO_INTENSITY, so that no point reads as an
    empty pixel.

    Args:
        intensity: Intensities of the points, any shape.
    """
    lifted = intensity.copy()
    lifted[lifted == 0.0] = ZERO_INTENSITY
    return lifted
