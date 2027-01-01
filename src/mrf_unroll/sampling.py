"""Group selection for time-interleaved spiral acquisitions."""

import numpy as np


def interleaved_indices(groups, trs, stride):
    tr = np.arange(trs)
    arm = stride * np.arange(groups)[:, None] + (-tr % stride)
    return arm, tr
