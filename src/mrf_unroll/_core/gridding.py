import torch.nn as nn
from einops import rearrange

from .trajectory import GRID_OVERSAMPLING


def run_igrog(ksp, trj, mps, device):
    """Fit the scan-specific interpolation kernels and grid all coils."""
    from igrog.gridding import gridding_params
    from igrog.grogify import gridding_implicit_grogify
    from igrog.training import training_params

    gparams = gridding_params(
        num_inputs=3,
        kern_width=7,
        oversamp_grid=GRID_OVERSAMPLING,
        interp_readout=True,
        use_noise_cov=True,
        grid=True,
    )
    tparams = training_params(
        epochs=15,
        l2_reg=1e-5,
        loss=nn.L1Loss(),
    )

    grd_data = gridding_implicit_grogify(
        rearrange(ksp.to(device), "C T R K -> C K T R"),
        rearrange(trj.to(device), "T R K D -> K T R D"),
        mps.to(device),
        calc_noise_cov=False,
        grid_params=gparams,
        train_params=tparams,
    )

    ksp_grid = rearrange(grd_data["ksp_grd"], "C K T R -> C T R K")
    trj_grid = rearrange(grd_data["trj_grd"], "K T R D -> T R K D")
    return ksp_grid, trj_grid
