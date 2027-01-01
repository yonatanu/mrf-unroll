"""Optional NIfTI export in the supplied XYZ voxel order."""

import numpy as np


def map_geometry(protocol, affine_path=None, voxel_size_mm=None):
    """Validate user geometry before processing the scan."""
    try:
        import nibabel
    except ImportError as exc:
        raise ImportError("Install mrf-unroll[nifti] to write NIfTI maps") from exc
    if affine_path is not None:
        affine = np.load(affine_path, allow_pickle=False)
        if (
            affine.shape != (4, 4)
            or affine.dtype.kind not in "fiu"
            or not np.isfinite(affine).all()
            or not np.allclose(affine[3], [0, 0, 0, 1])
            or np.linalg.matrix_rank(affine[:3, :3]) < 3
        ):
            raise ValueError("Expected an invertible 4x4 voxel-to-RAS affine in mm")
        sizes = nibabel.affines.voxel_sizes(affine)
        return dict(voxel_size_mm=sizes.tolist(), affine_ras_mm=affine.tolist(), code=1)
    if voxel_size_mm is None:
        from .scanners import resolution_mm

        voxel_size_mm = [resolution_mm(protocol.scanner)["imaging"]] * 3
    sizes = np.asarray(voxel_size_mm, float)
    if sizes.shape != (3,) or not np.isfinite(sizes).all() or sizes.min() <= 0:
        raise ValueError("Expected three positive voxel sizes in mm")
    from .scanners import scanner_info

    return dict(
        voxel_size_mm=sizes.tolist(),
        axes_ras=scanner_info(protocol.scanner)["axes_ras"],
    )


def resolve_geometry(geometry, shape, shift_mm=None):
    """Map the centered FFT grid to RAS, accounting for the applied FOV shift."""
    if "affine_ras_mm" in geometry:
        return geometry
    signs = np.asarray(geometry["axes_ras"])
    matrix = np.diag(signs * geometry["voxel_size_mm"])
    affine = np.eye(4)
    affine[:3, :3] = matrix
    affine[:3, 3] = -matrix @ (np.asarray(shape) / 2)
    if shift_mm is not None:
        affine[:3, 3] -= signs * np.asarray(shift_mm)
    return dict(
        voxel_size_mm=geometry["voxel_size_mm"],
        affine_ras_mm=affine.tolist(),
        code=1 if shift_mm is not None else 2,
    )


def save_nifti(path, data, geometry):
    import nibabel as nib

    affine = np.asarray(geometry["affine_ras_mm"])
    image = nib.Nifti1Image(data, affine)
    image.header.set_xyzt_units("mm")
    image.set_sform(affine, code=geometry["code"])
    # Only sform can represent shear exactly.
    try:
        image.set_qform(affine, code=geometry["code"], strip_shears=False)
    except nib.spatialimages.HeaderDataError:
        image.set_qform(None, code=0)
    nib.save(image, path)
