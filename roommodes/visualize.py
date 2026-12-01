"""3D visualization of room modes using PyVista/VTK.

Displays the magnitude of the normalized RMS modal pressure on a
relative dB scale over the room's boundary surfaces.
"""
from __future__ import annotations

import numpy as np
import pyvista as pv

from .geometry import VolumeMesh
from .solver import ModeResult

PRESSURE_CMAP = "jet"
SPL_REFERENCE_PRESSURE_PA_RMS = 20e-6
SPL_MAX_DB = 94.0
SPL_MIN_DB = 40.0


def build_grid(mesh: VolumeMesh) -> pv.UnstructuredGrid:
    """Build a PyVista UnstructuredGrid (tetrahedra) from a VolumeMesh."""
    n = mesh.tets.shape[0]
    connectivity = np.hstack(
        [np.full((n, 1), 4, dtype=np.int64), mesh.tets.astype(np.int64)]
    ).flatten()
    cell_types = np.full(n, pv.CellType.TETRA)
    return pv.UnstructuredGrid(connectivity, cell_types, mesh.points)


def relative_spl_db(mode: ModeResult) -> np.ndarray:
    """Convert normalized RMS modal pressure to a relative dB scale.

    The eigenvector has no physical amplitude, so its maximum is
    conventionally anchored at 94 dB and values are floored at 40 dB.
    This is a relative display, not calibrated SPL.
    """
    pressure = np.abs(mode.pressure)
    max_pressure = np.max(pressure)
    if max_pressure == 0:
        return np.full_like(pressure, SPL_MIN_DB, dtype=float)

    reference_pressure = (
        SPL_REFERENCE_PRESSURE_PA_RMS * 10 ** (SPL_MAX_DB / 20)
    )
    rms_pressure = pressure / max_pressure * reference_pressure
    rms_floor = SPL_REFERENCE_PRESSURE_PA_RMS * 10 ** (SPL_MIN_DB / 20)
    return np.clip(
        20 * np.log10(np.maximum(rms_pressure, rms_floor) / SPL_REFERENCE_PRESSURE_PA_RMS),
        SPL_MIN_DB,
        SPL_MAX_DB,
    )


def render_mode_image(
    grid: pv.UnstructuredGrid,
    mode: ModeResult,
    screenshot_path: str,
    *,
    n_contours: int = 20,
    show_contours: bool = True,
    window_size: tuple[int, int] = (1000, 800),
    camera_position: str | tuple = "iso",
) -> str:
    """Render a single mode to a PNG image and return its path."""
    grid = grid.copy()
    grid.point_data["spl_db"] = relative_spl_db(mode)
    surface = grid.extract_surface(pass_pointid=False, pass_cellid=False, algorithm="dataset_surface")

    plotter = pv.Plotter(off_screen=True, window_size=list(window_size))
    plotter.set_background("white")
    plotter.add_mesh(
        surface,
        scalars="spl_db",
        cmap=PRESSURE_CMAP,
        clim=(SPL_MIN_DB, SPL_MAX_DB),
        show_scalar_bar=True,
        scalar_bar_args={"title": "SPL relativo (dB)", "color": "black"},
        smooth_shading=True,
    )
    if show_contours:
        try:
            contours = surface.contour(
                isosurfaces=n_contours, scalars="spl_db"
            )
            if contours.n_points:
                plotter.add_mesh(contours, color="black", line_width=1.0)
        except ValueError:
            pass  # flat/constant field, nothing to contour

    plotter.add_text(
        f"Modo {mode.index}: {mode.frequency_hz:.2f} Hz",
        font_size=12,
        color="black",
    )
    plotter.camera_position = camera_position
    plotter.screenshot(screenshot_path)
    plotter.close()
    return screenshot_path


def render_geometry_image(
    grid: pv.UnstructuredGrid,
    screenshot_path: str,
    window_size: tuple[int, int] = (1000, 800),
) -> str:
    """Render the bare room geometry (no results), e.g. for a preview."""
    surface = grid.extract_surface(pass_pointid=False, pass_cellid=False, algorithm="dataset_surface")
    plotter = pv.Plotter(off_screen=True, window_size=list(window_size))
    plotter.set_background("white")
    plotter.add_mesh(surface, color="lightgray", show_edges=True, edge_color="gray")
    plotter.camera_position = "iso"
    plotter.screenshot(screenshot_path)
    plotter.close()
    return screenshot_path
