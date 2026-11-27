"""3D visualization of room modes using PyVista/VTK.

Produces the same qualitative representation as the original COMSOL
application: a colour map of the modal pressure field (blue = minimum,
white = node/cancellation, red = maximum) over the room's boundary
surfaces, with optional isocurve (contour) overlays.
"""
from __future__ import annotations

import numpy as np
import pyvista as pv

from .geometry import VolumeMesh
from .solver import ModeResult

PRESSURE_CMAP = "coolwarm"


def build_grid(mesh: VolumeMesh) -> pv.UnstructuredGrid:
    """Build a PyVista UnstructuredGrid (tetrahedra) from a VolumeMesh."""
    n = mesh.tets.shape[0]
    connectivity = np.hstack(
        [np.full((n, 1), 4, dtype=np.int64), mesh.tets.astype(np.int64)]
    ).flatten()
    cell_types = np.full(n, pv.CellType.TETRA)
    return pv.UnstructuredGrid(connectivity, cell_types, mesh.points)


def normalized_pressure(mode: ModeResult) -> np.ndarray:
    """Scale a mode's eigenvector so its max absolute value is 1.

    Eigenvectors are only defined up to an arbitrary scale/sign; this
    makes the colour scale (-1..1) consistent and comparable to the
    normalized pressure display used by the original application.
    """
    p = mode.pressure
    max_abs = np.max(np.abs(p))
    if max_abs > 0:
        p = p / max_abs
    return p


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
    grid.point_data["pressure"] = normalized_pressure(mode)
    surface = grid.extract_surface(pass_pointid=False, pass_cellid=False, algorithm="dataset_surface")

    plotter = pv.Plotter(off_screen=True, window_size=list(window_size))
    plotter.set_background("white")
    plotter.add_mesh(
        surface,
        scalars="pressure",
        cmap=PRESSURE_CMAP,
        clim=(-1.0, 1.0),
        show_scalar_bar=True,
        scalar_bar_args={"title": "Presion (rel.)", "color": "black"},
        smooth_shading=True,
    )
    if show_contours:
        try:
            contours = surface.contour(
                isosurfaces=n_contours, scalars="pressure"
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
