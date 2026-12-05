"""Geometry import, repair, and volume (tetrahedral) meshing.

Takes a closed surface mesh (typically an .stl file exported from
SketchUp or any other CAD tool) and produces a volumetric tetrahedral
mesh suitable for the finite-element acoustic solver.

Real-world exports (especially from SketchUp) are frequently not
"clean": they may contain duplicated/coincident faces between adjoining
groups, tiny gaps, or self-intersections. Those are repaired with
MeshFix before handing the surface to TetGen, which directly
tetrahedralizes the (repaired) triangulation without requiring any CAD
reparametrization. This combination is considerably more robust for
organic/complex room models (with furniture, mouldings, etc.) than a
reparametrization-based pipeline.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import pymeshfix
import pyvista as pv
import tetgen


class GeometryError(RuntimeError):
    """Raised when a surface mesh cannot be turned into a valid volume mesh."""


# Common unit mistakes when exporting from SketchUp: the model units
# (Window > Model Info > Units) don't match the "metres" this app assumes.
# label -> factor to convert *to* metres.
UNIT_SCALES: dict[str, float] = {
    "Metros (m)": 1.0,
    "Milímetros (mm)": 0.001,
    "Centímetros (cm)": 0.01,
    "Pulgadas (in)": 0.0254,
    "Pies (ft)": 0.3048,
}

# A real room's bounding-box diagonal is expected to fall in this range,
# in metres. Used to flag likely unit mismatches.
_PLAUSIBLE_DIAGONAL_RANGE_M = (0.5, 30.0)


def suggest_unit_scale(bounds) -> tuple[float, str | None]:
    """Heuristically detect a likely unit mismatch from a bounding box.

    Args:
        bounds: (xmin, xmax, ymin, ymax, zmin, zmax), in the model's
            native (unscaled) units.

    Returns:
        (scale_factor, warning_message). scale_factor is 1.0 (no change)
        when the model's size already looks like a plausible room in
        metres; warning_message is None in that case. Otherwise,
        scale_factor is the best-matching unit conversion factor found
        (defaulting to 1.0 if none fits a plausible room size), and
        warning_message explains the detected mismatch.
    """
    diag = np.linalg.norm(
        [bounds[1] - bounds[0], bounds[3] - bounds[2], bounds[5] - bounds[4]]
    )
    low, high = _PLAUSIBLE_DIAGONAL_RANGE_M
    if low <= diag <= high:
        return 1.0, None

    for label, factor in UNIT_SCALES.items():
        if factor == 1.0:
            continue
        scaled_diag = diag * factor
        if low <= scaled_diag <= high:
            return factor, (
                f"El modelo mide {diag:.1f} unidades de diagonal, lo cual no es "
                f"un tamano de sala plausible en metros. Parece estar modelado "
                f"en {label}; se aplico un factor de escala de {factor} "
                f"(diagonal resultante: {scaled_diag:.2f} m). Si esto es "
                f"incorrecto, elija manualmente la unidad del modelo."
            )

    return 1.0, (
        f"El modelo mide {diag:.1f} m de diagonal, un tamano inusual para una "
        f"sala. Verifique las unidades usadas al exportar desde SketchUp "
        f"(Ventana > Informacion del modelo > Unidades)."
    )


@dataclass
class VolumeMesh:
    """A tetrahedral volume mesh.

    Attributes:
        points: (N, 3) array of node coordinates, in metres.
        tets: (M, 4) array of node indices (0-based) per tetrahedron.
        source_path: path of the surface file the mesh was built from.
        unit_warning: human-readable warning if a likely unit mismatch
            was detected/corrected (None otherwise).
    """

    points: np.ndarray
    tets: np.ndarray
    source_path: str
    unit_warning: str | None = None

    @property
    def n_nodes(self) -> int:
        return self.points.shape[0]

    @property
    def n_tets(self) -> int:
        return self.tets.shape[0]


def _estimate_mesh_size(surface: pv.PolyData) -> float:
    """Default target edge length: bounding-box diagonal / 40."""
    bounds = surface.bounds  # (xmin,xmax,ymin,ymax,zmin,zmax)
    diag = np.linalg.norm(
        [bounds[1] - bounds[0], bounds[3] - bounds[2], bounds[5] - bounds[4]]
    )
    return max(diag / 40.0, 1e-3)


def load_stl_and_mesh(
    stl_path: str,
    mesh_size: float | None = None,
    unit_scale: float | None = None,
) -> VolumeMesh:
    """Import a surface mesh file and generate a tetrahedral volume mesh.

    Args:
        stl_path: path to a closed (watertight) room enclosure, in any
            format readable by PyVista/VTK (.stl is the typical export
            format from SketchUp).
        mesh_size: target tetrahedron edge length, in metres. If
            omitted, it is estimated automatically from the bounding
            box of the model (bounding box diagonal / 40), comparable to
            a "Normal" resolution.
        unit_scale: factor to convert the file's native units to
            metres (see UNIT_SCALES, e.g. 0.001 for millimetres). If
            omitted, the unit is auto-detected from the model's
            bounding box size: SketchUp lets the model be in any unit,
            but this app's physics (speed of sound, etc.) assumes
            metres, so an undetected mismatch silently produces
            eigenfrequencies that are off by orders of magnitude
            (commonly appearing as "0 modes" below the usual 20 Hz
            cutoff when a model is actually in millimetres).

    Returns:
        A VolumeMesh with nodes and tetrahedra, in metres.

    Raises:
        GeometryError: if the file cannot be read or meshed (e.g. the
            surface is not closed/watertight even after automatic
            repair).
    """
    if not os.path.isfile(stl_path):
        raise GeometryError(f"El archivo no existe: {stl_path}")

    try:
        surface = pv.read(stl_path)
    except Exception as exc:  # noqa: BLE001 - VTK raises generic errors
        raise GeometryError(
            f"No se pudo leer el archivo de geometria: {exc}"
        ) from exc

    surface = surface.clean()
    if surface.n_points == 0 or surface.n_faces == 0:
        raise GeometryError("El archivo importado no contiene geometria valida.")

    if unit_scale is None:
        unit_scale, unit_warning = suggest_unit_scale(surface.bounds)
    else:
        # User picked the unit explicitly: trust it, but still flag the
        # result if it still looks implausible (e.g. the wrong unit was
        # chosen on purpose or by mistake).
        scaled_bounds = [b * unit_scale for b in surface.bounds]
        _, unit_warning = suggest_unit_scale(scaled_bounds)

    if unit_scale != 1.0:
        surface.points = surface.points * unit_scale

    try:
        fixer = pymeshfix.MeshFix(surface)
        fixer.repair(joincomp=True)
        repaired = fixer.mesh
    except Exception as exc:  # noqa: BLE001
        raise GeometryError(
            "No se pudo reparar la superficie importada (huecos, bordes "
            "abiertos o auto-intersecciones severas). Verifique que el "
            "modelo sea una geometria cerrada (watertight) en SketchUp "
            "antes de exportarlo."
        ) from exc

    if repaired.n_points == 0:
        raise GeometryError(
            "La reparacion de la superficie elimino toda la geometria. "
            "Verifique que el modelo sea un volumen cerrado valido."
        )

    if mesh_size is None:
        mesh_size = _estimate_mesh_size(repaired)
    # Volume of a regular tetrahedron with edge length h is ~0.1178 * h^3.
    max_volume = 0.12 * mesh_size**3

    try:
        tet = tetgen.TetGen(repaired)
        nodes, elems, *_ = tet.tetrahedralize(
            fixedvolume=True,
            maxvolume=max_volume,
            quality=True,
            mindihedral=10,
            minratio=1.5,
        )
    except Exception as exc:  # noqa: BLE001 - TetGen raises generic errors
        raise GeometryError(
            "No se pudo generar la malla volumetrica. La superficie puede "
            "tener huecos, bordes no-manifold o auto-intersecciones que no "
            "pudieron repararse automaticamente."
        ) from exc

    if elems is None or len(elems) == 0:
        raise GeometryError(
            "La malla volumetrica resultante no contiene tetraedros. "
            "Revise que el modelo sea un volumen cerrado valido."
        )

    return VolumeMesh(
        points=np.asarray(nodes, dtype=np.float64),
        tets=np.asarray(elems, dtype=np.int64),
        source_path=stl_path,
        unit_warning=unit_warning,
    )
