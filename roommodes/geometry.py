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


@dataclass
class VolumeMesh:
    """A tetrahedral volume mesh.

    Attributes:
        points: (N, 3) array of node coordinates, in metres.
        tets: (M, 4) array of node indices (0-based) per tetrahedron.
        source_path: path of the surface file the mesh was built from.
    """

    points: np.ndarray
    tets: np.ndarray
    source_path: str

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

    Returns:
        A VolumeMesh with nodes and tetrahedra.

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
    )
