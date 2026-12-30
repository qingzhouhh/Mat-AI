"""Crystal structure parsing and validity service."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from model_services.common import now_iso, sha256_file, sha256_json


STRUCTURE_SCHEMA = "mat-ai/crystal-structure-service/v1"


def _finite(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


class CrystalStructureService:
    """Parse CIF/POSCAR and return traceable structure information.

    The service does not claim a learned structure model and does not output
    energies, forces or generated coordinates.
    """

    def analyze_file(
        self,
        path: str | Path,
        *,
        neighbor_cutoff_A: float = 3.0,
    ) -> dict[str, Any]:
        source = Path(path).expanduser().resolve()
        if not source.is_file():
            return {
                "schema_version": STRUCTURE_SCHEMA,
                "generated_at": now_iso(),
                "status": "needs_review",
                "ok": False,
                "error": {
                    "code": "structure_file_missing",
                    "detail": str(source),
                },
            }
        return self._analyze(
            source_path=source,
            source_sha256=sha256_file(source),
            loader=lambda: self._load_file(source),
            neighbor_cutoff_A=neighbor_cutoff_A,
        )

    def analyze_text(
        self,
        text: str,
        *,
        structure_format: str = "cif",
        neighbor_cutoff_A: float = 3.0,
    ) -> dict[str, Any]:
        return self._analyze(
            source_path=None,
            source_sha256=sha256_json({
                "format": str(structure_format),
                "text": str(text),
            }),
            loader=lambda: self._load_text(text, structure_format),
            neighbor_cutoff_A=neighbor_cutoff_A,
        )

    @staticmethod
    def _load_file(path: Path) -> Any:
        from pymatgen.core import Structure

        return Structure.from_file(str(path))

    @staticmethod
    def _load_text(text: str, structure_format: str) -> Any:
        from pymatgen.core import Structure

        return Structure.from_str(str(text), fmt=str(structure_format))

    def _analyze(
        self,
        *,
        source_path: Path | None,
        source_sha256: str | None,
        loader: Any,
        neighbor_cutoff_A: float,
    ) -> dict[str, Any]:
        try:
            structure = loader()
        except Exception as exc:
            return {
                "schema_version": STRUCTURE_SCHEMA,
                "generated_at": now_iso(),
                "status": "needs_review",
                "ok": False,
                "source_path": str(source_path) if source_path else None,
                "input_sha256": source_sha256,
                "error": {
                    "code": "structure_parse_failed",
                    "detail": f"{type(exc).__name__}: {exc}",
                },
                "boundary": "解析失败时不输出晶格、位点或邻居信息。",
            }

        lattice = structure.lattice
        sites = []
        finite_sites = True
        positive_occupancy = True
        for site in structure:
            fractional = [float(value) for value in site.frac_coords]
            cartesian = [float(value) for value in site.coords]
            occupancy = float(site.species.num_atoms)
            if not all(_finite(value) for value in fractional + cartesian):
                finite_sites = False
            if occupancy <= 0 or not math.isfinite(occupancy):
                positive_occupancy = False
            sites.append({
                "species": str(site.species_string),
                "fractional_coordinates": [
                    round(value, 8) for value in fractional
                ],
                "cartesian_coordinates_A": [
                    round(value, 8) for value in cartesian
                ],
                "occupancy": round(occupancy, 6),
            })

        lattice_matrix = [
            [round(float(value), 8) for value in row]
            for row in lattice.matrix
        ]
        symmetry: dict[str, Any]
        try:
            from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

            analyzer = SpacegroupAnalyzer(structure, symprec=0.01)
            symmetry = {
                "status": "ok",
                "space_group_symbol": analyzer.get_space_group_symbol(),
                "space_group_number": int(
                    analyzer.get_space_group_number()
                ),
            }
        except Exception as exc:
            symmetry = {
                "status": "unavailable",
                "space_group_symbol": None,
                "space_group_number": None,
                "error": f"{type(exc).__name__}: {exc}",
            }

        neighbor_graph: dict[str, Any]
        try:
            centers, points, offsets, distances = (
                structure.get_neighbor_list(float(neighbor_cutoff_A))
            )
            edge_pairs = {
                tuple(sorted((int(center), int(point))))
                for center, point in zip(centers, points)
            }
            numeric_distances = [
                float(value) for value in distances
            ]
            neighbor_graph = {
                "status": "ok",
                "cutoff_A": float(neighbor_cutoff_A),
                "directed_edge_count": len(numeric_distances),
                "undirected_node_pair_count": len(edge_pairs),
                "min_distance_A": (
                    round(min(numeric_distances), 6)
                    if numeric_distances else None
                ),
                "max_distance_A": (
                    round(max(numeric_distances), 6)
                    if numeric_distances else None
                ),
                "periodic_offsets_recorded": True,
            }
        except Exception as exc:
            neighbor_graph = {
                "status": "unavailable",
                "cutoff_A": float(neighbor_cutoff_A),
                "error": f"{type(exc).__name__}: {exc}",
            }

        volume = float(lattice.volume)
        density = float(structure.density)
        valid = bool(
            len(structure) > 0
            and all(
                _finite(value)
                for row in lattice_matrix
                for value in row
            )
            and _finite(volume)
            and volume > 0
            and _finite(density)
            and density > 0
            and finite_sites
            and positive_occupancy
        )
        return {
            "schema_version": STRUCTURE_SCHEMA,
            "generated_at": now_iso(),
            "status": "verified" if valid else "needs_review",
            "ok": valid,
            "source_path": str(source_path) if source_path else None,
            "input_sha256": source_sha256,
            "structure": {
                "formula": structure.composition.reduced_formula,
                "full_formula": structure.composition.formula,
                "elements": sorted({
                    str(element) for element in structure.composition.elements
                }),
                "atom_count": len(structure),
                "lattice_matrix": lattice_matrix,
                "lengths_A": {
                    "a": round(float(lattice.a), 6),
                    "b": round(float(lattice.b), 6),
                    "c": round(float(lattice.c), 6),
                },
                "angles_degree": {
                    "alpha": round(float(lattice.alpha), 6),
                    "beta": round(float(lattice.beta), 6),
                    "gamma": round(float(lattice.gamma), 6),
                },
                "volume_A3": round(volume, 6),
                "density_g_cm3": round(density, 6),
                "periodic_boundary_conditions": list(
                    structure.pbc
                ),
                "sites": sites,
                "symmetry": symmetry,
                "neighbor_graph": neighbor_graph,
            },
            "validation": {
                "finite_lattice": all(
                    _finite(value)
                    for row in lattice_matrix
                    for value in row
                ),
                "positive_volume": volume > 0,
                "finite_site_coordinates": finite_sites,
                "positive_occupancy": positive_occupancy,
                "valid": valid,
            },
            "provenance": {
                "engine": "pymatgen",
                "method": "deterministic_cif_or_poscar_parse",
            },
            "boundary": (
                "输出为结构解析与几何检查，不是生成模型预测；"
                "邻居图距离不能直接解释为化学键能。"
            ),
        }
