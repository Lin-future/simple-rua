"""Layer 2 Perception (`PerceptionEngine` + `som`)."""

from simple_rua.perception.engine import (
    PerceptionEngine,
    backproject_pixels,
    estimate_table_plane_z_m,
    extract_visual_phrases,
    measure_mask_3d,
    phrase_variants,
    project_world_points,
)
from simple_rua.perception.som import PALETTE, deepest_interior_point, render_som_image

__all__ = [
    "PALETTE",
    "PerceptionEngine",
    "backproject_pixels",
    "deepest_interior_point",
    "estimate_table_plane_z_m",
    "extract_visual_phrases",
    "measure_mask_3d",
    "phrase_variants",
    "project_world_points",
    "render_som_image",
]
