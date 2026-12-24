"""Shared vocabulary: disc levels, points, crops and findings. Left / right = the patient's side."""

from __future__ import annotations

from typing import NamedTuple

LEVELS = ("l1_l2", "l2_l3", "l3_l4", "l4_l5", "l5_s1")

IMAGE_ROLES = ("sag_t1", "sag_t2", "ax_t2")
ROLE_PLANE = {"sag_t1": "sagittal", "sag_t2": "sagittal", "ax_t2": "axial"}

# Localizer name -> (model kind, series role)
LOCALIZERS = {
    "llens_sslice_t2": ("slice", "sag_t2"),
    "llens_sslice_t1": ("slice", "sag_t1"),
    "llens_sag_t2": ("keypoint", "sag_t2"),
    "llens_sag_t1": ("keypoint", "sag_t1"),
    "llens_ax": ("keypoint", "ax_t2"),
}
SLICE_LOCALIZER = {"sag_t2": "llens_sslice_t2", "sag_t1": "llens_sslice_t1"}
KEYPOINT_LOCALIZER = {"sag_t2": "llens_sag_t2", "sag_t1": "llens_sag_t1", "ax_t2": "llens_ax"}

# ---------------------------------------------------------------- points

GROUP_ROLE = {"canal": "sag_t2", "foramen": "sag_t1", "subart": "ax_t2"}
SITE_CONDITION = {
    ("canal", "none"): "spinal_canal_stenosis",
    ("foramen", "left"): "left_neural_foraminal_narrowing",
    ("foramen", "right"): "right_neural_foraminal_narrowing",
    ("subart", "left"): "left_subarticular_stenosis",
    ("subart", "right"): "right_subarticular_stenosis",
}


class Token(NamedTuple):
    """One of the 25 points the localizer looks for: 5 sites x 5 levels."""

    id: str
    group: str
    side: str
    level: str
    condition: str

    @property
    def role(self) -> str:
        return GROUP_ROLE[self.group]


def _all_tokens() -> tuple[Token, ...]:
    tokens = []
    for level in LEVELS:
        for (group, side), condition in SITE_CONDITION.items():
            tokens.append(Token(f"{group}_{side}_{level}", group, side, level, condition))
    return tuple(tokens)


TOKENS = _all_tokens()
TOKEN_BY_ID = {token.id: token for token in TOKENS}

# ---------------------------------------------------------------- crops

CROP_TYPES = ("sagT2_c", "sagT1_c", "sagT1_L", "sagT1_R", "axT2_L", "axT2_R")
CROP_ROLE = {
    "sagT2_c": "sag_t2",
    "sagT1_c": "sag_t1",
    "sagT1_L": "sag_t1",
    "sagT1_R": "sag_t1",
    "axT2_L": "ax_t2",
    "axT2_R": "ax_t2",
}
# Crop type -> key of ``geometry`` in configs/llens_cls.yaml
CROP_GEOMETRY = {
    "sagT2_c": "sagT2_c",
    "sagT1_c": "sagT2_c",
    "sagT1_L": "sagT1_s",
    "sagT1_R": "sagT1_s",
    "axT2_L": "axT2_s",
    "axT2_R": "axT2_s",
}
SITE_CROP = {
    ("canal", "none"): "sagT2_c",
    ("foramen", "left"): "sagT1_L",
    ("foramen", "right"): "sagT1_R",
    ("subart", "left"): "axT2_L",
    ("subart", "right"): "axT2_R",
}

# ---------------------------------------------------------------- findings (classifier heads)

HEAD_SIDES = ("left", "right")
SIDE_HEADS = ("foramen", "subart")
# Number of classes per head. The order indexes the trained queries: do not change it.
N_CLASSES = {
    "canal": 3,
    "foramen": 3,
    "subart": 3,
    "pfirrmann": 5,
    "modic": 4,
    "up_endplate": 2,
    "low_endplate": 2,
    "herniation": 2,
    "bulging": 2,
    "narrowing": 2,
    "listhesis": 2,
}
HEADS = tuple(N_CLASSES)
RSNA_HEADS = ("canal", "foramen", "subart")
HEAD_DATASET = {head: "rsna" if head in RSNA_HEADS else "spider" for head in HEADS}

# Positive = class >= this: moderate+ stenosis, Pfirrmann >= 4, any Modic, else present.
POSITIVE_FROM = {head: 3 if head == "pfirrmann" else 1 for head in HEADS}


def is_side_head(head: str) -> bool:
    return head in SIDE_HEADS


def head_sides(head: str) -> tuple[str, ...]:
    return HEAD_SIDES if is_side_head(head) else ("",)


def head_crops(head: str, side: str) -> tuple[str, ...]:
    """Crop types a head pools over: every crop, or the central T2 plus its own side."""
    if not is_side_head(head):
        return CROP_TYPES
    letter = {"left": "L", "right": "R"}[side]
    return ("sagT2_c", f"sagT1_{letter}", f"axT2_{letter}")


def primary_crop(head: str, side: str) -> str:
    """The crop that shows the finding best; the head reads its token directly."""
    if not is_side_head(head):
        return "sagT2_c"
    letter = {"left": "L", "right": "R"}[side]
    if head == "foramen":
        return f"sagT1_{letter}"
    return f"axT2_{letter}"
