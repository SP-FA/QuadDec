"""Lightweight, annotation-free attribute type supervision.

Datasets already provide the target attribute name.  These rules map that
name to a coarse type; projects can override them through cfg.attr_type_map.
"""
import re


DEFAULT_ATTR_TYPES = ("color", "material", "state", "shape", "action", "other")

KEYWORDS = {
    "color": {"black", "blue", "brown", "green", "grey", "gray", "orange", "pink", "purple", "red", "white", "yellow"},
    "material": {"wood", "wooden", "metal", "metallic", "plastic", "leather", "glass", "ceramic", "fabric"},
    "state": {"broken", "closed", "open", "dirty", "clean", "wet", "dry", "old", "new", "ripe", "rusty", "burning", "empty", "full"},
    "shape": {"small", "large", "big", "round", "thin", "thick", "long", "short", "wide", "narrow"},
    "action": {"running", "walking", "jumping", "sitting", "standing", "flying", "lying", "moving"},
}


def build_attr_type_ids(attr_names, type_names=DEFAULT_ATTR_TYPES, overrides=None):
    type_to_id = {name: i for i, name in enumerate(type_names)}
    overrides = overrides or {}
    labels = []
    for name in attr_names:
        normalized = re.sub(r"[^a-z ]", " ", name.lower())
        tokens = set(normalized.split())
        assigned = overrides.get(name)
        if assigned is None:
            assigned = next((kind for kind, words in KEYWORDS.items() if tokens & words), "other")
        labels.append(type_to_id.get(assigned, type_to_id["other"]))
    return labels
