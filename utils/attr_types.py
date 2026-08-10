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
    lookup, overrides, ids = {x: i for i, x in enumerate(type_names)}, overrides or {}, []
    for name in attr_names:
        tokens = set(re.sub(r"[^a-z ]", " ", name.lower()).split())
        kind = overrides.get(name) or next((k for k, words in KEYWORDS.items() if tokens & words), "other")
        ids.append(lookup.get(kind, lookup["other"]))
    return ids
