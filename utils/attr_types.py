import json


def build_attr_type_ids(attr_names, type_names, type_map_path):
    with open(type_map_path, "r", encoding="utf-8") as f:
        overrides = json.load(f)

    label = []
    for name in attr_names:
        label.append(overrides[name])
    return label
