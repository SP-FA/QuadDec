"""Lightweight, annotation-free attribute type supervision.

Datasets already provide the target attribute name.  These rules map that
name to a coarse type; projects can override them through cfg.attr_type_map.
"""
import json


def build_attr_type_ids(attr_names, type_names, type_map_path):
    type_to_id = {name: i for i, name in enumerate(type_names)}
    
    with open(type_map_path, "r", encoding="utf-8") as f:
        type_map = json.load(f)

    labels = []
    for name in attr_names:
        assigned = type_map[name]
        labels.append(type_to_id[assigned])
    return labels
