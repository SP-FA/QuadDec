"""GQA scene graph bbox lookup for Scheme 3 two-stage training.

C-GQA is derived from GQA. Each C-GQA image filename encodes the GQA image ID:
  "2386621-3-delicious-picnic.jpg" → GQA image ID = "2386621"

GQA scene graphs are JSON files at <gqa_scene_graph_dir>/<image_id>.json:
  {"objects": {"<obj_id>": {"name": "picnic", "x": 100, "y": 200, "w": 150, "h": 180}, ...}}

This module maps C-GQA (filename, object_name) → bbox overlap tensor [294] for all
6×49 patches, with threshold-based soft labels for Distribution Focal Loss.
"""
import json
import os
import math

import torch


class GQABboxLookup:
    """On-demand GQA scene graph lookup with LRU caching.

    Scene graphs are ~140MB total across ~100K files — loading all at once would
    waste memory.  This class reads each file on first access and caches the
    parsed JSON for subsequent lookups.
    """
    def __init__(self, gqa_scene_graph_dir, max_cache_size=4096):
        self.sg_dir = gqa_scene_graph_dir
        self.max_cache_size = max_cache_size
        self._cache = {}          # image_id → scene_graph dict
        self._access_order = []   # LRU eviction list

    @staticmethod
    def parse_image_id(filename):
        """Extract GQA image ID from a C-GQA filename.

        "2386621-3-delicious-picnic.jpg" → "2386621"
        """
        basename = os.path.basename(filename)
        return basename.split('-')[0]

    def _load_scene_graph(self, image_id):
        """Load a single scene graph JSON, with LRU cache eviction."""
        if image_id in self._cache:
            # Move to front of LRU
            self._access_order.remove(image_id)
            self._access_order.append(image_id)
            return self._cache[image_id]

        sg_path = os.path.join(self.sg_dir, f"{image_id}.json")
        if not os.path.exists(sg_path):
            return None

        with open(sg_path, 'r') as f:
            sg = json.load(f)

        # LRU eviction
        if len(self._cache) >= self.max_cache_size:
            evict_id = self._access_order.pop(0)
            del self._cache[evict_id]

        self._cache[image_id] = sg
        self._access_order.append(image_id)
        return sg

    def query(self, filename, obj_name):
        """Look up bounding boxes for a given object in an image.

        Args:
            filename: C-GQA image filename (basename or full path).
            obj_name: object name string (e.g. "picnic").

        Returns:
            List of [x1, y1, x2, y2] boxes (pixel coordinates), or empty list.
        """
        image_id = self.parse_image_id(filename)
        sg = self._load_scene_graph(image_id)
        if sg is None:
            return []

        bboxes = []
        obj_name_lower = obj_name.lower().strip()
        for obj_id, obj in sg.get("objects", {}).items():
            name = obj.get("name", "").lower().strip()
            # Fuzzy match: exact match or substring (handles "table" vs "dining table")
            if name == obj_name_lower or obj_name_lower in name or name in obj_name_lower:
                x, y, w, h = obj["x"], obj["y"], obj["w"], obj["h"]
                bboxes.append([x, y, x + w, y + h])
        return bboxes

    def bbox_to_overlap_mask(
        self, bboxes, img_w=224, img_h=224, grid=7,
        low_threshold=0.3, high_threshold=0.7,
    ):
        """Convert bbox list to a patch overlap mask with soft labels.

        For each bbox, computes the Intersection-over-Area (IoA) with each
        grid cell — i.e., what fraction of the cell area overlaps the bbox.
        When multiple bboxes match, the max IoA is taken per cell.

        The raw IoA is then thresholded to produce soft labels:
          IoA < low_threshold  → 0
          IoA > high_threshold → 1
          otherwise             → linearly interpolated (IoA - low) / (high - low)

        Args:
            bboxes: list of [x1, y1, x2, y2] in pixel coordinates.
            img_w, img_h: image dimensions (default 224 for CLIP preprocessing).
            grid: number of grid cells per side (7 for ViT patch grid).
            low_threshold: IoA below this is treated as background.
            high_threshold: IoA above this is treated as foreground.

        Returns:
            overlap [grid*grid] float tensor with values in [0, 1].
        """
        cell_w = img_w / grid
        cell_h = img_h / grid

        overlap = torch.zeros(grid * grid)
        if not bboxes:
            return overlap

        for gi in range(grid):
            for gj in range(grid):
                # Cell boundaries
                cx1 = gi * cell_w
                cy1 = gj * cell_h
                cx2 = cx1 + cell_w
                cy2 = cy1 + cell_h
                cell_area = cell_w * cell_h

                max_iou = 0.0
                for bx1, by1, bx2, by2 in bboxes:
                    # Intersection
                    ix1 = max(cx1, bx1)
                    iy1 = max(cy1, by1)
                    ix2 = min(cx2, bx2)
                    iy2 = min(cy2, by2)
                    if ix1 < ix2 and iy1 < iy2:
                        inter_area = (ix2 - ix1) * (iy2 - iy1)
                        iou = inter_area / cell_area
                        max_iou = max(max_iou, iou)

                # Soft thresholding
                if max_iou >= high_threshold:
                    val = 1.0
                elif max_iou <= low_threshold:
                    val = 0.0
                else:
                    val = (max_iou - low_threshold) / (high_threshold - low_threshold)

                overlap[gi * grid + gj] = val

        return overlap

    def get_overlap_tensor(
        self, filename, obj_name, n_layers=6,
        low_threshold=0.3, high_threshold=0.7,
    ):
        """Full pipeline: query bbox → overlap mask → stack across layers.

        Returns:
            overlap [n_layers * 49] tensor — identical 7×7 masks repeated per
            layer so deep-layer supervision can later be added by zeroing shallow
            layers.  Currently all layers get the same overlap.
        """
        bboxes = self.query(filename, obj_name)
        single = self.bbox_to_overlap_mask(
            bboxes, low_threshold=low_threshold, high_threshold=high_threshold,
        )  # [49]
        return single.repeat(n_layers)  # [n_layers * 49]

    def has_match(self, filename, obj_name):
        """Check if the GQA scene graph contains a matching object."""
        return len(self.query(filename, obj_name)) > 0