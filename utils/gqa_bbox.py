"""GQA scene graph bbox lookup for Scheme 3 two-stage training.

C-GQA is derived from GQA. Each C-GQA image filename encodes the GQA image ID:
  "2386621-3-delicious-picnic.jpg" → GQA image ID = "2386621"

GQA scene graphs are stored as two merged JSON files:
  <gqa_scene_graph_dir>/train_sceneGraphs.json  → {image_id: {width, height, objects: {}}}
  <gqa_scene_graph_dir>/val_sceneGraphs.json    → {image_id: {width, height, objects: {}}}

This module maps C-GQA (filename, object_name) → bbox overlap tensor [294] for all
6×49 patches, with threshold-based soft labels for Distribution Focal Loss.
"""
import json
import os
import math

import torch


class GQABboxLookup:
    """Pre-loaded GQA scene graph lookup for bbox→patch overlap computation.

    Loads train_sceneGraphs.json and val_sceneGraphs.json into memory at init
    time (~300MB combined, manageable on a training server).
    """
    def __init__(self, gqa_scene_graph_dir):
        self._sg = {}  # image_id → {width, height, objects: {obj_id: {name, x, y, w, h}}}

        train_path = os.path.join(gqa_scene_graph_dir, "train_sceneGraphs.json")
        val_path = os.path.join(gqa_scene_graph_dir, "val_sceneGraphs.json")

        for path, label in [(train_path, "train"), (val_path, "val")]:
            if os.path.exists(path):
                with open(path, 'r') as f:
                    data = json.load(f)
                self._sg.update(data)
                print(f"[GQABboxLookup] Loaded {len(data):,} {label} scene graphs from {path}")
            else:
                print(f"[GQABboxLookup] WARNING: {label} scene graphs not found at {path}")

        print(f"[GQABboxLookup] Total: {len(self._sg):,} images indexed")

    @staticmethod
    def parse_image_id(filename):
        """Extract GQA image ID from a C-GQA filename.

        "2386621-3-delicious-picnic.jpg" → "2386621"
        """
        basename = os.path.basename(filename)
        return basename.split('-')[0]

    def _get_scene_graph(self, image_id):
        """Look up scene graph from pre-loaded dict. Returns None if not found."""
        return self._sg.get(image_id)

    def query(self, filename, obj_name):
        """Look up bounding boxes for a given object in an image.

        Args:
            filename: C-GQA image filename (basename or full path).
            obj_name: object name string (e.g. "picnic").

        Returns:
            (img_w, img_h, bboxes) where:
              img_w, img_h: original image dimensions (pixels).
              bboxes: list of [x1, y1, x2, y2] in original pixel coordinates.
            If scene graph is not found, returns (224, 224, []).
            If scene graph exists but no object matches, falls back to
            full-image bbox [[0, 0, width, height]].
        """
        image_id = self.parse_image_id(filename)
        sg = self._get_scene_graph(image_id)
        if sg is None:
            # print(f"[GQABboxLookup] WARNING: scene graph not found for image_id={image_id} (filename={filename})")
            return 224, 224, []

        bboxes = []
        obj_name_lower = obj_name.lower().strip()
        for obj_id, obj in sg.get("objects", {}).items():
            name = obj.get("name", "").lower().strip()
            # Fuzzy match: exact match or substring (handles "table" vs "dining table")
            if name == obj_name_lower or obj_name_lower in name or name in obj_name_lower:
                x, y, w, h = obj["x"], obj["y"], obj["w"], obj["h"]
                bboxes.append([x, y, x + w, y + h])

        w, h = sg.get("width", 224), sg.get("height", 224)
        if not bboxes:
            # print(f"[GQABboxLookup] WARNING: object '{obj_name}' not found in scene graph for image_id={image_id} (filename={filename}), falling back to full-image bbox")
            bboxes = [[0, 0, w, h]]
        return w, h, bboxes

    @staticmethod
    def clip_transform_bboxes(bboxes, orig_w, orig_h):
        """Transform bbox coords from original image → CLIP 224×224 input space.

        CLIP preprocessing: Resize(shorter side → 224, BICUBIC) → CenterCrop(224).
        This function applies the same geometric transformation to bbox coordinates:
          s  = 224 / min(orig_w, orig_h)         # unified scale (preserves AR)
          dx = (s * orig_w - 224) / 2            # center-crop x-offset
          dy = (s * orig_h - 224) / 2            # center-crop y-offset
          x' = x * s - dx,  y' = y * s - dy

        Bboxes that fall entirely outside the 224×224 crop region are dropped.

        Args:
            bboxes: list of [x1, y1, x2, y2] in original pixel coordinates.
            orig_w, orig_h: original image dimensions (pixels).

        Returns:
            list of [x1, y1, x2, y2] in CLIP 224×224 space (clamped to [0, 224]).
        """
        clip_size = 224.0
        s = clip_size / min(orig_w, orig_h)      # shorter side → 224
        dx = (s * orig_w - clip_size) / 2.0       # center-crop x-offset
        dy = (s * orig_h - clip_size) / 2.0       # center-crop y-offset
        result = []
        for bx1, by1, bx2, by2 in bboxes:
            cx1 = max(0.0, bx1 * s - dx)
            cy1 = max(0.0, by1 * s - dy)
            cx2 = min(clip_size, bx2 * s - dx)
            cy2 = min(clip_size, by2 * s - dy)
            if cx1 < cx2 and cy1 < cy2:
                result.append([cx1, cy1, cx2, cy2])
        return result

    def query_clip_bboxes(self, filename, obj_name):
        """query() → clip_transform_bboxes() in one step.

        Returns:
            list of [x1, y1, x2, y2] in CLIP 224×224 space.
        """
        orig_w, orig_h, bboxes = self.query(filename, obj_name)
        return self.clip_transform_bboxes(bboxes, orig_w, orig_h)

    def bbox_to_overlap_mask(
        self, bboxes, orig_w, orig_h, grid=7,
        low_threshold=0.3, high_threshold=0.7,
    ):
        """Convert bbox list to a patch overlap mask with soft labels.

        Applies the same geometric transform as CLIP preprocessing
        (Resize shorter→224 + CenterCrop) to bbox coordinates, then computes
        the Intersection-over-Area (IoA) of each transformed bbox with each
        ViT grid cell in CLIP 224×224 space.  When multiple bboxes match,
        the max IoA is taken per cell.

        Soft labels:
          IoA < low_threshold  → 0
          IoA > high_threshold → 1
          otherwise             → linearly interpolated (IoA - low) / (high - low)

        Args:
            bboxes: list of [x1, y1, x2, y2] in original pixel coordinates.
            orig_w, orig_h: original image dimensions (pixels).
            grid: number of grid cells per side (7 for ViT patch grid).
            low_threshold: IoA below this is treated as background.
            high_threshold: IoA above this is treated as foreground.

        Returns:
            overlap [grid*grid] float tensor with values in [0, 1].
        """
        clip_size = 224.0
        cell_w = clip_size / grid  # 32.0
        cell_h = clip_size / grid  # 32.0
        cell_area = cell_w * cell_h

        # Transform bbox coordinates to CLIP 224×224 space (resize + center-crop)
        clip_bboxes = self.clip_transform_bboxes(bboxes, orig_w, orig_h)

        overlap = torch.zeros(grid * grid)
        if not clip_bboxes:
            return overlap

        for gi in range(grid):
            for gj in range(grid):
                # Cell boundaries in CLIP 224×224 space
                cx1 = gi * cell_w
                cy1 = gj * cell_h
                cx2 = cx1 + cell_w
                cy2 = cy1 + cell_h

                max_iou = 0.0
                for bx1, by1, bx2, by2 in clip_bboxes:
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

                overlap[gj * grid + gi] = val

        return overlap

    def get_overlap_tensor(
        self, filename, obj_name, n_layers=6,
        low_threshold=0.3, high_threshold=0.7,
    ):
        """Full pipeline: query bbox → overlap mask → stack across layers.

        Returns:
            overlap [n_layers * 49] tensor — identical 7×7 masks repeated per
            layer so that all 6 layers get the same bbox supervision.
        """
        orig_w, orig_h, bboxes = self.query(filename, obj_name)
        single = self.bbox_to_overlap_mask(
            bboxes, orig_w, orig_h,
            low_threshold=low_threshold, high_threshold=high_threshold,
        )  # [49]
        return single.repeat(n_layers)  # [n_layers * 49]

    def has_match(self, filename, obj_name):
        """Check if bbox supervision is available for this sample.

        Returns True when the GQA scene graph exists (specific object match
        or full-image fallback). Returns False only when the scene graph is
        not found.
        """
        _, _, bboxes = self.query(filename, obj_name)
        return len(bboxes) > 0