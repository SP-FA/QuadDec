"""GQA + VG scene graph bbox lookup for Scheme 3 two-stage training.

C-GQA is derived from GQA, which is derived from Visual Genome (VG).
All three share the same image IDs.  C-GQA's object categories are a
strict subset of GQA ∪ VG, but many objects are only annotated in VG.

This module loads both GQA scene graphs and VG object annotations,
merging them for maximal bbox coverage:

  GQA:  <gqa_dir>/train_sceneGraphs.json  +  val_sceneGraphs.json
  VG:   <vg_dir>/objects_v1_2.json        +  image_data.json

Query order: VG (more objects, synonym-rich names) → GQA (fallback)
→ full-image bbox (last resort).
"""
import json
import os
import math

import torch


class GQABboxLookup:
    """Unified GQA + VG bbox lookup.

    Loads GQA scene graphs and optionally VG object annotations into memory
    at init time.  VG is tried first because its ``names`` list (synonyms)
    gives better fuzzy-matching coverage for C-GQA object categories.
    """

    def __init__(self, gqa_scene_graph_dir=None, vg_data_dir=None):
        # ---- GQA ----
        self._sg = {}  # image_id (str) → {width, height, objects: {obj_id: {name, x, y, w, h}}}
        if gqa_scene_graph_dir:
            self._load_gqa(gqa_scene_graph_dir)

        # ---- VG ----
        self._vg_objects = {}    # image_id (str) → [ {names, x, y, w, h}, ... ]
        self._vg_image_dims = {}  # image_id (str) → (width, height)
        if vg_data_dir:
            self._load_vg(vg_data_dir)

    # -----------------------------------------------------------------
    #  Loading
    # -----------------------------------------------------------------

    def _load_gqa(self, gqa_dir):
        train_path = os.path.join(gqa_dir, "train_sceneGraphs.json")
        val_path = os.path.join(gqa_dir, "val_sceneGraphs.json")
        for path, label in [(train_path, "train"), (val_path, "val")]:
            if os.path.exists(path):
                with open(path, 'r') as f:
                    data = json.load(f)
                self._sg.update(data)
                print(f"[GQABboxLookup] GQA {label}: {len(data):,} images from {path}")
            else:
                print(f"[GQABboxLookup] WARNING: GQA {label} not found at {path}")
        print(f"[GQABboxLookup] GQA total: {len(self._sg):,} images")

    def _load_vg(self, vg_dir):
        # --- objects ---
        objects_path = os.path.join(vg_dir, "objects_v1_2.json")
        if not os.path.exists(objects_path):
            objects_path = os.path.join(vg_dir, "objects.json")
        if os.path.exists(objects_path):
            print(f"[GQABboxLookup] Loading VG objects from {objects_path} ...")
            with open(objects_path, 'r') as f:
                vg_objects_raw = json.load(f)

            # Handle both list and dict formats
            if isinstance(vg_objects_raw, list):
                entries = vg_objects_raw
            elif isinstance(vg_objects_raw, dict):
                entries = [{"image_id": int(k), "objects": v.get("objects", [])}
                           for k, v in vg_objects_raw.items()]
            else:
                entries = []

            for entry in entries:
                image_id = str(entry["image_id"])
                objects = entry.get("objects", [])
                if objects:
                    self._vg_objects[image_id] = objects

            print(f"[GQABboxLookup] VG objects: {len(self._vg_objects):,} images indexed")
        else:
            print(f"[GQABboxLookup] WARNING: VG objects not found at {objects_path}")

        # --- image dimensions ---
        image_data_path = os.path.join(vg_dir, "image_data.json")
        if os.path.exists(image_data_path):
            with open(image_data_path, 'r') as f:
                img_data = json.load(f)
            for item in img_data:
                self._vg_image_dims[str(item["image_id"])] = (
                    item["width"], item["height"]
                )
            print(f"[GQABboxLookup] VG image dims: {len(self._vg_image_dims):,} images")
        else:
            print(f"[GQABboxLookup] WARNING: VG image_data not found at {image_data_path}")

    # -----------------------------------------------------------------
    #  Helpers
    # -----------------------------------------------------------------

    @staticmethod
    def parse_image_id(filename):
        """Extract VG/GQA image ID from a C-GQA filename.

        "2386621-3-delicious-picnic.jpg" → "2386621"
        """
        basename = os.path.basename(filename)
        return basename.split('-')[0]

    def _get_scene_graph(self, image_id):
        """Look up GQA scene graph from pre-loaded dict.  Returns None if not found."""
        return self._sg.get(image_id)

    # -----------------------------------------------------------------
    #  Name matching
    # -----------------------------------------------------------------

    @staticmethod
    def _fuzzy_match(name_candidates, obj_name_lower):
        """Check whether any candidate name fuzzy-matches obj_name.

        Args:
            name_candidates: iterable of lowercased string names.
            obj_name_lower:  lowercased target object name.

        Returns:
            True if any candidate matches.
        """
        for name in name_candidates:
            name = name.lower().strip()
            if name == obj_name_lower or obj_name_lower in name or name in obj_name_lower:
                return True
        return False

    # -----------------------------------------------------------------
    #  Query
    # -----------------------------------------------------------------

    def query(self, filename, obj_name):
        """Look up bboxes for a given object in an image.

        Query order: VG (richer annotations) → GQA → full-image fallback.

        Args:
            filename: C-GQA image filename (basename or full path).
            obj_name: object name string (e.g. "picnic").

        Returns:
            (img_w, img_h, bboxes) where:
              img_w, img_h: original image dimensions (pixels).
              bboxes: list of [x1, y1, x2, y2] in original pixel coords.
            Returns (224, 224, []) when neither VG nor GQA has this image.
        """
        image_id = self.parse_image_id(filename)
        obj_name_lower = obj_name.lower().strip()

        # ---- 1. Try VG (synonym-rich, more objects) ----
        vg_objs = self._vg_objects.get(image_id)
        if vg_objs:
            bboxes = []
            for obj in vg_objs:
                names = obj.get("names", [])
                if self._fuzzy_match(names, obj_name_lower):
                    x, y, w, h = obj["x"], obj["y"], obj["w"], obj["h"]
                    bboxes.append([x, y, x + w, y + h])

            if bboxes:
                w, h = self._vg_image_dims.get(
                    image_id, (224, 224)
                )
                return w, h, bboxes

        # ---- 2. Try GQA (existing source) ----
        sg = self._get_scene_graph(image_id)
        if sg is not None:
            bboxes = []
            for obj_id, obj in sg.get("objects", {}).items():
                name = obj.get("name", "")
                if self._fuzzy_match([name], obj_name_lower):
                    x, y, w, h = obj["x"], obj["y"], obj["w"], obj["h"]
                    bboxes.append([x, y, x + w, y + h])

            w, h = sg.get("width", 224), sg.get("height", 224)
            if bboxes:
                return w, h, bboxes
            # GQA scene graph exists but no object match → full-image bbox
            return w, h, [[0, 0, w, h]]

        # ---- 3. Image not in VG or GQA ----
        # Try VG image dims as a last resort
        w, h = self._vg_image_dims.get(image_id, (224, 224))
        return w, h, [[0, 0, w, h]]

    # -----------------------------------------------------------------
    #  CLIP coordinate transform
    # -----------------------------------------------------------------

    @staticmethod
    def clip_transform_bboxes(bboxes, orig_w, orig_h):
        """Transform bbox coords from original image → CLIP 224×224 input space.

        CLIP preprocessing: Resize(shorter side → 224, BICUBIC) → CenterCrop(224).
        """
        clip_size = 224.0
        s = clip_size / min(orig_w, orig_h)
        dx = (s * orig_w - clip_size) / 2.0
        dy = (s * orig_h - clip_size) / 2.0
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

    # -----------------------------------------------------------------
    #  Overlap mask
    # -----------------------------------------------------------------

    def bbox_to_overlap_mask(
        self, bboxes, orig_w, orig_h, grid=7,
        low_threshold=0.3, high_threshold=0.7,
    ):
        """Convert bbox list to a patch overlap mask with soft labels.

        Returns:
            overlap [grid*grid] float tensor with values in [0, 1].
        """
        clip_size = 224.0
        cell_w = clip_size / grid
        cell_h = clip_size / grid
        cell_area = cell_w * cell_h

        clip_bboxes = self.clip_transform_bboxes(bboxes, orig_w, orig_h)

        overlap = torch.zeros(grid * grid)
        if not clip_bboxes:
            return overlap

        for gi in range(grid):
            for gj in range(grid):
                cx1 = gi * cell_w
                cy1 = gj * cell_h
                cx2 = cx1 + cell_w
                cy2 = cy1 + cell_h

                max_iou = 0.0
                for bx1, by1, bx2, by2 in clip_bboxes:
                    ix1 = max(cx1, bx1)
                    iy1 = max(cy1, by1)
                    ix2 = min(cx2, bx2)
                    iy2 = min(cy2, by2)
                    if ix1 < ix2 and iy1 < iy2:
                        inter_area = (ix2 - ix1) * (iy2 - iy1)
                        max_iou = max(max_iou, inter_area / cell_area)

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
            overlap [n_layers * 49] tensor.
        """
        orig_w, orig_h, bboxes = self.query(filename, obj_name)
        single = self.bbox_to_overlap_mask(
            bboxes, orig_w, orig_h,
            low_threshold=low_threshold, high_threshold=high_threshold,
        )
        return single.repeat(n_layers)

    def has_match(self, filename, obj_name):
        """Check if any bbox supervision is available for this sample."""
        _, _, bboxes = self.query(filename, obj_name)
        return len(bboxes) > 0