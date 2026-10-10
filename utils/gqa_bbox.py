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

    def __init__(self, gqa_scene_graph_dir=None, vg_data_dir=None,
                 c_gqa_image_dir="/home/data/C-GQA/images"):
        # ---- GQA ----
        self._sg = {}  # image_id (str) → {width, height, objects: {obj_id: {name, x, y, w, h}}}
        if gqa_scene_graph_dir:
            self._load_gqa(gqa_scene_graph_dir)

        # ---- VG ----
        self._vg_objects = {}    # image_id (str) → [ {names, x, y, w, h}, ... ]
        self._vg_image_dims = {}  # image_id (str) → (width, height)
        if vg_data_dir:
            self._load_vg(vg_data_dir)

        # ---- VG original image path map (for visualization) ----
        self._vg_image_paths = {}  # image_id (str) → file path (str) or None
        self._c_gqa_image_dir = c_gqa_image_dir
        if vg_data_dir:
            self._build_vg_path_map(vg_data_dir)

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

    def _build_vg_path_map(self, vg_data_dir):
        """Pre-compute local file paths for VG original images.

        Tries COCO 2017 first (coco_id field), which covers ~48% of VG images.
        Flickr30k is stored locally but VG flickr_id values don't match
        Flickr30k filenames, so they are skipped.
        """
        image_data_path = os.path.join(vg_data_dir, "image_data.json")
        if not os.path.exists(image_data_path):
            return
        with open(image_data_path, 'r') as f:
            img_data = json.load(f)

        coco_splits = ["train2017", "val2017", "test2017"]
        coco_root = "/home/data/coco_2017"
        found = 0

        for item in img_data:
            image_id = str(item["image_id"])
            coco_id = item.get("coco_id")
            if coco_id is not None:
                for split in coco_splits:
                    path = os.path.join(coco_root, split, f"{coco_id:012d}.jpg")
                    if os.path.exists(path):
                        self._vg_image_paths[image_id] = path
                        found += 1
                        break
                else:
                    self._vg_image_paths[image_id] = None
            else:
                self._vg_image_paths[image_id] = None

        print(f"[GQABboxLookup] VG image paths: {found:,}/{len(img_data):,} findable on disk")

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

    @staticmethod
    def parse_crop_info(filename):
        """Extract image_id and crop index from a C-GQA filename.

        "2386621-3-delicious-picnic.jpg" → ("2386621", 3)
        """
        basename = os.path.basename(filename)
        parts = basename.split('-')
        return parts[0], int(parts[1])

    def _get_crop_region(self, image_id, crop_index):
        """Get the crop origin bbox from GQA scene graph.

        C-GQA images are object-centric crops.  The filename stores a crop_index
        that maps to the (crop_index)-th GQA object (sorted by obj_id).  Its
        bounding box is the crop region in the original VG image.

        Returns:
            (x, y, w, h) in original image pixels, or None.
        """
        sg = self._sg.get(image_id)
        if sg is None:
            return None
        # C-GQA 的 crop_index 对应场景图中对象的 JSON 插入顺序
        # (已用实际 crop 尺寸逐一验证, 不能按 obj_id 排序)
        obj_list = list(sg.get("objects", {}).values())
        if crop_index < 0 or crop_index >= len(obj_list):
            return None
        obj = obj_list[crop_index]
        return (obj["x"], obj["y"], obj["w"], obj["h"])

    def _get_scene_graph(self, image_id):
        """Look up GQA scene graph from pre-loaded dict.  Returns None if not found."""
        return self._sg.get(image_id)

    # -----------------------------------------------------------------
    #  Name matching
    # -----------------------------------------------------------------

    # Common English irregular plurals (singular ↔ plural)
    _IRREGULAR = {
        'person': 'people', 'people': 'person',
        'leaf': 'leaves', 'leaves': 'leaf',
        'knife': 'knives', 'woman': 'women', 'man': 'men',
        'child': 'children', 'foot': 'feet', 'tooth': 'teeth',
        'mouse': 'mice', 'goose': 'geese', 'wolf': 'wolves',
        'calf': 'calves', 'half': 'halves', 'scarf': 'scarves',
        'life': 'lives', 'wife': 'wives', 'loaf': 'loaves',
        'shelf': 'shelves',
    }

    # C-GQA label → VG/GQA name aliases (hypernyms, common synonyms)
    # 从 val 全量样本统计的 label↔crop 名称不匹配对 (92 cases)，确保模糊匹配覆盖。
    _ALIASES = {
        # hypernyms: C-GQA uses general term, VG/GQA uses specific instances
        'person': ['man', 'men', 'woman', 'women', 'boy', 'girl',
                    'guy', 'lady', 'child', 'children'],
        'people': ['man', 'men', 'woman', 'women', 'boy', 'girl',
                    'guy', 'lady', 'child', 'children'],
        'ground': ['floor', 'grass', 'dirt', 'pavement', 'road', 'sidewalk'],
        # synonyms / alternative names (verified on val set)
        'motorcycle': ['bike', 'motorbike', 'motor bike', 'scooter'],
        'couch': ['sofa', 'loveseat', 'settee'],
        'sidewalk': ['pavement', 'walkway', 'footpath'],
        'roof': ['ceiling', 'rooftop'],
        'carpet': ['rug', 'mat', 'floor mat'],
        'toilet': ['bathroom', 'restroom', 'lavatory'],
        'cable': ['wire', 'wires', 'cord', 'cords'],
        'tag': ['label', 'sticker'],
        'curtain': ['drape', 'drapes', 'curtains', 'drapery'],
        'child': ['baby', 'infant', 'toddler', 'kid', 'kids'],
        'shop': ['store', 'boutique', 'market'],
        'flower': ['blossom', 'blossoms', 'bloom', 'petal'],
    }

    @classmethod
    def _norm_forms(cls, word):
        """Generate singular/plural forms of a word for fuzzy matching."""
        w = word.lower().strip()
        forms = {w}
        if w in cls._IRREGULAR:
            forms.add(cls._IRREGULAR[w])
        # regular plural → singular
        if w.endswith('ies') and len(w) > 4:
            forms.add(w[:-3] + 'y')
        if w.endswith('ves') and len(w) > 4:
            forms.add(w[:-3] + 'f')
            forms.add(w[:-3] + 'fe')
        if w.endswith('es') and len(w) > 3:
            cand = w[:-2]
            if cand[-1] in 'szx' or cand[-2:] in ('ch', 'sh'):
                forms.add(cand)
        if w.endswith('s') and not w.endswith('ss') and len(w) > 2:
            forms.add(w[:-1])
        # singular → regular plural
        if w[-1] in 'szx':
            forms.add(w + 'es')
        if w[-2:] in ('ch', 'sh'):
            forms.add(w + 'es')
        if w.endswith('f') and len(w) > 2:
            forms.add(w[:-1] + 'ves')
        if w.endswith('fe') and len(w) > 3:
            forms.add(w[:-2] + 'ves')
        if w.endswith('y') and len(w) > 2 and w[-2] not in 'aeiou':
            forms.add(w[:-1] + 'ies')
        forms.add(w + 's')
        return forms

    @classmethod
    def _fuzzy_match(cls, name_candidates, obj_name_lower):
        """Check whether any candidate name fuzzy-matches obj_name.

        Matches in order: exact, substring, singular/plural forms, then
        hypernym aliases.  This catches cases like person↔people, leaf↔leaves,
        and person→man/woman/boy/girl that are common in C‑GQA ↔ VG/GQA naming.

        Args:
            name_candidates: iterable of lowercased string names.
            obj_name_lower:  lowercased target object name.
        """
        forms = cls._norm_forms(obj_name_lower)
        aliases = cls._ALIASES.get(obj_name_lower, [])
        for name in name_candidates:
            n = name.lower().strip()
            # exact + substring (original logic)
            if n == obj_name_lower or obj_name_lower in n or n in obj_name_lower:
                return True
            # singular/plural forms
            for f in forms:
                if n == f or n in f or f in n:
                    return True
            # hypernym aliases (e.g. person → man, woman, boy, girl)
            for a in aliases:
                if n == a or n in a or a in n:
                    return True
        return False

    # -----------------------------------------------------------------
    #  Crop coordinate helpers
    # -----------------------------------------------------------------

    @staticmethod
    def _offset_bboxes(bboxes, crop_origin):
        """Shift bboxes to crop-local coordinates using the crop origin.

        Args:
            bboxes: list of [x1, y1, x2, y2] in full-image coords.
            crop_origin: (cx, cy, cw, ch) — crop top-left + size.

        Returns:
            list of [x1, y1, x2, y2] in crop-local coords (0..cw, 0..ch).
        """
        cx, cy, cw, ch = crop_origin
        result = []
        for bx1, by1, bx2, by2 in bboxes:
            nx1 = max(0.0, bx1 - cx)
            ny1 = max(0.0, by1 - cy)
            nx2 = min(float(cw), bx2 - cx)
            ny2 = min(float(ch), by2 - cy)
            if nx1 < nx2 and ny1 < ny2:
                result.append([nx1, ny1, nx2, ny2])
        return result

    # -----------------------------------------------------------------
    #  Query
    # -----------------------------------------------------------------

    def _match_raw(self, image_id, obj_name_lower):
        """Look up object bboxes in full-image (VG original) coordinates.

        No crop offset is applied.  Returns both VG and GQA matches.

        Returns:
            (vg_bboxes, gqa_bboxes, vg_dims, gqa_dims) where each bboxes
            list is [[x1, y1, x2, y2], ...] and dims is (w, h) or None.
        """
        vg_bboxes = []
        vg_dims = None

        # ---- VG ----
        vg_objs = self._vg_objects.get(image_id)
        if vg_objs:
            for obj in vg_objs:
                names = obj.get("names", [])
                if self._fuzzy_match(names, obj_name_lower):
                    x, y, w, h = obj["x"], obj["y"], obj["w"], obj["h"]
                    vg_bboxes.append([x, y, x + w, y + h])
            if vg_bboxes:
                vg_dims = self._vg_image_dims.get(image_id, (224, 224))

        # ---- GQA ----
        gqa_bboxes = []
        gqa_dims = None
        sg = self._get_scene_graph(image_id)
        if sg is not None:
            for obj_id, obj in sg.get("objects", {}).items():
                name = obj.get("name", "")
                if self._fuzzy_match([name], obj_name_lower):
                    x, y, w, h = obj["x"], obj["y"], obj["w"], obj["h"]
                    gqa_bboxes.append([x, y, x + w, y + h])
            gqa_dims = (sg.get("width", 224), sg.get("height", 224))

        return vg_bboxes, gqa_bboxes, vg_dims, gqa_dims

    def query(self, filename, obj_name):
        """Look up bboxes for a given object in an image.

        Query order: VG (richer annotations) → GQA → full-image fallback.

        C-GQA images are object-centric crops.  When the filename contains a
        crop index (e.g. ``2405972-10-baby-elephant.jpg``), all bboxes are
        shifted to crop-local coordinates and image dims are reported as the
        crop dimensions so that downstream transforms map correctly.

        Args:
            filename: C-GQA image filename (basename or full path).
            obj_name: object name string (e.g. "picnic").

        Returns:
            (img_w, img_h, bboxes) where:
              img_w, img_h: image dimensions used for CLIP transform.
              bboxes: list of [x1, y1, x2, y2] in the same coordinate space.
        """
        image_id = self.parse_image_id(filename)
        obj_name_lower = obj_name.lower().strip()

        # ---- Detect C-GQA crop offset ----
        crop_origin = None
        try:
            _, crop_index = self.parse_crop_info(filename)
            crop_origin = self._get_crop_region(image_id, crop_index)
        except (ValueError, IndexError):
            pass

        # ---- 1. Try VG (synonym-rich, more objects) ----
        vg_bboxes, _, vg_dims, _ = self._match_raw(image_id, obj_name_lower)
        if vg_bboxes and vg_dims:
            w, h = vg_dims
            if crop_origin:
                vg_bboxes = self._offset_bboxes(vg_bboxes, crop_origin)
                w, h = crop_origin[2], crop_origin[3]
            if vg_bboxes:
                return w, h, vg_bboxes

        # ---- 2. Try GQA (existing source) ----
        _, gqa_bboxes, _, gqa_dims = self._match_raw(image_id, obj_name_lower)
        if gqa_bboxes and gqa_dims:
            w, h = gqa_dims
            if crop_origin:
                gqa_bboxes = self._offset_bboxes(gqa_bboxes, crop_origin)
                w, h = crop_origin[2], crop_origin[3]
            if gqa_bboxes:
                return w, h, gqa_bboxes

        # ---- 2b. GQA scene graph exists but no object match → full-image bbox ----
        sg = self._get_scene_graph(image_id)
        if sg is not None:
            w, h = (sg.get("width", 224), sg.get("height", 224))
            if crop_origin:
                w, h = crop_origin[2], crop_origin[3]
            return w, h, [[0, 0, w, h]]

        # ---- 3. Image not in VG or GQA ----
        w, h = self._vg_image_dims.get(image_id, (224, 224))
        if crop_origin:
            w, h = crop_origin[2], crop_origin[3]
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

    @staticmethod
    def augment_clip_bboxes(clip_bboxes, flip=False, angle=0.0):
        """Apply data-augmentation transforms to CLIP-space bboxes.

        Mirrors the geometry augmentations applied to the image tensor so that
        bbox supervision stays aligned with the augmented model input.

        Args:
            clip_bboxes: list of [x1, y1, x2, y2] in CLIP 224×224 space.
            flip: whether a horizontal flip (RandomHorizontalFlip) was applied.
            angle: rotation angle in degrees (counter-clockwise).

        Returns:
            list of [x1, y1, x2, y2] in the same CLIP 224×224 space.
        """
        if not clip_bboxes:
            return clip_bboxes
        import math as _math
        result = []
        cx_center, cy_center = 112.0, 112.0  # 224 / 2
        rad = _math.radians(angle)
        cos_a, sin_a = _math.cos(rad), _math.sin(rad)
        for bx1, by1, bx2, by2 in clip_bboxes:
            if flip:
                bx1, bx2 = 224.0 - bx2, 224.0 - bx1
            if angle != 0.0:
                # 旋转四个角点，取外接矩形
                corners = [
                    (bx1, by1), (bx2, by1), (bx2, by2), (bx1, by2),
                ]
                rx, ry = [], []
                for px, py in corners:
                    dx_p, dy_p = px - cx_center, py - cy_center
                    rx.append(cx_center + dx_p * cos_a + dy_p * sin_a)
                    ry.append(cy_center - dx_p * sin_a + dy_p * cos_a)
                bx1, bx2 = max(0.0, min(rx)), min(224.0, max(rx))
                by1, by2 = max(0.0, min(ry)), min(224.0, max(ry))
            if bx1 < bx2 and by1 < by2:
                result.append([bx1, by1, bx2, by2])
        return result

    @staticmethod
    def clip_bbox_to_overlap_mask(
        clip_bboxes, grid=7, low_threshold=0.3, high_threshold=0.7,
    ):
        """Build patch-overlap mask directly from CLIP 224×224 bboxes.

        The bboxes are already in CLIP input space — no coordinate transform
        is needed here.  Use this when the bboxes have already been projected
        (or augmented) into 224×224 space.

        Returns:
            overlap: [grid*grid] float32 tensor.
        """
        cell_w = 224.0 / grid
        cell_h = 224.0 / grid
        cell_area = cell_w * cell_h
        overlap = torch.zeros(grid * grid)
        if not clip_bboxes:
            return overlap
        for gi in range(grid):   # x (col)
            for gj in range(grid):  # y (row)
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
                    overlap[gj * grid + gi] = 1.0
                elif max_iou <= low_threshold:
                    overlap[gj * grid + gi] = 0.0
                else:
                    overlap[gj * grid + gi] = (
                        (max_iou - low_threshold) / (high_threshold - low_threshold)
                    )
        return overlap

    def query_clip_bboxes(self, filename, obj_name):
        """query() → clip_transform_bboxes() in one step.

        Returns:
            list of [x1, y1, x2, y2] in CLIP 224×224 space.
        """
        orig_w, orig_h, bboxes = self.query(filename, obj_name)
        return self.clip_transform_bboxes(bboxes, orig_w, orig_h)

    def query_all(self, filename, obj_name):
        """Return bboxes in all 3 coordinate systems + image paths.

        One-stop query for visualization: provides VG original, crop-local,
        and CLIP 224×224 bboxes, along with image file paths.

        Returns:
            dict with keys:
              'crop_image_path': str — C-GQA raw crop file path.
              'vg_image_path': str | None — VG original image path or None.
              'vg_bboxes': list — [x1,y1,x2,y2] in VG original pixel coords.
              'crop_bboxes': list — [x1,y1,x2,y2] in crop-local pixel coords.
              'clip_bboxes': list — [x1,y1,x2,y2] in CLIP 224×224 space.
              'crop_dims': (w, h) — raw crop width, height.
              'vg_dims': (w, h) — VG original image width, height.
        """
        image_id = self.parse_image_id(filename)
        obj_name_lower = obj_name.lower().strip()

        # 1. VG bboxes in full-image coords (pre-offset)
        vg_bboxes, gqa_bboxes, vg_dims, gqa_dims = (
            self._match_raw(image_id, obj_name_lower)
        )
        # Merge VG + GQA, VG preferred for dims
        all_vg_bboxes = vg_bboxes + gqa_bboxes
        vg_img_dims = vg_dims or gqa_dims or (224, 224)

        # 2. Crop-local bboxes + clip bboxes (via existing pipeline)
        crop_w, crop_h, crop_bboxes = self.query(filename, obj_name)
        clip_bboxes = self.clip_transform_bboxes(crop_bboxes, crop_w, crop_h)

        # 3. Image paths
        crop_path = os.path.join(self._c_gqa_image_dir, os.path.basename(filename))
        vg_path = self._vg_image_paths.get(image_id)

        return {
            'crop_image_path': crop_path,
            'vg_image_path': vg_path,
            'vg_bboxes': all_vg_bboxes,
            'crop_bboxes': crop_bboxes,
            'clip_bboxes': clip_bboxes,
            'crop_dims': (crop_w, crop_h),
            'vg_dims': vg_img_dims,
        }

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