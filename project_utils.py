from __future__ import annotations

import hashlib
import json
import math
import os
import random
from copy import deepcopy
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data import Dataset
from tqdm.auto import tqdm
import torchvision.transforms.functional as F
from torchvision.models.detection import (
    FasterRCNN_ResNet50_FPN_Weights,
    fasterrcnn_resnet50_fpn,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.rpn import RPNHead

CLASS_NAMES = ["pedestrian", "rider", "car", "bus", "truck", "traffic light"]
CLASS_TO_ID = {name: i + 1 for i, name in enumerate(CLASS_NAMES)}
ID_TO_CLASS = {i + 1: name for i, name in enumerate(CLASS_NAMES)}
BDD_CATEGORY_MAP = {
    "person": "pedestrian",
    "pedestrian": "pedestrian",
    "rider": "rider",
    "car": "car",
    "bus": "bus",
    "truck": "truck",
    "traffic light": "traffic light",
}
HARD_TIMES = {"night", "dawn/dusk"}
HARD_WEATHERS = {"rainy", "snowy", "foggy"}


def set_seed(seed: int = 273, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        try:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        except Exception:
            pass


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def image_id_from_name(name: str) -> int:
    digits = "".join(ch for ch in name if ch.isdigit())
    if digits:
        return int(digits)
    digest = hashlib.md5(name.encode("utf-8")).hexdigest()[:12]
    return int(digest, 16)


def _is_hard_scene(attrs: dict) -> bool:
    timeofday = attrs.get("timeofday")
    weather = attrs.get("weather")
    return (timeofday in HARD_TIMES) or (weather in HARD_WEATHERS)


def convert_bdd_to_coco(
    label_dir: str | Path,
    image_dir: str | Path,
    output_json: str | Path,
    max_images: int | None = None,
    hard_only: bool = False,
) -> dict:
    label_dir = Path(label_dir)
    image_dir = Path(image_dir)
    output_json = Path(output_json)

    label_files = sorted(label_dir.glob("*.json"))
    images = []
    annotations = []
    ann_id = 1
    kept = 0

    for label_file in label_files:
        if max_images is not None and kept >= max_images:
            break

        data = json.loads(label_file.read_text())
        attrs = data.get("attributes", {})
        if hard_only and not _is_hard_scene(attrs):
            continue

        file_name = data.get("name")
        if not file_name:
            continue

        img_path = image_dir / file_name
        if not img_path.exists():
            jpg_path = image_dir / f"{file_name}.jpg"
            png_path = image_dir / f"{file_name}.png"
            if jpg_path.exists():
                img_path = jpg_path
                file_name = jpg_path.name
            elif png_path.exists():
                img_path = png_path
                file_name = png_path.name
            else:
                continue

        frames = data.get("frames", [])
        if not frames:
            continue

        objects = frames[0].get("objects", [])
        boxes = []
        for obj in objects:
            raw_category = str(obj.get("category", "")).strip().lower()
            mapped = BDD_CATEGORY_MAP.get(raw_category)
            if mapped is None:
                continue
            box2d = obj.get("box2d")
            if not box2d:
                continue

            x1 = float(box2d["x1"])
            y1 = float(box2d["y1"])
            x2 = float(box2d["x2"])
            y2 = float(box2d["y2"])
            w = max(0.0, x2 - x1)
            h = max(0.0, y2 - y1)
            if w < 4 or h < 4:
                continue
            boxes.append((mapped, [x1, y1, w, h], w * h))

        # if not boxes:
        #     continue

        with Image.open(img_path) as im:
            width, height = im.size

        image_id = image_id_from_name(file_name)
        images.append(
            {
                "id": image_id,
                "file_name": file_name,
                "width": width,
                "height": height,
                "attributes": attrs,
            }
        )

        for cat, bbox, area in boxes:
            annotations.append(
                {
                    "id": ann_id,
                    "image_id": image_id,
                    "category_id": CLASS_TO_ID[cat],
                    "bbox": bbox,
                    "area": area,
                    "iscrowd": 0,
                }
            )
            ann_id += 1

        kept += 1

    coco = {
        "images": images,
        "annotations": annotations,
        "categories": [{"id": CLASS_TO_ID[name], "name": name} for name in CLASS_NAMES],
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(coco))
    return {
        "images": len(images),
        "annotations": len(annotations),
        "output_json": str(output_json),
        "hard_only": hard_only,
    }


class DrivingDetectionDataset(Dataset):
    def __init__(
        self,
        annotation_json: str | Path,
        image_dir: str | Path,
        train: bool = True,
        hard_augment: bool = False,
    ):
        self.annotation_json = Path(annotation_json)
        self.image_dir = Path(image_dir)
        data = json.loads(self.annotation_json.read_text())
        self.images = data["images"]
        self.annotations_by_image: Dict[int, List[dict]] = {}
        for ann in data["annotations"]:
            self.annotations_by_image.setdefault(ann["image_id"], []).append(ann)
        self.train = train
        self.hard_augment = hard_augment

    def __len__(self) -> int:
        return len(self.images)

    def _augment(self, image: Image.Image, target: dict) -> tuple[Image.Image, dict]:
        target = {k: v.clone() if torch.is_tensor(v) else deepcopy(v) for k, v in target.items()}

        if random.random() < 0.5 and target["boxes"].numel() > 0:
            image = F.hflip(image)
            w, _ = image.size
            boxes = target["boxes"].clone()
            x1 = boxes[:, 0].clone()
            x2 = boxes[:, 2].clone()
            boxes[:, 0] = w - x2
            boxes[:, 2] = w - x1
            target["boxes"] = boxes

        if self.hard_augment:
            if random.random() < 0.7:
                image = F.adjust_brightness(image, 0.55 + 0.45 * random.random())
            if random.random() < 0.5:
                image = F.adjust_contrast(image, 0.70 + 0.60 * random.random())
            if random.random() < 0.35:
                image = F.adjust_saturation(image, 0.65 + 0.40 * random.random())
            if random.random() < 0.30:
                image = F.gaussian_blur(image, kernel_size=[3, 3])

        return image, target

    def __getitem__(self, idx: int):
        info = self.images[idx]
        image = Image.open(self.image_dir / info["file_name"]).convert("RGB")
        width, height = image.size
        anns = self.annotations_by_image.get(info["id"], [])

        boxes, labels, areas = [], [], []
        for ann in anns:
            x, y, w, h = ann["bbox"]
            x1 = max(0.0, min(float(x), width - 1))
            y1 = max(0.0, min(float(y), height - 1))
            x2 = max(x1 + 1.0, min(float(x + w), width))
            y2 = max(y1 + 1.0, min(float(y + h), height))
            if x2 <= x1 or y2 <= y1:
                continue
            boxes.append([x1, y1, x2, y2])
            labels.append(int(ann["category_id"]))
            areas.append((x2 - x1) * (y2 - y1))

        if boxes:
            boxes_t = torch.tensor(boxes, dtype=torch.float32)
            labels_t = torch.tensor(labels, dtype=torch.int64)
            areas_t = torch.tensor(areas, dtype=torch.float32)
        else:
            boxes_t = torch.zeros((0, 4), dtype=torch.float32)
            labels_t = torch.zeros((0,), dtype=torch.int64)
            areas_t = torch.zeros((0,), dtype=torch.float32)

        target = {
            "boxes": boxes_t,
            "labels": labels_t,
            "image_id": torch.tensor([int(info["id"])], dtype=torch.int64),
            "area": areas_t,
            "iscrowd": torch.zeros((len(boxes_t),), dtype=torch.int64),
        }

        if self.train:
            image, target = self._augment(image, target)
        image = F.to_tensor(image)
        return image, target


def collate_fn(batch):
    return tuple(zip(*batch))


def build_model(num_classes: int | None = None) -> torch.nn.Module:
    if num_classes is None:
        num_classes = len(CLASS_NAMES) + 1
    # model = fasterrcnn_resnet50_fpn(weights=FasterRCNN_ResNet50_FPN_Weights.DEFAULT)

    # anchor_generator = AnchorGenerator(
    #     sizes=((16,), (32,), (64,), (128,), (256,)),
    #     aspect_ratios=((0.5, 1.0, 2.0),) * 5,
    # )

    anchor_generator = AnchorGenerator(
        sizes=((8,), (16,), (64,), (128,), (256,)),
        aspect_ratios=((0.5, 1.0, 2.0),) * 5,
    )

    model = fasterrcnn_resnet50_fpn(
        weights=FasterRCNN_ResNet50_FPN_Weights.DEFAULT,
        rpn_anchor_generator=anchor_generator,
        min_size=960,
        max_size=1600,
        )

    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model


def move_batch_to_device(images, targets, device: torch.device):
    images = [img.to(device) for img in images]
    targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
    return images, targets


def train_one_epoch(
    model,
    data_loader,
    optimizer,
    device,
    grad_clip: float | None = 5.0,
    show_progress: bool = True,
    desc: str = "train",
):
    model.train()
    running_loss = 0.0
    num_batches = 0

    iterator = data_loader
    if show_progress:
        iterator = tqdm(data_loader, desc=desc, leave=True)

    for images, targets in iterator:
        images, targets = move_batch_to_device(images, targets, device)
        loss_dict = model(images, targets)
        loss = sum(loss_dict.values())

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        running_loss += float(loss.item())
        num_batches += 1
        avg_loss = running_loss / max(num_batches, 1)
        if show_progress:
            iterator.set_postfix(loss=f"{avg_loss:.4f}")

    return running_loss / max(num_batches, 1)


def evaluate_loss(
    model,
    data_loader,
    device,
    max_batches: int | None = None,
    show_progress: bool = True,
    desc: str = "val loss",
):
    model.train()
    running_loss = 0.0
    num_batches = 0

    iterator = data_loader
    if show_progress:
        iterator = tqdm(data_loader, desc=desc, leave=True)

    with torch.no_grad():
        for images, targets in iterator:
            images, targets = move_batch_to_device(images, targets, device)
            loss_dict = model(images, targets)
            loss = sum(loss_dict.values())
            running_loss += float(loss.item())
            num_batches += 1
            avg_loss = running_loss / max(num_batches, 1)
            if show_progress:
                iterator.set_postfix(loss=f"{avg_loss:.4f}")
            if max_batches is not None and num_batches >= max_batches:
                break

    return running_loss / max(num_batches, 1)


def _box_iou_single_to_many(box: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:
    if boxes.numel() == 0:
        return torch.zeros((0,), dtype=torch.float32)
    x1 = torch.maximum(box[0], boxes[:, 0])
    y1 = torch.maximum(box[1], boxes[:, 1])
    x2 = torch.minimum(box[2], boxes[:, 2])
    y2 = torch.minimum(box[3], boxes[:, 3])

    inter_w = (x2 - x1).clamp(min=0)
    inter_h = (y2 - y1).clamp(min=0)
    inter = inter_w * inter_h

    area_box = (box[2] - box[0]).clamp(min=0) * (box[3] - box[1]).clamp(min=0)
    area_boxes = (boxes[:, 2] - boxes[:, 0]).clamp(min=0) * (boxes[:, 3] - boxes[:, 1]).clamp(min=0)
    union = area_box + area_boxes - inter
    return inter / union.clamp(min=1e-8)


def _compute_ap(recalls: np.ndarray, precisions: np.ndarray) -> float:
    if recalls.size == 0:
        return float("nan")
    ap = 0.0
    for r in np.linspace(0.0, 1.0, 101):
        mask = recalls >= r
        p = precisions[mask].max() if np.any(mask) else 0.0
        ap += p / 101.0
    return float(ap)


def _prepare_eval_structures():
    gt_by_class: Dict[int, Dict[int, torch.Tensor]] = {class_id: {} for class_id in ID_TO_CLASS}
    preds_by_class: Dict[int, List[dict]] = {class_id: [] for class_id in ID_TO_CLASS}
    return gt_by_class, preds_by_class


def _collect_detections(model, data_loader, device, show_progress: bool = True, desc: str = "eval"):
    gt_by_class, preds_by_class = _prepare_eval_structures()
    model.eval()

    iterator = data_loader
    if show_progress:
        iterator = tqdm(data_loader, desc=desc, leave=True)

    with torch.no_grad():
        for images, targets in iterator:
            images = [img.to(device) for img in images]
            outputs = model(images)
            outputs = [{k: v.detach().cpu() for k, v in out.items()} for out in outputs]

            for target, output in zip(targets, outputs):
                image_id = int(target["image_id"].item())
                gt_boxes = target["boxes"].cpu()
                gt_labels = target["labels"].cpu()
                for class_id in ID_TO_CLASS:
                    cls_mask = gt_labels == class_id
                    gt_by_class[class_id][image_id] = gt_boxes[cls_mask].clone()

                pred_boxes = output.get("boxes", torch.zeros((0, 4)))
                pred_scores = output.get("scores", torch.zeros((0,)))
                pred_labels = output.get("labels", torch.zeros((0,), dtype=torch.int64))
                for box, score, label in zip(pred_boxes, pred_scores, pred_labels):
                    class_id = int(label.item())
                    if class_id not in preds_by_class:
                        continue
                    preds_by_class[class_id].append(
                        {
                            "image_id": image_id,
                            "score": float(score.item()),
                            "box": box.clone(),
                        }
                    )

    return gt_by_class, preds_by_class


def _class_ap_at_iou(preds: List[dict], gt_map: Dict[int, torch.Tensor], iou_threshold: float) -> float:
    total_gt = sum(int(boxes.shape[0]) for boxes in gt_map.values())
    if total_gt == 0:
        return float("nan")
    if not preds:
        return 0.0

    preds = sorted(preds, key=lambda d: d["score"], reverse=True)
    matched = {
        image_id: torch.zeros((boxes.shape[0],), dtype=torch.bool)
        for image_id, boxes in gt_map.items()
    }
    tp = np.zeros(len(preds), dtype=np.float32)
    fp = np.zeros(len(preds), dtype=np.float32)

    for i, pred in enumerate(preds):
        image_id = pred["image_id"]
        gt_boxes = gt_map.get(image_id, torch.zeros((0, 4), dtype=torch.float32))
        if gt_boxes.numel() == 0:
            fp[i] = 1.0
            continue

        ious = _box_iou_single_to_many(pred["box"], gt_boxes)
        best_iou, best_idx = (ious.max(dim=0).values.item(), int(ious.argmax().item())) if ious.numel() else (0.0, -1)
        if best_iou >= iou_threshold and not matched[image_id][best_idx]:
            tp[i] = 1.0
            matched[image_id][best_idx] = True
        else:
            fp[i] = 1.0

    cum_tp = np.cumsum(tp)
    cum_fp = np.cumsum(fp)
    recalls = cum_tp / max(total_gt, 1)
    precisions = cum_tp / np.maximum(cum_tp + cum_fp, 1e-8)
    return _compute_ap(recalls, precisions)


def _precision_recall_at_threshold(
    preds_by_class: Dict[int, List[dict]],
    gt_by_class: Dict[int, Dict[int, torch.Tensor]],
    score_threshold: float,
    iou_threshold: float = 0.5,
) -> tuple[float, float]:
    total_tp = 0
    total_fp = 0
    total_gt = sum(int(boxes.shape[0]) for gt_map in gt_by_class.values() for boxes in gt_map.values())

    for class_id, preds in preds_by_class.items():
        gt_map = gt_by_class[class_id]
        filtered = [p for p in preds if p["score"] >= score_threshold]
        filtered.sort(key=lambda d: d["score"], reverse=True)
        matched = {
            image_id: torch.zeros((boxes.shape[0],), dtype=torch.bool)
            for image_id, boxes in gt_map.items()
        }

        for pred in filtered:
            image_id = pred["image_id"]
            gt_boxes = gt_map.get(image_id, torch.zeros((0, 4), dtype=torch.float32))
            if gt_boxes.numel() == 0:
                total_fp += 1
                continue
            ious = _box_iou_single_to_many(pred["box"], gt_boxes)
            best_iou, best_idx = (ious.max(dim=0).values.item(), int(ious.argmax().item())) if ious.numel() else (0.0, -1)
            if best_iou >= iou_threshold and not matched[image_id][best_idx]:
                matched[image_id][best_idx] = True
                total_tp += 1
            else:
                total_fp += 1

    precision = total_tp / max(total_tp + total_fp, 1)
    recall = total_tp / max(total_gt, 1)
    return float(precision), float(recall)


def evaluate_detector(
    model,
    data_loader,
    device,
    score_threshold: float = 0.5,
    iou_thresholds: Sequence[float] | None = None,
    show_progress: bool = True,
    desc: str = "eval",
):
    if iou_thresholds is None:
        iou_thresholds = [round(x, 2) for x in np.arange(0.50, 1.00, 0.05)]

    gt_by_class, preds_by_class = _collect_detections(
        model,
        data_loader,
        device,
        show_progress=show_progress,
        desc=desc,
    )
    ap_by_threshold = {}
    ap50_by_class = {}

    for iou_thr in iou_thresholds:
        class_aps = {}
        for class_id, class_name in ID_TO_CLASS.items():
            ap = _class_ap_at_iou(preds_by_class[class_id], gt_by_class[class_id], iou_thr)
            class_aps[class_name] = ap
            if math.isclose(iou_thr, 0.5):
                ap50_by_class[class_name] = ap
        valid_aps = [v for v in class_aps.values() if not math.isnan(v)]
        ap_by_threshold[iou_thr] = float(np.mean(valid_aps)) if valid_aps else float("nan")

    valid_map_values = [v for v in ap_by_threshold.values() if not math.isnan(v)]
    map_50 = ap_by_threshold.get(0.5, float("nan"))
    map_50_95 = float(np.mean(valid_map_values)) if valid_map_values else float("nan")
    precision, recall = _precision_recall_at_threshold(
        preds_by_class,
        gt_by_class,
        score_threshold=score_threshold,
        iou_threshold=0.5,
    )

    return {
        "mAP@0.5": map_50,
        "mAP@0.5:0.95": map_50_95,
        "precision": precision,
        "recall": recall,
        "ap50_by_class": ap50_by_class,
        "ap_by_iou": ap_by_threshold,
        "score_threshold": score_threshold,
    }


def load_checkpoint(model, checkpoint_path: str | Path, device: torch.device):
    checkpoint_path = Path(checkpoint_path)
    state = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def draw_sample_predictions(
    model,
    dataset,
    device,
    sample_indices: Sequence[int],
    score_threshold: float = 0.5,
):
    model.eval()
    rendered = []
    with torch.no_grad():
        for idx in sample_indices:
            image_tensor, target = dataset[idx]
            output = model([image_tensor.to(device)])[0]
            image = F.to_pil_image(image_tensor)
            draw = ImageDraw.Draw(image)

            for box, label in zip(target["boxes"], target["labels"]):
                x1, y1, x2, y2 = [float(v) for v in box.tolist()]
                draw.rectangle([x1, y1, x2, y2], outline="lime", width=2)
                draw.text((x1, max(y1 - 12, 0)), f"GT:{ID_TO_CLASS[int(label)]}", fill="lime")

            for box, score, label in zip(output["boxes"].cpu(), output["scores"].cpu(), output["labels"].cpu()):
                if float(score) < score_threshold:
                    continue
                x1, y1, x2, y2 = [float(v) for v in box.tolist()]
                draw.rectangle([x1, y1, x2, y2], outline="red", width=2)
                draw.text((x1, y2 + 2), f"PR:{ID_TO_CLASS[int(label)]} {float(score):.2f}", fill="red")

            rendered.append(image)
    return rendered