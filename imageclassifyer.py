#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
High-Performance Batch Image & Person Face Classifier (高性能批量图片与人物识别分类器)
Features:
- Chinese-CLIP Scene & Semantic Classification (风景, 美食, 文档, 建筑, 男女等)
- FaceNet (MTCNN + InceptionResnetV1) Face Detection & 512-dim Embedding Extraction
- Automatic Unsupervised Face Clustering (DBSCAN / Agglomerative with Cosine Distance)
- Dedicated Person Manifest & ID Numbering (Person_001, Person_002, ...)
- Multi-person photo association (合影中同时识别多个人物)
- Standalone Person Interactive Web Gallery (Apple Photos style, avatar cards & renaming)
- Export to Excel-compatible CSV, JSON, and interactive HTML
- Zero file moving/copying (read-only scan)
"""

import argparse
import base64
import csv
import io
import json
import os
import signal
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from report_html_safety import HTML_ESCAPE_JS, json_for_inline_script, local_file_uri

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.table import Table
from sklearn.cluster import AgglomerativeClustering, DBSCAN
import torch
from torch.utils.data import DataLoader, Dataset

try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False

# iPhone HEIC 格式支持
try:
    import pillow_heif
    pillow_heif.register_heif_opener()
except ImportError:
    pass

import cn_clip.clip as clip

# FaceNet 人脸识别模块
try:
    from facenet_pytorch import MTCNN, InceptionResnetV1
    FACENET_AVAILABLE = True
except ImportError:
    FACENET_AVAILABLE = False

console = Console()

# 用于 watch 模式的优雅退出（Ctrl+C 完成当前轮次后退出）
_interrupted = False


def _handle_sigint(signum, frame):
    global _interrupted
    if _interrupted:
        console.print("\n[bold red]强制退出[/bold red]")
        sys.exit(1)
    _interrupted = True
    console.print("\n[bold yellow]⚠️  收到中断信号，完成当前轮次后退出...[/bold yellow]")


def _generate_reports(all_records: List[Dict], stats: Dict, base_out: Path,
                      person_manifest: Dict, photo_to_persons: Dict, output_format: str):
    """从 CSV 读取全量记录并生成 JSON / HTML / 人物报表"""
    csv_path = base_out.with_suffix(".csv")
    all_records_for_export: List[Dict] = []
    if csv_path.exists():
        try:
            df_existing = pd.read_csv(csv_path, encoding="utf-8-sig")
            all_records_for_export = df_existing.to_dict("records")
        except Exception:
            pass
    all_records_for_export.extend(all_records)
    total_records = len(all_records_for_export)

    if output_format in ["all", "json"] and all_records_for_export:
        ReportGenerator.export_json(all_records_for_export, stats, base_out.with_suffix(".json"))
    if output_format in ["all", "html"] and all_records_for_export:
        ReportGenerator.export_html(all_records_for_export, stats, base_out.with_suffix(".html"))
    if person_manifest:
        PersonReportGenerator.export_person_csv(person_manifest, photo_to_persons, base_out)
        PersonReportGenerator.export_person_json(person_manifest, photo_to_persons, base_out)
        PersonReportGenerator.export_person_html(person_manifest, photo_to_persons, base_out)

    return total_records

SUPPORTED_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff", ".tif", ".heic", ".heif", ".gif"
}

CSV_FIELDS = [
    "文件名", "主要分类", "最高置信度", "包含具体人物",
    "Top2分类", "Top2置信度", "Top3分类", "Top3置信度",
    "所有候选标签", "相对路径", "绝对路径", "文件大小(KB)",
    "分辨率", "状态",
]

# ==========================================
# 默认场景分类 Prompt 模版
# ==========================================
DEFAULT_CATEGORY_PROMPTS: Dict[str, List[str]] = {
    "女生": [
        "一张年轻女生的单人照片",
        "女性肖像特写",
        "漂亮的年轻女孩写真",
        "女士自拍照",
        "单人美女照片"
    ],
    "男生": [
        "一张年轻男生的单人照片",
        "男性肖像特写",
        "帅气的年轻男孩写真",
        "男士自拍照",
        "单人帅哥照片"
    ],
    "多人合影": [
        "多个人一起合影",
        "一群人的合照",
        "家庭聚会合影",
        "团队或朋友聚会照片",
        "多人排排站合照"
    ],
    "自然风景": [
        "美丽的自然风光与风景",
        "高山森林河流湖泊大海",
        "蓝天白云日落晚霞",
        "大自然景色",
        "开阔的自然风光大片"
    ],
    "城市建筑": [
        "繁华的城市街道与摩天大楼",
        "现代城市建筑街景与夜景",
        "房屋建筑外观与街道",
        "室内房间设计与装潢"
    ],
    "美食饮品": [
        "美味诱人的食物料理与菜肴",
        "餐桌上的餐点特写",
        "甜点蛋糕面包与美食小吃",
        "咖啡奶茶与饮品特写"
    ],
    "宠物动物": [
        "可爱的猫咪或小狗",
        "宠物猫狗特写照片",
        "野生动物或鸟类",
        "可爱的动物萌宠"
    ],
    "植物花卉": [
        "盛开的鲜花与花朵特写",
        "绿植盆栽与花草植物",
        "树木枝叶与植物细节"
    ],
    "动漫插画": [
        "二次元动漫插画与手绘",
        "卡通角色绘画",
        "游戏原画与CG画面",
        "数码插画作品"
    ],
    "文档截图": [
        "手机屏幕截图",
        "电脑网页截图或聊天记录",
        "带有大量文字的纸质文档表格或PPT",
        "发票账单文字截屏"
    ],
    "车辆交通": [
        "汽车跑车轿车摩托车",
        "道路上的车辆特写",
        "交通工具外观照片"
    ]
}

PEOPLE_SCENERY_PROMPTS: Dict[str, List[str]] = {
    "人物": ["人物肖像照片", "男士或女士的照片", "单人自拍或合影", "人类面孔特写"],
    "风景": ["自然风光或城市风景", "山水天空森林景色", "城市建筑与街道风光"],
    "其他": ["静物特写", "文档截图", "生活杂物", "抽象背景"]
}


# ==========================================
# 图像数据集加载器
# ==========================================
class FastImageDataset(Dataset):
    def __init__(self, image_paths: List[Path], transform):
        self.image_paths = image_paths
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Tuple[Optional[torch.Tensor], str, float, int, int, str]:
        path = self.image_paths[idx]
        file_size_kb = round(path.stat().st_size / 1024, 2)
        width, height = 0, 0
        try:
            with Image.open(path) as img:
                img = ImageOps.exif_transpose(img)
                width, height = img.size
                img_rgb = img.convert("RGB")
                tensor = self.transform(img_rgb) if self.transform else None
                return tensor, str(path), file_size_kb, width, height, ""
        except Exception as e:
            return None, str(path), file_size_kb, width, height, str(e)


def safe_collate_fn(batch):
    valid_batch = [item for item in batch if item[0] is not None]
    failed_batch = [item for item in batch if item[0] is None]

    if valid_batch:
        tensors = torch.stack([item[0] for item in valid_batch])
        paths = [item[1] for item in valid_batch]
        sizes = [item[2] for item in valid_batch]
        widths = [item[3] for item in valid_batch]
        heights = [item[4] for item in valid_batch]
        errors = [item[5] for item in valid_batch]
    else:
        tensors = None
        paths, sizes, widths, heights, errors = [], [], [], [], []

    return tensors, paths, sizes, widths, heights, errors, failed_batch


# ==========================================
# 场景分类器引擎 (Chinese-CLIP)
# ==========================================
class FastImageClassifier:
    def __init__(self, model_name: str = "ViT-B-16", device: str = "auto", use_fp16: bool = True):
        if device == "auto":
            if torch.backends.mps.is_available():
                self.device = "mps"
            elif torch.cuda.is_available():
                self.device = "cuda"
            else:
                self.device = "cpu"
        else:
            self.device = device

        self.use_fp16 = use_fp16 and (self.device in ["cuda", "mps"])
        cache_dir = os.path.expanduser("~/.cache/chinese_clip")
        os.makedirs(cache_dir, exist_ok=True)

        console.print(
            f"[bold green]✓[/bold green] 场景分类模型 [cyan]{model_name}[/cyan] | 设备: [bold yellow]{self.device.upper()}[/bold yellow] | FP16: [magenta]{self.use_fp16}[/magenta]"
        )

        self.model, self.preprocess = clip.load_from_name(
            model_name,
            device=self.device,
            download_root=cache_dir
        )
        self.model.eval()
        console.print("[dim]   ↳ 模型权重已加载，正在预热...[/dim]")

        # 预热模型（一次空 forward，触发 JIT/cuDNN 编译，后续 batch 速度更稳定）
        try:
            img_size = self.model.visual.image_size
        except AttributeError:
            img_size = 224
        warmup_tensor = torch.zeros((1, 3, img_size, img_size),
                                     device=self.device, dtype=torch.half if self.use_fp16 else torch.float32)
        with torch.no_grad():
            _ = self.model.encode_image(warmup_tensor)
        if self.device == "cuda":
            torch.cuda.synchronize()
        elif self.device == "mps":
            torch.mps.synchronize()
        del warmup_tensor
        console.print("[dim]   ↳ 模型预热完成，已就绪[/dim]")
        self.category_names: List[str] = []
        self.text_features: Optional[torch.Tensor] = None

    def setup_categories(self, category_prompts: Dict[str, List[str]]):
        self.category_names = list(category_prompts.keys())
        cat_count = len(self.category_names)
        console.print(f"[dim]   ↳ 正在预计算 {cat_count} 个类别的文本特征向量...[/dim]")
        category_embeddings = []

        with torch.no_grad():
            for idx, (cat_name, prompts) in enumerate(category_prompts.items(), 1):
                tokens = clip.tokenize(prompts).to(self.device)
                features = self.model.encode_text(tokens)
                features = features / features.norm(dim=-1, keepdim=True)
                mean_feature = features.mean(dim=0, keepdim=True)
                mean_feature = mean_feature / mean_feature.norm(dim=-1, keepdim=True)
                category_embeddings.append(mean_feature)
                console.print(f"[dim]      [{idx}/{cat_count}] {cat_name} ({len(prompts)} prompts)[/dim]")

            self.text_features = torch.cat(category_embeddings, dim=0)
            if self.use_fp16:
                self.text_features = self.text_features.half()
            console.print(f"[bold green]✓[/bold green] 文本特征向量预计算完成 ({cat_count} 类)")

    @torch.no_grad()
    def classify_batch(self, image_tensors: torch.Tensor, top_k: int = 3, threshold: float = 0.20) -> List[Dict]:
        image_tensors = image_tensors.to(self.device)
        if self.use_fp16:
            image_tensors = image_tensors.half()

        image_features = self.model.encode_image(image_tensors)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)

        if self.use_fp16:
            image_features = image_features.half()

        logit_scale = self.model.logit_scale.exp().item() if hasattr(self.model, "logit_scale") else 100.0
        similarity = (image_features @ self.text_features.T) * logit_scale
        probs = torch.softmax(similarity, dim=-1)

        batch_results = []
        actual_k = min(top_k, len(self.category_names))
        top_probs, top_indices = torch.topk(probs, k=actual_k, dim=-1)

        top_probs = top_probs.cpu().float().numpy()
        top_indices = top_indices.cpu().numpy()

        for i in range(len(image_tensors)):
            primary_idx = top_indices[i][0]
            primary_prob = float(top_probs[i][0])
            primary_cat = self.category_names[primary_idx]
            effective_category = f"未分类({primary_cat}?)" if primary_prob < threshold else primary_cat

            preds = []
            for rank in range(actual_k):
                preds.append({
                    "rank": rank + 1,
                    "category": self.category_names[top_indices[i][rank]],
                    "confidence": round(float(top_probs[i][rank]), 4)
                })

            batch_results.append({
                "primary_category": effective_category,
                "raw_top1_category": primary_cat,
                "confidence": round(primary_prob, 4),
                "predictions": preds
            })

        return batch_results


# ==========================================
# 人脸检测、特征提取与自动聚类引擎 (Face Clustering)
# ==========================================
class FaceClusterManager:
    def __init__(self, device: str = "auto", distance_threshold: float = 0.40):
        if not FACENET_AVAILABLE:
            raise ImportError("请先安装 facenet-pytorch: uv pip install facenet-pytorch")

        if device == "auto":
            self.embed_device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.embed_device = device

        # MTCNN 在 CPU 上运行避开 MPS 尺寸插值 bug，速度极快
        self.mtcnn = MTCNN(keep_all=True, min_face_size=40, thresholds=[0.6, 0.7, 0.7], device="cpu")
        self.facenet = InceptionResnetV1(pretrained="vggface2").eval().to(self.embed_device)
        self.distance_threshold = distance_threshold  # 余弦距离阈值，0.40 对应余弦相似度 0.60

        console.print(
            f"[bold green]✓[/bold green] 人脸识别与聚类引擎已就绪 | 特征网络设备: [bold yellow]{self.embed_device.upper()}[/bold yellow] | 距离阈值: [magenta]{self.distance_threshold}[/magenta]"
        )

    def extract_faces_from_image(self, img_path: str) -> List[Dict]:
        """从单张图片检测所有人脸并提取 512 维特征向量及缩略头像"""
        results = []
        try:
            with Image.open(img_path) as raw_img:
                img = ImageOps.exif_transpose(raw_img).convert("RGB")
                boxes, probs = self.mtcnn.detect(img)
                if boxes is None or len(boxes) == 0:
                    return []

                # 裁剪所有人脸区域并缩放为 160x160
                face_tensors = []
                valid_boxes = []
                valid_probs = []
                thumbnails = []

                for box, prob in zip(boxes, probs):
                    if prob < 0.85:  # 过滤低置信度噪点
                        continue
                    x1, y1, x2, y2 = [int(coord) for coord in box]
                    # 边界保护与外扩
                    w, h = img.size
                    pad_w = int((x2 - x1) * 0.15)
                    pad_h = int((y2 - y1) * 0.15)
                    x1 = max(0, x1 - pad_w)
                    y1 = max(0, y1 - pad_h)
                    x2 = min(w, x2 + pad_w)
                    y2 = min(h, y2 + pad_h)

                    if x2 - x1 < 20 or y2 - y1 < 20:
                        continue

                    face_crop = img.crop((x1, y1, x2, y2)).resize((160, 160), Image.Resampling.BILINEAR)

                    # 生成 Base64 头像缩略图（用于 HTML 交互展示）
                    buf = io.BytesIO()
                    face_crop.resize((96, 96)).save(buf, format="JPEG", quality=85)
                    thumb_b64 = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")

                    # 转 Tensor 并标准化
                    face_np = np.float32(face_crop)
                    face_t = torch.from_numpy(face_np).permute(2, 0, 1)
                    face_t = (face_t - 127.5) / 128.0

                    face_tensors.append(face_t)
                    valid_boxes.append([x1, y1, x2, y2])
                    valid_probs.append(float(prob))
                    thumbnails.append(thumb_b64)

                if not face_tensors:
                    return []

                batch_tensors = torch.stack(face_tensors).to(self.embed_device)
                with torch.no_grad():
                    embeddings = self.facenet(batch_tensors)
                    # L2 归一化
                    embeddings = embeddings / embeddings.norm(dim=-1, keepdim=True)
                    embeddings_np = embeddings.cpu().numpy()

                for i in range(len(face_tensors)):
                    results.append({
                        "image_path": img_path,
                        "box": valid_boxes[i],
                        "prob": valid_probs[i],
                        "embedding": embeddings_np[i],
                        "thumbnail_b64": thumbnails[i]
                    })
        except Exception as e:
            pass

        return results

    def cluster_faces(self, all_detected_faces: List[Dict]) -> Tuple[Dict[str, Dict], Dict[str, List[str]]]:
        """
        基于余弦距离对所有人脸向量执行层次聚类 (AgglomerativeClustering)，
        并按出现频次降序生成标准编号：Person_001, Person_002, ...
        """
        if not all_detected_faces:
            return {}, {}

        console.print(f"[dim]正在对提取到的 {len(all_detected_faces)} 张人脸特征向量执行聚类分析...[/dim]")

        embeddings = np.array([f["embedding"] for f in all_detected_faces])

        # 使用余弦距离层次聚类 (Average Linkage)
        clustering = AgglomerativeClustering(
            n_clusters=None,
            metric="cosine",
            linkage="average",
            distance_threshold=self.distance_threshold
        )
        labels = clustering.fit_predict(embeddings)

        # 统计每个簇包含的人脸
        clusters = defaultdict(list)
        for idx, label in enumerate(labels):
            clusters[label].append(all_detected_faces[idx])

        # 按簇内照片出现频次（去重后的照片数量）降序排列
        sorted_clusters = sorted(
            clusters.items(),
            key=lambda item: len(set(f["image_path"] for f in item[1])),
            reverse=True
        )

        person_manifest: Dict[str, Dict] = {}
        photo_to_persons: Dict[str, List[str]] = defaultdict(list)

        for person_idx, (_, face_list) in enumerate(sorted_clusters, start=1):
            person_id = f"Person_{person_idx:03d}"
            unique_photos = sorted(list(set(f["image_path"] for f in face_list)))

            # 选取置信度最高的人脸作为代表头像
            best_face = max(face_list, key=lambda x: x["prob"])

            person_manifest[person_id] = {
                "person_id": person_id,
                "display_name": person_id,
                "photo_count": len(unique_photos),
                "total_face_detections": len(face_list),
                "avatar_b64": best_face["thumbnail_b64"],
                "photos": unique_photos,
                "representative_photo": best_face["image_path"]
            }

            for p in unique_photos:
                photo_to_persons[p].append(person_id)

        console.print(f"[bold green]✓[/bold green] 人脸聚类完成，共识别出 [bold cyan]{len(person_manifest)}[/bold cyan] 个独立人物编号")
        return person_manifest, photo_to_persons


# ==========================================
# 独立人物报表生成器 (Person Manifest Exporter)
# ==========================================
class PersonReportGenerator:
    @staticmethod
    def export_person_csv(person_manifest: Dict[str, Dict], photo_to_persons: Dict[str, List[str]], base_path: Path):
        """导出人物汇总清单与照片人物映射清单 CSV"""
        # 1. 人物维度清单
        person_rows = []
        for pid, data in person_manifest.items():
            person_rows.append({
                "人物编号": data["person_id"],
                "默认显示名称": data["display_name"],
                "出现照片总数": data["photo_count"],
                "人脸检测总次数": data["total_face_detections"],
                "代表照片路径": data["representative_photo"],
                "包含该人物的所有照片列表": "; ".join([Path(p).name for p in data["photos"]])
            })
        df_persons = pd.DataFrame(person_rows)
        p_path = base_path.with_name(base_path.stem + "_person_summary.csv")
        df_persons.to_csv(p_path, index=False, encoding="utf-8-sig")
        console.print(f"[bold green]✓[/bold green] 人物维度汇总清单: [cyan]{p_path}[/cyan]")

        # 2. 照片维度人物映射清单
        photo_rows = []
        for photo_p, pids in photo_to_persons.items():
            photo_rows.append({
                "文件名": Path(photo_p).name,
                "包含人物编号": ", ".join(pids),
                "人物数量": len(pids),
                "照片绝对路径": photo_p
            })
        df_photos = pd.DataFrame(photo_rows)
        map_path = base_path.with_name(base_path.stem + "_photo_person_mapping.csv")
        df_photos.to_csv(map_path, index=False, encoding="utf-8-sig")
        console.print(f"[bold green]✓[/bold green] 照片-人物关联清单: [cyan]{map_path}[/cyan]")

    @staticmethod
    def export_person_json(person_manifest: Dict[str, Dict], photo_to_persons: Dict[str, List[str]], base_path: Path):
        """导出结构化人物分类 JSON"""
        json_path = base_path.with_name(base_path.stem + "_person_manifest.json")
        payload = {
            "metadata": {
                "generated_at": datetime.now().isoformat(),
                "total_unique_persons": len(person_manifest),
                "total_photos_with_faces": len(photo_to_persons)
            },
            "persons": person_manifest,
            "photo_to_persons": photo_to_persons
        }
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        console.print(f"[bold green]✓[/bold green] 独立人物 JSON 清单: [cyan]{json_path}[/cyan]")

    @staticmethod
    def export_person_html(person_manifest: Dict[str, Dict], photo_to_persons: Dict[str, List[str]], base_path: Path):
        """生成专属人物相册可视化网页报告 (类似 Apple Photos 人物相册)"""
        html_path = base_path.with_name(base_path.stem + "_person_gallery.html")
        html_persons = []
        for person in person_manifest.values():
            html_persons.append({
                "person_id": person["person_id"],
                "display_name": person["display_name"],
                "photo_count": person["photo_count"],
                "avatar_b64": person["avatar_b64"],
                "photos": [
                    {"filename": Path(photo_path).name, "file_uri": local_file_uri(photo_path)}
                    for photo_path in person["photos"]
                ],
            })
        persons_json = json_for_inline_script(html_persons)

        html_content = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>专属人物相册与聚类清单 (Person Album Gallery)</title>
    <style>
        :root {{
            --bg-color: #0b0f19;
            --card-bg: #151d30;
            --card-border: #24324f;
            --accent: #38bdf8;
            --text-main: #f8fafc;
            --text-muted: #94a3b8;
        }}
        * {{ box-sizing: border-box; margin: 0; padding: 0; }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
            background: var(--bg-color);
            color: var(--text-main);
            padding: 24px;
        }}
        header {{
            margin-bottom: 24px;
            padding-bottom: 16px;
            border-bottom: 1px solid var(--card-border);
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 12px;
        }}
        h1 {{ font-size: 24px; font-weight: 700; color: #fff; }}
        .header-btn {{
            background: var(--accent);
            color: #000;
            border: none;
            padding: 8px 16px;
            border-radius: 8px;
            font-weight: 600;
            cursor: pointer;
            font-size: 13px;
        }}

        /* 人物头像网格 */
        .section-title {{ font-size: 16px; margin-bottom: 14px; color: var(--text-muted); }}
        .person-avatars-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(130px, 1fr));
            gap: 16px;
            margin-bottom: 32px;
        }}
        .avatar-card {{
            background: var(--card-bg);
            border: 2px solid var(--card-border);
            border-radius: 16px;
            padding: 14px 10px;
            display: flex;
            flex-direction: column;
            align-items: center;
            cursor: pointer;
            transition: all 0.2s;
            position: relative;
        }}
        .avatar-card:hover {{
            border-color: var(--accent);
            transform: translateY(-2px);
        }}
        .avatar-card.active {{
            border-color: var(--accent);
            background: #1e293b;
            box-shadow: 0 0 15px rgba(56, 189, 248, 0.25);
        }}
        .avatar-img {{
            width: 72px;
            height: 72px;
            border-radius: 50%;
            object-fit: cover;
            border: 2px solid var(--card-border);
            margin-bottom: 10px;
        }}
        .person-id {{
            font-size: 14px;
            font-weight: 600;
            color: #fff;
            margin-bottom: 4px;
            text-align: center;
        }}
        .person-count {{
            font-size: 12px;
            color: var(--accent);
            background: rgba(56, 189, 248, 0.1);
            padding: 2px 8px;
            border-radius: 12px;
        }}
        .rename-input {{
            width: 100%;
            background: #0f172a;
            border: 1px solid var(--accent);
            color: #fff;
            font-size: 12px;
            padding: 2px 4px;
            border-radius: 4px;
            text-align: center;
            display: none;
        }}

        /* 照片画廊 */
        .gallery-header {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 16px;
            border-top: 1px solid var(--card-border);
            padding-top: 20px;
        }}
        .gallery-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(240px, 1fr));
            gap: 14px;
        }}
        .photo-card {{
            background: var(--card-bg);
            border: 1px solid var(--card-border);
            border-radius: 10px;
            overflow: hidden;
        }}
        .photo-img-wrap {{
            width: 100%;
            height: 180px;
            background: #000;
        }}
        .photo-img-wrap img {{
            width: 100%;
            height: 100%;
            object-fit: cover;
        }}
        .photo-footer {{
            padding: 10px;
            font-size: 12px;
            color: var(--text-muted);
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }}
    </style>
</head>
<body>
    <header>
        <div>
            <h1>👥 专属人物相册分类清单</h1>
            <p style="color: var(--text-muted); font-size: 13px; margin-top: 4px;">
                共识别出 {len(person_manifest)} 个独立人物 · 双击人物名称可直接在网页上改名并导出映射
            </p>
        </div>
        <button class="header-btn" id="exportRenamedMap">💾 导出人物重命名映射表</button>
    </header>

    <div class="section-title">选择人物卡片查看其所有照片：</div>
    <div class="person-avatars-grid" id="avatarsGrid"></div>

    <div class="gallery-header">
        <h2 id="currentPersonTitle" style="font-size: 18px;">正在浏览人物照片</h2>
        <span id="currentPhotoCount" style="color: var(--text-muted); font-size: 13px;"></span>
    </div>
    <div class="gallery-grid" id="galleryGrid"></div>

    <script>
        {HTML_ESCAPE_JS}
        const persons = {persons_json};
        let selectedPersonId = persons.length > 0 ? persons[0].person_id : null;
        const nameOverrides = Object.create(null);

        const avatarsGrid = document.getElementById("avatarsGrid");
        const galleryGrid = document.getElementById("galleryGrid");
        const titleElem = document.getElementById("currentPersonTitle");
        const countElem = document.getElementById("currentPhotoCount");

        function renderAvatars() {{
            avatarsGrid.innerHTML = persons.map(p => {{
                const dispName = String(nameOverrides[p.person_id] || p.display_name || "");
                const personId = escapeHtml(p.person_id);
                const safeAvatar = typeof p.avatar_b64 === "string"
                    && p.avatar_b64.startsWith("data:image/jpeg;base64,")
                    ? p.avatar_b64
                    : "";
                const isActive = p.person_id === selectedPersonId ? "active" : "";
                return `
                    <div class="avatar-card ${{isActive}}" data-person-id="${{personId}}">
                        <img class="avatar-img" src="${{escapeHtml(safeAvatar)}}" alt="${{personId}}">
                        <span class="person-id" id="name-${{personId}}">${{escapeHtml(dispName)}}</span>
                        <input class="rename-input" id="input-${{personId}}" data-person-id="${{personId}}" value="${{escapeHtml(dispName)}}">
                        <span class="person-count">${{escapeHtml(p.photo_count)}} 张</span>
                    </div>
                `;
            }}).join("");
        }}

        window.selectPerson = function(pid) {{
            if (selectedPersonId === pid) return;
            selectedPersonId = pid;
            renderAvatars();
            renderGallery();
        }};

        window.startRename = function(event, pid) {{
            event.stopPropagation();
            const span = document.getElementById("name-" + pid);
            const input = document.getElementById("input-" + pid);
            if (!span || !input) return;
            span.style.display = "none";
            input.style.display = "block";
            input.focus();
            input.select();
        }};

        window.finishRename = function(pid) {{
            const span = document.getElementById("name-" + pid);
            const input = document.getElementById("input-" + pid);
            if (!span || !input) return;
            const val = input.value.trim();
            if (val) {{
                nameOverrides[pid] = val;
            }}
            input.style.display = "none";
            span.style.display = "block";
            renderAvatars();
            renderGallery();
        }};

        avatarsGrid.addEventListener("click", (event) => {{
            const target = event.target instanceof Element ? event.target : null;
            const card = target && target.closest(".avatar-card[data-person-id]");
            if (!card || (target && target.closest(".rename-input"))) return;
            window.selectPerson(card.dataset.personId);
        }});
        avatarsGrid.addEventListener("dblclick", (event) => {{
            const target = event.target instanceof Element ? event.target : null;
            const card = target && target.closest(".avatar-card[data-person-id]");
            if (!card || (target && target.closest(".rename-input"))) return;
            window.startRename(event, card.dataset.personId);
        }});
        avatarsGrid.addEventListener("focusout", (event) => {{
            if (event.target instanceof HTMLInputElement && event.target.matches(".rename-input")) {{
                window.finishRename(event.target.dataset.personId);
            }}
        }});
        avatarsGrid.addEventListener("keydown", (event) => {{
            if (event.target instanceof HTMLInputElement
                && event.target.matches(".rename-input")
                && event.key === "Enter") {{
                event.target.blur();
            }}
        }});

        function renderGallery() {{
            const person = persons.find(p => p.person_id === selectedPersonId);
            if (!person) return;

            const dispName = nameOverrides[person.person_id] || person.display_name;
            titleElem.textContent = `人物: ${{dispName}} (${{person.person_id}})`;
            countElem.textContent = `共 ${{person.photos.length}} 张照片`;

            galleryGrid.innerHTML = person.photos.map(photo => {{
                const filename = String(photo.filename || "");
                const fileUrl = typeof photo.file_uri === "string" && photo.file_uri.startsWith("file:")
                    ? photo.file_uri
                    : "";
                return `
                    <div class="photo-card">
                        <div class="photo-img-wrap">
                            <img src="${{escapeHtml(fileUrl)}}" loading="lazy" alt="${{escapeHtml(filename)}}">
                        </div>
                        <div class="photo-footer" title="${{escapeHtml(filename)}}">${{escapeHtml(filename)}}</div>
                    </div>
                `;
            }}).join("");
        }}

        window.exportRenamedMap = function() {{
            const mapping = Object.create(null);
            persons.forEach(p => {{
                mapping[p.person_id] = nameOverrides[p.person_id] || p.display_name;
            }});
            const blob = new Blob([JSON.stringify(mapping, null, 2)], {{ type: "application/json" }});
            const url = URL.createObjectURL(blob);
            const a = document.createElement("a");
            a.href = url;
            a.download = "person_names_mapping.json";
            a.click();
        }};
        document.getElementById("exportRenamedMap").addEventListener("click", window.exportRenamedMap);

        renderAvatars();
        renderGallery();
    </script>
</body>
</html>"""
        with open(html_path, "w", encoding="utf-8") as f:
            f.write(html_content)
        console.print(f"[bold green]✓[/bold green] 专属独立人物画廊网页已生成: [cyan]{html_path}[/cyan]")


# ==========================================
# 综合报表导出 (通用场景 CSV/JSON/HTML)
# ==========================================
class ReportGenerator:
    @staticmethod
    def export_csv(records: List[Dict], output_path: Path):
        rows = []
        for r in records:
            preds = r.get("predictions", [])
            row = {
                "文件名": r["filename"],
                "主要分类": r["primary_category"],
                "最高置信度": f"{r['confidence'] * 100:.1f}%",
                "包含具体人物": ", ".join(r.get("persons_present", [])) if r.get("persons_present") else "无/未检测",
                "Top2分类": preds[1]["category"] if len(preds) > 1 else "",
                "Top2置信度": f"{preds[1]['confidence'] * 100:.1f}%" if len(preds) > 1 else "",
                "Top3分类": preds[2]["category"] if len(preds) > 2 else "",
                "Top3置信度": f"{preds[2]['confidence'] * 100:.1f}%" if len(preds) > 2 else "",
                "所有候选标签": "; ".join([f"{p['category']}({p['confidence']*100:.0f}%)" for p in preds]),
                "相对路径": r["relative_path"],
                "绝对路径": r["absolute_path"],
                "文件大小(KB)": r["file_size_kb"],
                "分辨率": f"{r['width']}x{r['height']}" if r["width"] > 0 else "未知",
                "状态": r["status"]
            }
            rows.append(row)

        df = pd.DataFrame(rows)
        df.to_csv(output_path, index=False, encoding="utf-8-sig")
        console.print(f"[bold green]✓[/bold green] 综合场景 CSV 清单: [cyan]{output_path}[/cyan]")

    @staticmethod
    def export_json(records: List[Dict], stats: Dict, output_path: Path):
        payload = {
            "metadata": {
                "generated_at": datetime.now().isoformat(),
                "statistics": stats
            },
            "records": records
        }
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        console.print(f"[bold green]✓[/bold green] 综合场景 JSON 清单: [cyan]{output_path}[/cyan]")

    @staticmethod
    def export_html(records: List[Dict], stats: Dict, output_path: Path):
        category_counts = stats.get("category_distribution", {})
        sorted_categories = sorted(category_counts.items(), key=lambda x: x[1], reverse=True)
        html_records = []
        for record in records:
            html_record = dict(record)
            absolute_path = html_record.pop("absolute_path")
            html_record["file_uri"] = local_file_uri(absolute_path)
            html_records.append(html_record)
        json_data = json_for_inline_script(html_records)
        categories_json = json_for_inline_script([cat for cat, _ in sorted_categories])

        html_content = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>批量图片分类识别清单 - 综合报告</title>
    <style>
        :root {{
            --bg-color: #0f172a;
            --card-bg: #1e293b;
            --card-border: #334155;
            --text-main: #f8fafc;
            --text-muted: #94a3b8;
            --accent: #38bdf8;
            --badge-bg: #0369a1;
            --tag-bg: #334155;
            --person-tag: #059669;
        }}
        * {{ box-sizing: border-box; margin: 0; padding: 0; }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
            background-color: var(--bg-color);
            color: var(--text-main);
            padding: 24px;
            line-height: 1.5;
        }}
        header {{
            margin-bottom: 24px;
            padding-bottom: 16px;
            border-bottom: 1px solid var(--card-border);
        }}
        h1 {{ font-size: 24px; font-weight: 700; color: #fff; margin-bottom: 8px; }}
        .meta-bar {{
            display: flex;
            flex-wrap: wrap;
            gap: 16px;
            color: var(--text-muted);
            font-size: 14px;
        }}
        .stat-badge {{
            background: #1e293b;
            padding: 4px 12px;
            border-radius: 6px;
            border: 1px solid var(--card-border);
        }}
        .stat-badge b {{ color: var(--accent); }}

        .controls {{
            display: flex;
            flex-wrap: wrap;
            gap: 12px;
            align-items: center;
            margin-bottom: 20px;
        }}
        .search-box {{
            flex: 1;
            min-width: 240px;
            background: var(--card-bg);
            border: 1px solid var(--card-border);
            color: #fff;
            padding: 8px 14px;
            border-radius: 8px;
            font-size: 14px;
            outline: none;
        }}
        .search-box:focus {{ border-color: var(--accent); }}
        
        .cat-tabs {{
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
        }}
        .tab-btn {{
            background: var(--card-bg);
            border: 1px solid var(--card-border);
            color: var(--text-muted);
            padding: 6px 14px;
            border-radius: 20px;
            font-size: 13px;
            cursor: pointer;
            transition: all 0.2s;
        }}
        .tab-btn:hover {{ color: #fff; border-color: var(--accent); }}
        .tab-btn.active {{
            background: var(--badge-bg);
            color: #fff;
            border-color: var(--accent);
            font-weight: 600;
        }}

        .category-summary {{
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(140px, 1fr));
            gap: 10px;
            margin-bottom: 24px;
        }}
        .summary-pill {{
            background: var(--card-bg);
            border: 1px solid var(--card-border);
            padding: 10px 12px;
            border-radius: 8px;
            display: flex;
            justify-content: space-between;
            align-items: center;
            cursor: pointer;
        }}
        .summary-pill:hover {{ border-color: var(--accent); }}
        .summary-pill .name {{ font-size: 13px; color: var(--text-main); }}
        .summary-pill .count {{ font-size: 15px; font-weight: 700; color: var(--accent); }}

        .gallery-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(280px, 1fr));
            gap: 16px;
        }}
        .card {{
            background: var(--card-bg);
            border: 1px solid var(--card-border);
            border-radius: 10px;
            overflow: hidden;
            display: flex;
            flex-direction: column;
            transition: transform 0.15s, border-color 0.15s;
        }}
        .card:hover {{
            transform: translateY(-2px);
            border-color: var(--accent);
        }}
        .img-container {{
            width: 100%;
            height: 200px;
            background: #090d16;
            display: flex;
            align-items: center;
            justify-content: center;
            overflow: hidden;
            position: relative;
        }}
        .img-container img {{
            width: 100%;
            height: 100%;
            object-fit: cover;
        }}
        .card-badge {{
            position: absolute;
            top: 8px;
            right: 8px;
            background: rgba(15, 23, 42, 0.85);
            backdrop-filter: blur(4px);
            border: 1px solid var(--accent);
            color: #fff;
            padding: 3px 8px;
            border-radius: 6px;
            font-size: 12px;
            font-weight: 600;
        }}
        .card-body {{
            padding: 12px;
            display: flex;
            flex-direction: column;
            gap: 8px;
            flex: 1;
        }}
        .card-title {{
            font-size: 13px;
            font-weight: 600;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
            color: #f1f5f9;
        }}
        .card-tags {{
            display: flex;
            flex-wrap: wrap;
            gap: 4px;
        }}
        .tag {{
            font-size: 11px;
            background: var(--tag-bg);
            color: #cbd5e1;
            padding: 2px 6px;
            border-radius: 4px;
        }}
        .person-tag {{
            font-size: 11px;
            background: var(--person-tag);
            color: #fff;
            font-weight: 600;
            padding: 2px 6px;
            border-radius: 4px;
        }}
        .card-footer {{
            margin-top: auto;
            display: flex;
            justify-content: space-between;
            font-size: 11px;
            color: var(--text-muted);
            border-top: 1px solid rgba(255, 255, 255, 0.05);
            padding-top: 6px;
        }}
        #no-results {{
            grid-column: 1 / -1;
            text-align: center;
            padding: 60px 0;
            color: var(--text-muted);
            font-size: 16px;
        }}
    </style>
</head>
<body>
    <header>
        <h1>🖼️ 批量图片识别分类清单 (综合视图)</h1>
        <div class="meta-bar">
            <span class="stat-badge">扫描总数: <b>{stats.get('total_scanned', 0)}</b></span>
            <span class="stat-badge">成功处理: <b>{stats.get('total_success', 0)}</b></span>
            <span class="stat-badge">总耗时: <b>{stats.get('elapsed_seconds', 0):.2f}s</b></span>
            <span class="stat-badge">处理速度: <b>{stats.get('fps', 0):.1f} FPS</b></span>
        </div>
    </header>

    <div class="category-summary" id="categorySummary"></div>

    <div class="controls">
        <input type="text" class="search-box" id="searchBox" placeholder="搜索文件名、分类、具体人物ID (如 Person_001)...">
        <div class="cat-tabs" id="catTabs"></div>
    </div>

    <div class="gallery-grid" id="galleryGrid"></div>
    <div id="no-results" style="display: none;">未找到匹配的图片记录</div>

    <script>
        {HTML_ESCAPE_JS}
        const allRecords = {json_data};
        const allCategories = {categories_json};
        let currentCategory = "全部";
        let searchQuery = "";

        const summaryContainer = document.getElementById("categorySummary");
        const tabsContainer = document.getElementById("catTabs");
        const gridContainer = document.getElementById("galleryGrid");
        const searchBox = document.getElementById("searchBox");
        const noResults = document.getElementById("no-results");

        const categoryCounts = Object.create(null);
        categoryCounts["全部"] = allRecords.length;
        allRecords.forEach(r => {{
            const cat = r.primary_category || "未分类";
            categoryCounts[cat] = (categoryCounts[cat] || 0) + 1;
        }});

        let summaryHtml = `
            <div class="summary-pill" data-category="全部">
                <span class="name">全部图片</span>
                <span class="count">${{allRecords.length}}</span>
            </div>
        `;
        allCategories.forEach(cat => {{
            const count = categoryCounts[cat] || 0;
            if (count > 0) {{
                const safeCategory = escapeHtml(cat);
                summaryHtml += `
                    <div class="summary-pill" data-category="${{safeCategory}}">
                        <span class="name">${{safeCategory}}</span>
                        <span class="count">${{count}}</span>
                    </div>
                `;
            }}
        }});
        summaryContainer.innerHTML = summaryHtml;

        function renderTabs() {{
            let tabsHtml = `<button class="tab-btn ${{currentCategory === '全部' ? 'active' : ''}}" data-category="全部">全部 (${{allRecords.length}})</button>`;
            allCategories.forEach(cat => {{
                const count = categoryCounts[cat] || 0;
                if (count > 0) {{
                    const safeCategory = escapeHtml(cat);
                    tabsHtml += `<button class="tab-btn ${{currentCategory === cat ? 'active' : ''}}" data-category="${{safeCategory}}">${{safeCategory}} (${{count}})</button>`;
                }}
            }});
            tabsContainer.innerHTML = tabsHtml;
        }}

        window.selectCategory = function(cat) {{
            currentCategory = cat;
            renderTabs();
            renderGallery();
        }};
        const handleCategoryClick = (event) => {{
            const target = event.target instanceof Element ? event.target.closest("[data-category]") : null;
            if (target) window.selectCategory(target.dataset.category);
        }};
        summaryContainer.addEventListener("click", handleCategoryClick);
        tabsContainer.addEventListener("click", handleCategoryClick);

        searchBox.addEventListener("input", (e) => {{
            searchQuery = e.target.value.trim().toLowerCase();
            renderGallery();
        }});

        function renderGallery() {{
            const filtered = allRecords.filter(r => {{
                const matchCategory = (currentCategory === "全部") || (r.primary_category === currentCategory);
                if (!matchCategory) return false;

                if (!searchQuery) return true;
                const matchName = r.filename.toLowerCase().includes(searchQuery);
                const matchPersons = (r.persons_present || []).some(p => p.toLowerCase().includes(searchQuery));
                const matchTags = (r.predictions || []).some(p => p.category.toLowerCase().includes(searchQuery));
                return matchName || matchPersons || matchTags;
            }});

            if (filtered.length === 0) {{
                gridContainer.innerHTML = "";
                noResults.style.display = "block";
                return;
            }}
            noResults.style.display = "none";

            let cardsHtml = "";
            filtered.forEach(r => {{
                const confPercent = Math.round(r.confidence * 100);
                const filename = String(r.filename || "");
                const primaryCategory = String(r.primary_category || "");
                const relativePath = String(r.relative_path || "");
                const shortPath = relativePath.length > 20 ? "..." + relativePath.slice(-18) : relativePath;
                const tagsHtml = (r.predictions || []).map(p =>
                    `<span class="tag">${{escapeHtml(p.category)}} ${{Math.round(p.confidence * 100)}}%</span>`
                ).join("");

                const personsHtml = (r.persons_present || []).map(p =>
                    `<span class="person-tag">👤 ${{escapeHtml(p)}}</span>`
                ).join("");

                const imgUrl = typeof r.file_uri === "string" && r.file_uri.startsWith("file:")
                    ? r.file_uri
                    : "";

                cardsHtml += `
                    <div class="card">
                        <div class="img-container">
                            <img src="${{escapeHtml(imgUrl)}}" alt="${{escapeHtml(filename)}}" loading="lazy">
                            <div class="card-badge">${{escapeHtml(primaryCategory)}} · ${{confPercent}}%</div>
                        </div>
                        <div class="card-body">
                            <div class="card-title" title="${{escapeHtml(filename)}}">${{escapeHtml(filename)}}</div>
                            ${{personsHtml ? `<div class="card-tags">${{personsHtml}}</div>` : ''}}
                            <div class="card-tags">${{tagsHtml}}</div>
                            <div class="card-footer">
                                <span>${{escapeHtml(r.width)}}×${{escapeHtml(r.height)}} · ${{escapeHtml(r.file_size_kb)}}KB</span>
                                <span title="${{escapeHtml(relativePath)}}">${{escapeHtml(shortPath)}}</span>
                            </div>
                        </div>
                    </div>
                `;
            }});
            gridContainer.innerHTML = cardsHtml;
        }}

        renderTabs();
        renderGallery();
    </script>
</body>
</html>"""
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(html_content)
        console.print(f"[bold green]✓[/bold green] 综合 HTML 报表已生成: [cyan]{output_path}[/cyan]")


# ==========================================
# 流式 CSV 写入器 (Streaming CSV Writer)
# ==========================================
class StreamingCSVWriter:
    """边处理边写 CSV，避免 50K+ 条记录全量占内存"""

    def __init__(self, output_path: Path, append: bool = False):
        self.output_path = output_path
        self._file = open(output_path, "a" if append else "w", newline="", encoding="utf-8-sig")
        self._writer = csv.DictWriter(self._file, fieldnames=CSV_FIELDS, extrasaction="ignore")
        if not append or output_path.stat().st_size == 0:
            self._writer.writeheader()
        self._count = 0

    def write_row(self, row: Dict):
        self._writer.writerow(row)
        self._count += 1

    def close(self):
        self._file.close()
        console.print(f"[bold green]✓[/bold green] [cyan]{self.output_path.name}[/cyan] ([cyan]{self._count}[/cyan] 行)")


# ==========================================
# 辅助函数与命令行主流程
# ==========================================
def load_processed_state(script_dir: Path) -> set:
    """加载已处理记录（文件路径集合）"""
    state_file = script_dir / ".classification_state.json"
    if state_file.exists():
        try:
            with open(state_file, "r", encoding="utf-8") as f:
                data = json.load(f)
                return set(data.get("processed_paths", []))
        except Exception:
            return set()
    return set()


def save_processed_state(script_dir: Path, processed_paths: set):
    """保存已处理记录"""
    state_file = script_dir / ".classification_state.json"
    payload = {
        "processed_paths": sorted(list(processed_paths)),
        "last_updated": datetime.now().isoformat(),
    }
    with open(state_file, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def _safe_relpath(fpath: str, base: Path) -> str:
    """计算相对路径，失败时返回绝对路径"""
    try:
        return str(Path(fpath).relative_to(base))
    except ValueError:
        return fpath


def scan_images(directory: Path, recursive: bool = True, skip_paths: set = None,
                progress_callback=None) -> List[Path]:
    """扫描图片，跳过已处理过的；递归时逐目录报告进度"""
    skip_paths = skip_paths or set()
    images = []
    extensions = SUPPORTED_EXTENSIONS

    if recursive:
        # 逐目录遍历，支持进度回调
        dirs_visited = 0
        for root, dirs, files in os.walk(str(directory)):
            dirs_visited += 1
            if progress_callback:
                progress_callback(dirs_visited, root)
            root_path = Path(root)
            for fname in files:
                fpath = root_path / fname
                if fpath.suffix.lower() in extensions:
                    images.append(fpath)
    else:
        for ext in extensions:
            images.extend(directory.glob(f"*{ext}"))
            images.extend(directory.glob(f"*{ext.upper()}"))

    # 去重并跳过已处理的
    unique = sorted(list(set(images)))
    return [p for p in unique if str(p.resolve()) not in skip_paths]


def parse_custom_categories(cat_str_or_file: str) -> Dict[str, List[str]]:
    if os.path.isfile(cat_str_or_file):
        with open(cat_str_or_file, "r", encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, dict):
                return {k: (v if isinstance(v, list) else [v]) for k, v in data.items()}
            elif isinstance(data, list):
                categories = data
            else:
                raise ValueError("JSON 配置文件格式应为字典或列表")
    else:
        categories = [c.strip() for c in cat_str_or_file.split(",") if c.strip()]

    prompts_map = {}
    for c in categories:
        prompts_map[c] = [
            f"一张{c}的高清照片",
            f"{c}的特写照片",
            f"主体为{c}的图像",
            f"美丽的{c}",
            f"{c}画面",
            c
        ]
    return prompts_map


# ==========================================
# 默认配置 (在此修改运行参数)
# =============================================
CONFIG = {
    # 分类系统: "default"(11大类) / "simple"(人物/风景/其他) / JSON配置文件路径
    "categories": "default",
    # 每次送入 GPU 的图片数量 (MPS 推荐 256, CUDA 可更高)
    "batch_size": 256,
    # 多线程读取图片的 Worker 数
    "workers": 4,
    # 最低置信度阈值 (低于此值标记为"未分类")
    "threshold": 0.20,
    # 记录前 K 个预测标签及置信度
    "top_k": 3,
    # 输出格式: "all" / "csv" / "json" / "html"
    "output_format": "all",
    # 是否递归扫描子目录
    "recursive": True,
    # 计算设备: "auto" / "mps" / "cuda" / "cpu"
    "device": "auto",
    # Chinese-CLIP 模型规格
    "model": "ViT-B-16",
    # 是否开启人脸检测与聚类
    "face_cluster": True,
    # 人脸聚类余弦距离阈值 (越小归为同一人越严格)
    "face_threshold": 0.40,
    # 场景分类结果中可直接排除人脸检测的无人类别（命中这些类别的图片跳过 MTCNN）
    # 默认类别中的: 自然风景, 城市建筑, 美食饮品, 植物花卉, 动漫插画, 文档截图, 车辆交通
    # 注意: "宠物动物" 不排除（可能有人合影）; 低置信度的"未分类"也不排除
    # 若为空列表 []，则自动根据类别名称中是否含"人/男/女/合影"等关键词推断
    "face_skip_categories": [
        "自然风景", "城市建筑", "美食饮品", "植物花卉", "动漫插画", "文档截图", "车辆交通",
    ],
    # watch 模式下两次扫描之间的等待秒数
    "watch_interval": 180,
}


def main():
    parser = argparse.ArgumentParser(
        description="🚀 高性能批量图片与具体人物识别分类器 (仅生成分类清单，不移动/复制原文件)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("input_dir", type=str, nargs="?", default=None,
                        help="待分类的图片文件夹路径 (也可直接拖拽文件夹到 classify.sh 上)")
    parser.add_argument("--watch", action="store_true", default=True,
                        help="持续监控模式：处理完后自动重新扫描，发现新图片继续处理 (默认开启)")
    parser.add_argument("--no-watch", dest="watch", action="store_false",
                        help="单次模式：处理完当前图片后退出，不持续监控")
    parser.add_argument("--interval", type=int, default=180,
                        help="持续监控模式下两次扫描之间的等待秒数")
    args = parser.parse_args()

    c = CONFIG
    c["watch_interval"] = args.interval

    # 支持从命令行传入目录，或读取 CONFIG 中的默认值
    input_path = Path(args.input_dir).resolve() if args.input_dir else None
    if input_path is None or not input_path.exists() or not input_path.is_dir():
        console.print("[bold red]用法:[/bold red] 将图片文件夹拖到 classify.sh 上，或在命令行传入目录路径")
        console.print("  示例: ./classify.sh /path/to/your/photos")
        sys.exit(1)

    watch_tag = "[bold green]🔄 持续监控模式[/bold green]" if args.watch else "[dim]单次执行模式[/dim]"
    console.print(Panel.fit(
        "[bold cyan]⚡ 批量图片与具体人物识别分类器[/bold cyan]\n"
        "[dim]场景多模态分类 + 人物长相自动聚类编号 · 独立人物清单 · 零文件变动[/dim]\n"
        f"  {watch_tag}  |  间隔: {args.interval}s",
        box=box.ROUNDED
    ))

    # 注册 Ctrl+C 信号处理器（watch 模式下优雅退出）
    signal.signal(signal.SIGINT, _handle_sigint)

    # 1. 解析分类体系
    if c["categories"] == "default":
        category_prompts = DEFAULT_CATEGORY_PROMPTS
    elif c["categories"] == "simple":
        category_prompts = PEOPLE_SCENERY_PROMPTS
    elif os.path.isfile(c["categories"]):
        with open(c["categories"], "r", encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, dict):
                category_prompts = {k: (v if isinstance(v, list) else [v]) for k, v in data.items()}
            else:
                raise ValueError("JSON 配置文件格式应为字典")
    else:
        # 逗号分隔的自定义分类名
        cats = [x.strip() for x in c["categories"].split(",") if x.strip()]
        category_prompts = {}
        for cat in cats:
            category_prompts[cat] = [f"一张{cat}的高清照片", f"{cat}的特写照片",
                                     f"主体为{cat}的图像", f"美丽的{cat}", f"{cat}画面", cat]

    # 初始化模型（仅加载一次，watch 模式下跨轮次复用）
    classifier = FastImageClassifier(
        model_name=c["model"],
        device=c["device"],
        use_fp16=True,
    )
    classifier.setup_categories(category_prompts)

    face_manager: Optional[FaceClusterManager] = None
    if c["face_cluster"] and FACENET_AVAILABLE:
        face_manager = FaceClusterManager(
            device=c["device"],
            distance_threshold=c["face_threshold"],
        )

    pass_num = 0
    dir_count = [0]
    processed_image_paths: set = set()  # 本轮实际已分类的图片路径

    def on_dir_visited(count: int):
        dir_count[0] = count

    # ─── 主处理循环（watch 模式下重复执行）──────────────────────
    while True:
        pass_num += 1
        _interrupted = False  # 每轮开始前重置中断标志
        dir_count[0] = 0
        processed_image_paths = set()

        # 1. 扫描新图片
        scan_start = time.time()
        script_dir = Path(__file__).resolve().parent
        processed_paths = load_processed_state(script_dir)
        console.print(f"[dim]正在扫描图片文件: {input_path}...[/dim]")

        console.print(f"[dim]正在扫描目录树: {input_path}...[/dim]")
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            "•",
            TimeElapsedColumn(),
            "• 已找到:",
            TaskProgressColumn(),
            console=console,
        ) as progress:
            scan_task = progress.add_task("[cyan]扫描图片文件...", total=None)

            def progress_callback(d_count: int, root: str):
                on_dir_visited(d_count)
                progress.update(scan_task,
                               description=f"[cyan]扫描图片文件[/cyan] 📂 {Path(root).relative_to(input_path)}")

            image_paths = scan_images(input_path, recursive=c["recursive"],
                                      skip_paths=processed_paths,
                                      progress_callback=progress_callback)
        total_images = len(image_paths)
        scan_elapsed = time.time() - scan_start

        if total_images == 0:
            if args.watch:
                console.print(f"[dim]第 {pass_num} 轮：未发现新图片，等待 {c['watch_interval']}s...[/dim]")
                time.sleep(c["watch_interval"])
                continue
            else:
                console.print(f"[bold yellow]提示:[/bold yellow] 该目录下没有新图片需要处理（已全部处理过或未找到图片）。")
                break

        skipped = len(processed_paths)
        cat_count = len(category_prompts)
        console.print(
            f"[bold green]✓ 扫描完成[/bold green] | 遍历 [cyan]{dir_count[0]}[/cyan] 个目录 | "
            f"发现 [bold cyan]{total_images}[/bold cyan] 张新图片 "
            f"（已跳过 [dim]{skipped}[/dim] 张已处理）"
            f" | 耗时 [yellow]{scan_elapsed:.2f}s[/yellow]"
        )
        console.print(f"[dim]   ↳ 分类体系: {cat_count} 个类别 | Batch Size: {c['batch_size']} | Workers: {c['workers']}[/dim]")

        # 2. 执行 CLIP 场景分类 (流式 CSV 写入，内存只保留摘要统计)
        dataset = FastImageDataset(image_paths, transform=classifier.preprocess)
        loader = DataLoader(
            dataset,
            batch_size=c["batch_size"],
            shuffle=False,
            num_workers=min(c["workers"], os.cpu_count() or 4),
            collate_fn=safe_collate_fn,
            pin_memory=(classifier.device == "cuda"),
            prefetch_factor=max(1, c["batch_size"] // max(1, c["workers"])),
            persistent_workers=(c["workers"] > 0),
        )

        category_counter: Dict[str, int] = {}
        failed_count = 0

        # 输出文件使用固定文件名（增量写入，不覆盖）
        base_out = script_dir / "classification_report"

        # CSV 增量追加（已有文件则续写，否则新建）
        csv_writer = StreamingCSVWriter(base_out.with_suffix(".csv"), append=True)

        # all_records 仅用于 JSON/HTML 导出（如需）
        all_records: List[Dict] = []

        start_time = time.time()

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            MofNCompleteColumn(),
            "•",
            TimeElapsedColumn(),
            "• 剩余:",
            TimeRemainingColumn(),
            console=console,
        ) as progress:
            task1 = progress.add_task(
                f"[cyan]{'轮次 ' + str(pass_num) + ': ' if args.watch else ''}Step 1/2: 批量识别场景类别...",
                total=total_images)

            for tensors, paths, sizes, widths, heights, errors, failed_batch in loader:
                if _interrupted:
                    break
                for f_item in failed_batch:
                    f_path = f_item[1]
                    rel_path = _safe_relpath(f_path, script_dir)
                    row = {
                        "文件名": Path(f_path).name,
                        "主要分类": "读取失败",
                        "最高置信度": "0%",
                        "包含具体人物": "",
                        "Top2分类": "", "Top2置信度": "",
                        "Top3分类": "", "Top3置信度": "",
                        "所有候选标签": "",
                        "相对路径": rel_path,
                        "绝对路径": f_path,
                        "文件大小(KB)": f_item[2],
                        "分辨率": "未知",
                        "状态": f"Error: {f_item[5]}",
                    }
                    csv_writer.write_row(row)
                    all_records.append({
                        **row,
                        "confidence": 0.0,
                        "predictions": [],
                        "persons_present": [],
                    })
                    processed_image_paths.add(str(Path(f_path).resolve()))
                    failed_count += 1
                    progress.advance(task1, 1)

                if tensors is None or len(tensors) == 0:
                    continue

                batch_predictions = classifier.classify_batch(
                    tensors,
                    top_k=c["top_k"],
                    threshold=c["threshold"],
                )

                for i, res in enumerate(batch_predictions):
                    img_p = paths[i]
                    processed_image_paths.add(str(Path(img_p).resolve()))
                    rel_p = _safe_relpath(img_p, script_dir)
                    primary_cat = res["primary_category"]
                    category_counter[primary_cat] = category_counter.get(primary_cat, 0) + 1
                    preds = res.get("predictions", [])

                    row = {
                        "文件名": Path(img_p).name,
                        "主要分类": primary_cat,
                        "最高置信度": f"{res['confidence'] * 100:.1f}%",
                        "包含具体人物": "",
                        "Top2分类": preds[1]["category"] if len(preds) > 1 else "",
                        "Top2置信度": f"{preds[1]['confidence'] * 100:.1f}%" if len(preds) > 1 else "",
                        "Top3分类": preds[2]["category"] if len(preds) > 2 else "",
                        "Top3置信度": f"{preds[2]['confidence'] * 100:.1f}%" if len(preds) > 2 else "",
                        "所有候选标签": "; ".join([f"{p['category']}({p['confidence']*100:.0f}%)" for p in preds]),
                        "相对路径": rel_p,
                        "绝对路径": img_p,
                        "文件大小(KB)": sizes[i],
                        "分辨率": f"{widths[i]}x{heights[i]}" if widths[i] > 0 else "未知",
                        "状态": "Success",
                    }
                    csv_writer.write_row(row)

                    all_records.append({
                        "filename": Path(img_p).name,
                        "relative_path": rel_p,
                        "absolute_path": img_p,
                        "primary_category": primary_cat,
                        "raw_top1_category": res["raw_top1_category"],
                        "confidence": res["confidence"],
                        "predictions": preds,
                        "persons_present": [],
                        "file_size_kb": sizes[i],
                        "width": widths[i],
                        "height": heights[i],
                        "status": "Success",
                    })

                progress.advance(task1, len(paths))

        csv_writer.close()

        if _interrupted:
            console.print("[yellow]轮次被中断，跳过人脸检测...[/yellow]")
            # 只保存实际已分类的图片（非全部扫描到的）
            all_processed = processed_paths | processed_image_paths
            save_processed_state(script_dir, all_processed)
            break

        # 3. 执行人脸检测与聚类 (Step 2)
        person_manifest: Dict[str, Dict] = {}
        photo_to_persons: Dict[str, List[str]] = defaultdict(list)

        if face_manager is not None:
            # 利用 Step 1 场景分类结果过滤：跳过确定无人的类别，大幅减少 MTCNN 调用量
            configured_skip = c.get("face_skip_categories", [])
            if configured_skip:
                # 用户显式配置了跳过列表，直接使用
                skip_cats = set(configured_skip)
            else:
                # 自动推断：从当前分类体系中排除含人物语义的类别，其余均视为无人场景
                person_keywords = {"人", "男", "女", "合影", "自拍", "肖像", "portrait", "people", "person", "selfie", "group"}
                skip_cats = set()
                for cat_name in category_prompts.keys():
                    if not any(kw in cat_name for kw in person_keywords):
                        skip_cats.add(cat_name)
                if skip_cats:
                    console.print(f"[dim]  ↳ 自动检测无人场景类别: {', '.join(sorted(skip_cats))}[/dim]")
            path_to_cat: Dict[str, str] = {}
            for rec in all_records:
                abs_p = rec.get("absolute_path", "")
                if abs_p:
                    path_to_cat[abs_p] = rec.get("raw_top1_category", rec.get("primary_category", ""))

            face_eligible_paths = []
            face_skipped_count = 0
            for p in image_paths:
                abs_p = str(p.resolve())
                cat = path_to_cat.get(abs_p, "")
                if cat in skip_cats:
                    face_skipped_count += 1
                else:
                    face_eligible_paths.append(p)

            if face_skipped_count > 0:
                console.print(
                    f"[dim]  ↳ 场景过滤: 跳过 [cyan]{face_skipped_count}[/cyan] 张无人场景图片 "
                    f"({', '.join(sorted(skip_cats))})，"
                    f"仅对 [bold cyan]{len(face_eligible_paths)}[/bold cyan] 张可能含人的图片执行人脸检测[/dim]"
                )

            face_worker_count = min(c["workers"], os.cpu_count() or 4)
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                TaskProgressColumn(),
                MofNCompleteColumn(),
                "•",
                TimeElapsedColumn(),
                console=console,
            ) as progress:
                task2 = progress.add_task("[magenta]Step 2/2: 人物长相检测与特征提取...", total=len(face_eligible_paths))

                with ThreadPoolExecutor(max_workers=face_worker_count) as executor:
                    futures = {
                        executor.submit(face_manager.extract_faces_from_image, str(p)): p
                        for p in face_eligible_paths
                    }

                    detected = []
                    face_count = 0
                    for future in futures:
                        if _interrupted:
                            future.cancel()
                            break
                        faces = future.result()
                        detected.extend(faces)
                        face_count += len(faces)
                        progress.advance(task2, 1)
                        progress.update(task2, description=f"[magenta]人物长相检测中... (已检测 {face_count} 张人脸)")

            # 聚类仅用当前轮次的 faces（跨轮次累积会导致 O(n²) OOM）
            if detected:
                person_manifest, photo_to_persons = face_manager.cluster_faces(detected)
                # 将人物识别结果回填到综合记录中
                for rec in all_records:
                    abs_p = rec.get("absolute_path") or rec.get("绝对路径", "")
                    if abs_p and abs_p in photo_to_persons:
                        rec["persons_present"] = photo_to_persons[abs_p]

        # 4. 生成报表
        elapsed = time.time() - start_time
        fps = total_images / max(elapsed, 0.001)

        console.print()
        table = Table(title="📊 综合场景分类统计", box=box.ROUNDED)
        table.add_column("场景类别", style="cyan", justify="left")
        table.add_column("图片数量", style="magenta", justify="right")
        table.add_column("占比", style="green", justify="right")

        for cat, count in sorted(category_counter.items(), key=lambda x: x[1], reverse=True):
            ratio = f"{(count / max(total_images, 1)) * 100:.1f}%"
            table.add_row(cat, str(count), ratio)

        console.print(table)

        if person_manifest:
            p_table = Table(title="👥 独立人物聚类统计 (Top 10)", box=box.ROUNDED)
            p_table.add_column("人物编号", style="yellow", justify="left")
            p_table.add_column("出现照片数量", style="cyan", justify="right")
            p_table.add_column("代表照片", style="dim", justify="left")

            for pid, pdata in list(person_manifest.items())[:10]:
                p_table.add_row(pid, str(pdata["photo_count"]), Path(pdata["representative_photo"]).name)
            console.print(p_table)

        console.print(f"[bold green]✨ 完成![/bold green] 共处理 [bold]{total_images}[/bold] 张图片 | 总耗时: [bold yellow]{elapsed:.2f}s[/bold yellow] | 吞吐速度: [bold cyan]{fps:.1f} 张/秒 (FPS)[/bold cyan]")

        stats = {
            "total_scanned": total_images,
            "total_success": total_images - failed_count,
            "total_failed": failed_count,
            "elapsed_seconds": round(elapsed, 2),
            "fps": round(fps, 1),
            "input_directory": str(input_path),
            "categories_used": list(category_prompts.keys()),
            "category_distribution": category_counter,
            "unique_persons_found": len(person_manifest)
        }

        total_records = _generate_reports(all_records, stats, base_out,
                                          person_manifest, photo_to_persons, c["output_format"])

        # 保存处理状态（仅实际已分类的图片）
        all_processed = processed_paths | processed_image_paths
        save_processed_state(script_dir, all_processed)
        console.print(f"[dim]已处理记录已保存 ([cyan]{len(image_paths)}[/cyan] 张新图，共 [cyan]{len(all_processed)}[/cyan] 张累计，报表 {total_records} 条)[/dim]")

        # 系统资源摘要
        console.print()
        if HAS_PSUTIL:
            mem = psutil.virtual_memory()
            console.print(f"[dim]💻 系统内存: {mem.percent}% 已用 ({mem.used // (1024**2)} MB / {mem.total // (1024**2)} MB)[/dim]")
        if torch.cuda.is_available():
            try:
                alloc = torch.cuda.memory_allocated() / (1024**2)
                console.print(f"[dim]🎮 CUDA 显存: {alloc:.0f} MB[/dim]")
            except Exception:
                pass
        elif torch.backends.mps.is_available():
            try:
                mem_mb = torch.mps.get_memory_info()[0] / (1024**2)
                console.print(f"[dim]🍎 MPS 内存: {mem_mb:.0f} MB 当前使用[/dim]")
            except Exception:
                pass

        # 最终总结
        failed_pct = (failed_count / max(total_images, 1)) * 100
        unique_face_photos = len(set(p for p_list in photo_to_persons.values() for p in p_list))
        face_pct = (unique_face_photos / max(total_images - failed_count, 1)) * 100 if total_images > failed_count else 0
        status_icon = "✅" if failed_pct < 5 else ("⚠️" if failed_pct < 20 else "❌")

        console.print()
        console.print(Panel(
            f"{status_icon} [bold green]处理完成[/bold green]\n\n"
            f"  图片总数: [bold cyan]{total_images}[/bold cyan] | 成功: [green]{total_images - failed_count}[/green] | 失败: [red]{failed_count}[/red] ({failed_pct:.1f}%)\n"
            f"  含人脸照片: [bold cyan]{unique_face_photos}[/bold cyan] 张 ({face_pct:.1f}%)\n"
            + (f"  识别独立人物: [bold cyan]{len(person_manifest)}[/bold cyan] 人\n" if person_manifest else "") +
            f"  总耗时: [bold yellow]{elapsed:.2f}s[/bold yellow] | 速度: [bold cyan]{fps:.1f} 张/秒[/bold cyan]",
            title=f"[bold]{'第 ' + str(pass_num) + ' 轮 ' if args.watch else ''}最终报告[/bold]",
            box=box.ROUNDED,
        ))

        # watch 模式：等待后继续下一轮
        if args.watch:
            interval = c["watch_interval"]
            console.print(f"[dim]⏰ 下次扫描在 {interval}s 后（Ctrl+C 退出）...[/dim]")
            try:
                time.sleep(interval)
            except KeyboardInterrupt:
                break
        else:
            break  # 非 watch 模式，单次执行后退出


if __name__ == "__main__":
    main()
