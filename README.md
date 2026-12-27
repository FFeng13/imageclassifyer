# ⚡ 批量图片识别分类器

基于 **Chinese-CLIP (ViT-B-16)** 与 **Apple Silicon (MPS GPU)** 的图片批量识别工具。拖入文件夹即可，无需记任何参数。

---

## 🚀 快速开始

### 使用方式

**把图片文件夹拖到 `classify.sh` 上，或者在终端运行：**

```bash
./classify.sh /path/to/your/photos
```

所有参数都已写在 `imageclassifyer.py` 顶部的 `CONFIG` 字典里，需要改的时候直接编辑那个字典。

---

## 📋 输出清单

处理完成后，脚本所在目录下会生成以下文件：

| 文件 | 说明 |
|------|------|
| `classification_report.csv` | **主力文件** — 每张图一行，含分类、置信度、分辨率、文件大小、人物关联 |
| `classification_report.json` | 同上，结构化 JSON |
| `classification_report.html` | **交互式 HTML 画廊**（按类别筛选、搜索文件名/人物 ID，双击打开） |
| `classification_report_person_summary.csv` | 人物维度汇总（Person_001 出现几张照片、代表头像） |
| `classification_report_photo_person_mapping.csv` | 每张照片中出现的人物 |
| `classification_report_person_manifest.json` | 完整结构化人物数据 |
| `classification_report_person_gallery.html` | **Apple Photos 风格人物相册**（双击人物名称可改名，一键导出映射表） |
| `.classification_state.json` | 增量处理状态（已处理图片路径记录，下次自动跳过） |


### 隐私提醒

生成的 CSV、JSON 和 HTML 报告可能包含照片文件名、人物关联、本机文件路径；人物画廊还会嵌入人脸缩略图。请在分享或上传前逐项检查并清理这些报告，尤其是人脸图像和绝对路径。

### CSV 字段说明

```
文件名 | 主要分类 | 最高置信度 | 包含具体人物 | Top2分类 | Top2置信度 |
Top3分类 | Top3置信度 | 所有候选标签 | 相对路径 | 绝对路径 | 文件大小(KB) | 分辨率 | 状态
```

---

## 🔄 增量处理

脚本会自动记住已经处理过的图片，下次运行同一目录时**只处理新增的图片**，不会重复处理。

- 状态记录在 `.classification_state.json` 中
- CSV 会自动增量追加，不会覆盖已有内容
- JSON / HTML / 人物清单会在每次运行后重新生成全量版本
- **想清空重跑**：删除 `.classification_state.json` 即可

---

## ⚙️ 自定义设置

所有参数集中在 `imageclassifyer.py` 开头的 `CONFIG` 字典中：

```python
CONFIG = {
    "categories": "default",        # 分类系统
    "batch_size": 256,              # 每次处理图片数 (MPS 推荐 256)
    "workers": 4,                   # 多线程读取 Worker 数
    "threshold": 0.20,              # 最低置信度阈值
    "top_k": 3,                     # 记录前 K 个预测标签
    "output_format": "all",         # 输出格式
    "recursive": True,              # 是否递归扫描子目录
    "device": "auto",               # 计算设备
    "model": "ViT-B-16",            # 模型规格
    "face_cluster": True,           # 是否开启人脸聚类
    "face_threshold": 0.40,         # 人脸聚类阈值
}
```

### 分类系统选项

| 值 | 说明 |
|----|------|
| `"default"` | 11 大类（女生、男生、多人合影、自然风景、城市建筑、美食饮品、宠物动物、植物花卉、动漫插画、文档截图、车辆交通） |
| `"simple"` | 3 大类（人物、风景、其他） |
| `"男生,女生,风景,美食"` | 逗号分隔的自定义分类名 |
| `"./my_categories.json"` | JSON 配置文件路径 |

### JSON 配置文件格式

```json
{
  "女生": ["一张年轻女生的单人照片", "女性肖像特写"],
  "男生": ["一张年轻男生的单人照片", "男性肖像特写"],
  "风景": ["美丽的自然风光", "高山森林河流湖泊"]
}
```

---

## 🛠️ 首次运行

```bash
# 1. 安装依赖（仅首次）
uv venv --python 3.12 .venv && uv pip install -r requirements.txt

# 2. 运行
./classify.sh /path/to/photos
```

首次运行会自动下载 Chinese-CLIP 模型（约 753MB，缓存到 `~/.cache/chinese_clip/`）。

---

## 💻 硬件要求

- **推荐**: Apple Silicon Mac（MPS GPU 加速，150-300+ 张/秒）
- **支持**: CUDA 显卡 / CPU（仅降速）
- 人脸检测模块的 MTCNN 始终在 CPU 上运行（MPS 有已知兼容问题）

---

## 📊 输出示例

```
      📊 分类统计结果汇总
╭──────────┬──────────┬───────╮
│ 分类类别 │ 图片数量 │  占比 │
├──────────┼──────────┼───────┤
│ 自然风景 │      420 │ 42.0% │
│ 女生     │      280 │ 28.0% │
│ 男生     │      150 │ 15.0% │
│ 美食饮品 │      100 │ 10.0% │
│ 宠物动物 │       50 │  5.0% │
╰──────────┴──────────┴───────╯
✨ 完成! 共处理 1000 张图片 | 耗时: 3.82s | 吞吐速度: 261.8 张/秒 (FPS)
```
