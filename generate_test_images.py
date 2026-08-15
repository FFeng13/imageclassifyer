#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate sample test images for verifying the classifier"""
import os
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

test_dir = Path("./test_images")
test_dir.mkdir(exist_ok=True)

# 1. 模拟自然风景 (蓝天草地日落)
img_landscape = Image.new("RGB", (600, 400), color=(135, 206, 235))
draw = ImageDraw.Draw(img_landscape)
draw.ellipse([450, 40, 550, 140], fill=(255, 215, 0)) # 太阳
draw.rectangle([0, 250, 600, 400], fill=(34, 139, 34)) # 绿色草地
draw.polygon([(100, 250), (250, 80), (400, 250)], fill=(105, 105, 105)) # 山峰
img_landscape.save(test_dir / "landscape_nature.jpg")

# 2. 模拟文档截图 (白底黑字)
img_doc = Image.new("RGB", (600, 800), color=(255, 255, 255))
draw = ImageDraw.Draw(img_doc)
for y in range(40, 760, 30):
    draw.line([(50, y), (550, y)], fill=(80, 80, 80), width=4)
draw.rectangle([50, 50, 550, 120], outline=(0, 0, 0), width=2)
img_doc.save(test_dir / "document_screenshot.png")

# 3. 模拟城市建筑 (黑夜高楼)
img_city = Image.new("RGB", (600, 400), color=(15, 23, 42))
draw = ImageDraw.Draw(img_city)
draw.rectangle([50, 100, 150, 400], fill=(70, 80, 95))
draw.rectangle([180, 60, 300, 400], fill=(50, 60, 75))
draw.rectangle([330, 140, 430, 400], fill=(65, 75, 90))
draw.rectangle([460, 80, 560, 400], fill=(55, 65, 80))
# 窗户黄色灯光
for bx, by in [(70, 120), (200, 80), (350, 160), (480, 100), (220, 150), (90, 200)]:
    draw.rectangle([bx, by, bx+20, by+20], fill=(255, 235, 100))
img_city.save(test_dir / "city_night_building.jpg")

# 4. 模拟美食 (披萨/餐点圆盘)
img_food = Image.new("RGB", (500, 500), color=(245, 235, 220))
draw = ImageDraw.Draw(img_food)
draw.ellipse([50, 50, 450, 450], fill=(220, 160, 80)) # 披萨底
draw.ellipse([80, 80, 420, 420], fill=(240, 100, 40)) # 蕃茄酱
for cx, cy in [(150, 160), (350, 180), (250, 250), (180, 340), (320, 330)]:
    draw.ellipse([cx-25, cy-25, cx+25, cy+25], fill=(160, 40, 30)) # 腊肠片
img_food.save(test_dir / "delicious_food.jpg")

print(f"Generated {len(list(test_dir.glob('*')))} sample test images in {test_dir}")
