智慧交通无人机道路坑洞裂缝检测数据集  6种路面损坏标注类别  轻度坑洞 无人机道路坑洞检测数据集及裂缝检测数据集
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/1dc5bc0ecfd24be297800b3723611f61.png)
# 道路损伤分类检测数据集
| 项目 | 内容 |
| :--- | :--- |
| 数据集名称 | Klasifikasi kerusakan jalan（道路损伤分类） |
| 任务类型 | 目标检测（Object Detection） |
| 图片数量 | 641 张 |
| 类别数量 | 6 类 |
| 类别名称 | LKR、LKS、LKT、RB、RKB、RM |
| 数据集格式 | 计算机视觉标注数据集 |


[在这里插入图片描述](https://i-blog.csdnimg.cn/direct/d6aead44b1584fa48e2fc83708ce9ec9.png)


核心含义及对应常见损坏类型如下表所示：
| 类别代码 | 全称推测（印尼语/中文） | 核心含义 | 常见损坏形态 |
| :--- | :--- | :--- | :--- |
| LKR | **Lubang Kerusakan Ringan** /损坏 | 路面表层局部轻度破损、小坑洼，深度与面积较小 | 浅小坑洞、表层剥落、轻微麻面 |
| LKS | **Lubang Kerusakan Sedang** / 中度坑洞损坏 | 坑洞深度和面积中等，已影响行车平稳性 | 中等大小坑洞、局部基层轻微受损 |
| LKT | **Lubang Kerusakan Tinggi** / 重度坑洞损坏 | 坑洞较深、面积较大，可能伤及路面基层 | 深大坑洞、基层松散、坑壁坍塌 |
| RB | **Retak Belah** / 龟裂（网裂） | 路面出现相互交错的网状裂缝 | 龟裂、网裂，多由基层强度不足导致 |
| RKB | **Retak Keretakan Besar** / 大型裂缝 | 宽度、长度较大的裂缝，含纵向、横向主裂缝 | 宽长裂缝、贯穿性裂缝，可能伴随沉陷 |
| RM | **Retak Melintang/Memanjang** / 横向/纵向裂缝 | 单一方向的线性裂缝，含横向或纵向裂缝 | 横向裂缝（多因温度变化）、纵向裂缝（多因荷载或施工问题） |

---
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/761087687ba14651a4c198c24acd6627.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/5f880a1e59e2438fb682de49385d3ee1.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/2b9133fe8b3c4207b90aa2a1e71da7ce.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/8e56c56be4224ddaae7e99e8c04c0e16.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/31e8afe3c5f141e48be25c5ac1c01911.png)
 **道路损伤分类检测数据集（Klasifikasi kerusakan jalan）** 的完整 YOLO 训练方案，包含 **数据集说明、配置文件、训练代码**，可直接运行。

---

## ✅ 一、数据集说明

| 项目 | 内容 |
|------|------|
| **数据集名称** | Klasifikasi kerusakan jalan（道路损伤分类） |
| **任务类型** | 目标检测（Object Detection） |
| **图像数量** | 641 张 |
| **类别数量** | 6 类 |
| **类别含义**（常见解释） |  
- `LKR`：Longitudinal Crack Right（右侧纵向裂缝）  
- `LKS`：Longitudinal Crack Left（左侧纵向裂缝）  
- `LKT`：Transverse Crack（横向裂缝）  
- `RB`：Rutting（车辙）  
- `RKB`：Alligator Crack / Block Crack（龟裂/块状裂缝）  
- `RM`：Pothole / Road Marking Damage（坑洼 / 道路标线损坏）  

> 💡 注：具体语义可能因数据来源略有差异，建议结合标注可视化确认。

---

## ✅ 二、目录结构

```bash
RoadDamageDetection/
├── datasets/
│   ├── images/
│   │   ├── train/
│   │   └── val/
│   └── labels/
│       ├── train/
│       └── val/
├── data.yaml          # 数据集配置
├── train.py           # 训练脚本
└── requirements.txt
```

---

## ✅ 三、`data.yaml` 配置文件

```yaml
# data.yaml
path: ./datasets
train: images/train
val: images/val

nc: 6
names: ['LKR', 'LKS', 'LKT', 'RB', 'RKB', 'RM']
```

> ✅ 要求：
> - 图像格式为 `.jpg` 或 `.png`
> - 标注文件为 YOLO 格式（每行：`class_id x_center y_center width height`，归一化到 [0,1]）
> - 文件名一一对应（如 `001.jpg` ↔ `001.txt`）

---

## ✅ 四、训练代码 `train.py`

```python
# train.py
from ultralytics import YOLO
import argparse

def main(
    model_name='yolov8s.pt',
    epochs=100,
    imgsz=640,
    batch=16,
    name='road_damage_yolo'
):
    """
    训练道路损伤检测模型
    """
    model = YOLO(model_name)

    results = model.train(
        data='data.yaml',
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        name=name,
        cache=False,         # 小数据集可设为 False
        device=0,            # GPU ID，可设为 'cpu'
        workers=4,
        patience=20,
        save=True,
        exist_ok=False,
        # 增强策略（适合道路场景）
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=5.0,
        translate=0.1,
        scale=0.3,
        mosaic=0.5,          # 降低 mosaic 比例，避免小目标丢失
        flipud=0.0,
        fliplr=0.5
    )

    print(f"✅ 训练完成！最佳模型保存在: runs/detect/{name}/weights/best.pt")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='yolov8s.pt')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--name', type=str, default='road_damage_exp')
    args = parser.parse_args()

    main(
        model_name=args.model,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        name=args.name
    )
```

---

## ✅ 五、依赖安装

```txt
# requirements.txt
ultralytics>=8.3.0
opencv-python
numpy
torch>=2.0.0
```

安装命令：

```bash
pip install -r requirements.txt
```

---

## ✅ 六、启动训练

```bash
# 推荐使用 YOLOv8s（平衡速度与精度）
python train.py --model yolov8s.pt --epochs 100 --batch 16 --name road_yolo8s

# 若显存有限，可改用 yolov8n + 小 batch
python train.py --model yolov8n.pt --epochs 150 --batch 8 --imgsz 640 --name road_yolo8n
```

---

## ✅ 七、推理与验证

```python
from ultralytics import YOLO

# 加载训练好的模型
model = YOLO('runs/detect/road_yolo8s/weights/best.pt')

# 单图检测
results = model('test_road.jpg')
results[0].show()  # 显示带框结果

# 批量验证
metrics = model.val(data='data.yaml')
print(metrics.box.map)  # mAP@0.5:0.95
```

---

## ✅ 八、注意事项

1. **数据划分建议**  
   - 641 张图像建议按 **8:2 划分**（约 513 train / 128 val）
   - 使用 `splitfolders` 工具自动划分：
     ```python
     import splitfolders
     splitfolders.ratio('original_dataset/', output='datasets/', seed=42, ratio=(0.8, 0.2))
     ```

2. **小目标处理**  
   - 道路裂缝常为细长小目标，可尝试：
     - `imgsz=1280`
     - 启用 `copy_paste` 数据增强（需 Ultralytics >=8.2）
     - 使用 `yolov8m` 或 `yolov8l` 提升召回率

3. **评估重点**  
   - 关注 `mAP@0.5`（定位准确性）和各类别 AP，尤其是 `RM`（坑洼）等安全关键类别

---


