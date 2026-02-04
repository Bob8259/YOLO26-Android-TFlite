from ultralytics import YOLO

# 1. 加载原始 PyTorch 模型
model = YOLO('yolo26n.pt')

# 2. 导出为 TFLite 格式
# int8=True: 启用整型量化（安卓端运行最快）
# data='coco.yaml': 量化时需要一小部分数据来校准精度
model.export(format='tflite', int8=True)