from ultralytics import YOLO

# 1. 加载 YOLOv26 预训练模型
# 'yolo26n.pt' 是纳米版模型，适合极速推理
model = YOLO('yolo26n.pt')

# 2. 对图片 'car.png' 进行检测
# 首次运行会自动从 Ultralytics 服务器下载模型权重文件
results = model('car.png')

# 3. 处理检测结果
for result in results:
    result.show()               # 在屏幕上显示检测后的图片
    result.save(filename='result.jpg')  # 将结果保存到本地
    
    # 打印检测到的类别和坐标
    for box in result.boxes:
        print(f"类别 ID: {box.cls}, 置信度: {box.conf}, 坐标: {box.xyxy}")