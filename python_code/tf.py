import numpy as np
from PIL import Image, ImageDraw
import os

# 2026年新标准：优先使用 ai_edge_litert，如果没有则退回到 tensorflow
try:
    import ai_edge_litert.interpreter as litert
except ImportError:
    import tensorflow.lite as litert

# 1. 修正路径：使用你实际的模型路径
model_path = r"yolo26n_saved_model\yolo26n_int8.tflite"

if not os.path.exists(model_path):
    print(f"错误：找不到模型文件 '{model_path}'，请检查文件夹名和文件名是否正确！")
    exit()

# 初始化解释器
interpreter = litert.Interpreter(model_path=model_path)
interpreter.allocate_tensors()

# 获取输入输出详情
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()
_, height, width, _ = input_details[0]['shape']

# 2. 预处理图像
img = Image.open('car.png').convert('RGB')
original_size = img.size
img_resized = img.resize((width, height))
input_data = np.expand_dims(img_resized, axis=0)

# 处理 INT8 量化逻辑
if input_details[0]['dtype'] == np.int8:
    scale, zero_point = input_details[0]['quantization']
    input_data = (input_data / 255.0 / scale + zero_point).astype(np.int8)
else:
    input_data = input_data.astype(np.float32) / 255.0

# 3. 推理
interpreter.set_tensor(input_details[0]['index'], input_data)
interpreter.invoke()

# 4. 获取结果 [1, 300, 6]
output = interpreter.get_tensor(output_details[0]['index'])

# 5. 后处理与画框
draw = ImageDraw.Draw(img)
count = 0
for detection in output[0]:
    score = detection[4]
    if score > 0.25:
        count += 1
        x1, y1, x2, y2 = detection[:4]
        
        # 映射回原图尺寸
        left, top = x1 * original_size[0], y1 * original_size[1]
        right, bottom = x2 * original_size[0], y2 * original_size[1]
        
        draw.rectangle([left, top, right, bottom], outline="lime", width=3)
        print(f"检测到车辆: 置信度 {score:.2f}, 坐标: [{int(left)}, {int(top)}]")

if count == 0:
    print("未检测到任何物体，请检查模型输入或阈值。")
else:
    img.save("car_detected_final.png")
    img.show()
    print(f"检测完成，共发现 {count} 个目标。")