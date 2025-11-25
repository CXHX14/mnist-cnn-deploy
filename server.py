import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
import base64
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from scipy import ndimage
import io

# --- 1. 定义模型 ---
class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, 1)
        self.conv2 = nn.Conv2d(32, 64, 3, 1)
        
        # 修改点：将池化层定义为对象，以便挂载 Hook
        self.pool1 = nn.MaxPool2d(2)
        
        self.dropout1 = nn.Dropout(0.25)
        self.dropout2 = nn.Dropout(0.5)
        self.fc1 = nn.Linear(9216, 128)
        self.fc2 = nn.Linear(128, 10)
        
        self.features = {}

    def forward(self, x):
        x = self.conv1(x)
        x = F.relu(x)
        x = self.conv2(x)
        x = F.relu(x)
        
        # 使用定义好的池化层对象
        x = self.pool1(x)
        
        x = self.dropout1(x)
        x = torch.flatten(x, 1)
        x = self.fc1(x)
        x = F.relu(x)
        x = self.dropout2(x)
        x = self.fc2(x)
        output = F.log_softmax(x, dim=1)
        return output

# --- 2. 初始化 API ---
app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

device = torch.device("cpu")
model = Net().to(device)

# --- 3. Hook 逻辑 ---
def get_activation(name):
    def hook(layer, input, output):
        model.features[name] = output.detach()
    return hook

# 注册所有关键层的 Hook
model.conv1.register_forward_hook(get_activation('conv1'))
model.conv2.register_forward_hook(get_activation('conv2'))
model.pool1.register_forward_hook(get_activation('pool')) # 新增
model.fc1.register_forward_hook(get_activation('fc1'))    # 新增

# 加载模型
try:
    model.load_state_dict(torch.load("mnist_cnn_optimized.pth", map_location=device))
    model.eval()
    print("✅ 模型加载成功")
except:
    print("❌ 错误：找不到 mnist_cnn_optimized.pth")

class ImageData(BaseModel):
    image: str

# --- 4. 辅助工具：Tensor 转 Base64 ---
def tensor_to_base64(tensor_img, resize_scale=4):
    if isinstance(tensor_img, torch.Tensor):
        img_np = tensor_img.cpu().numpy()
    else:
        img_np = tensor_img

    img_min, img_max = img_np.min(), img_np.max()
    if img_max - img_min > 0:
        img_norm = (img_np - img_min) / (img_max - img_min) * 255
    else:
        img_norm = img_np * 0 

    img_uint8 = img_norm.astype(np.uint8)
    
    # 最近邻插值放大，保持像素感
    if resize_scale > 1:
        img_resized = cv2.resize(img_uint8, (0, 0), fx=resize_scale, fy=resize_scale, interpolation=cv2.INTER_NEAREST)
    else:
        img_resized = img_uint8
        
    _, buffer = cv2.imencode('.png', img_resized)
    return base64.b64encode(buffer).decode('utf-8')

# --- 5. 预处理函数 (保持不变) ---
def preprocess_base64(base64_str):
    if "," in base64_str:
        base64_str = base64_str.split(",")[1]
    decoded_data = base64.b64decode(base64_str)
    np_data = np.frombuffer(decoded_data, np.uint8)
    img = cv2.imdecode(np_data, cv2.IMREAD_UNCHANGED)
    
    if len(img.shape) == 3 and img.shape[2] == 4:
        gray = cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
    elif len(img.shape) == 3 and img.shape[2] == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img

    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    coords = cv2.findNonZero(thresh)
    if coords is None: return None, None
        
    x, y, w, h = cv2.boundingRect(coords)
    digit_roi = thresh[y:y+h, x:x+w]
    target_size = 20
    h_roi, w_roi = digit_roi.shape
    scale = target_size / max(h_roi, w_roi)
    new_w, new_h = int(w_roi * scale), int(h_roi * scale)
    resized_roi = cv2.resize(digit_roi, (new_w, new_h), interpolation=cv2.INTER_AREA)
    final_img = np.zeros((28, 28), dtype=np.uint8)
    start_x = (28 - new_w) // 2
    start_y = (28 - new_h) // 2
    final_img[start_y:start_y+new_h, start_x:start_x+new_w] = resized_roi

    try:
        cy, cx = ndimage.center_of_mass(final_img)
        shift_x = 14 - cx
        shift_y = 14 - cy
        M = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
        final_img = cv2.warpAffine(final_img, M, (28, 28))
    except:
        pass

    tensor_img = final_img / 255.0
    tensor_img = (tensor_img - 0.1307) / 0.3081
    tensor_img = torch.FloatTensor(tensor_img).unsqueeze(0).unsqueeze(0)
    return tensor_img, final_img

# --- 6. API 路由 ---
@app.post("/predict")
async def predict_digit(data: ImageData):
    model.features = {} 
    input_tensor, processed_img_np = preprocess_base64(data.image)
    if input_tensor is None: return {"error": "Empty image"}
    
    with torch.no_grad():
        output = model(input_tensor)
        probs = torch.exp(output).numpy()[0].tolist()
        prediction = int(np.argmax(probs))
    
    # === 准备可视化数据 ===
    visuals = {}

    # 1. Input
    visuals["input"] = tensor_to_base64(processed_img_np)
    
    # 2. Conv1 Maps
    if 'conv1' in model.features:
        feats = model.features['conv1'].squeeze(0)
        visuals["conv1"] = [tensor_to_base64(f) for f in feats]
            
    # 3. Conv2 Maps
    if 'conv2' in model.features:
        feats = model.features['conv2'].squeeze(0)
        # 限制数量防止前端卡顿，但为了完整性我们这次发全部64个
        visuals["conv2"] = [tensor_to_base64(f) for f in feats]

    # 4. Pooling Maps (新增)
    if 'pool' in model.features:
        feats = model.features['pool'].squeeze(0)
        # Pooling 后图片变小(12x12)，我们放大倍数大一点(6倍)让它看起来清楚
        visuals["pool"] = [tensor_to_base64(f, resize_scale=6) for f in feats]

    # 5. FC1 Vector (新增)
    if 'fc1' in model.features:
        # FC1 输出是 [1, 128]
        fc_vector = model.features['fc1'].squeeze(0) # shape: [128]
        # 为了可视化好看，我们将 1D 向量 reshape 成 8x16 的矩阵
        # 这样就像一个“数字指纹”
        fc_grid = fc_vector.reshape(8, 16)
        # 放大10倍显示
        visuals["fc1"] = tensor_to_base64(fc_grid, resize_scale=10)

    return {
        "prediction": prediction,
        "confidence": probs[prediction],
        "probabilities": probs,
        "visuals": visuals
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)