import streamlit as st
from streamlit_drawable_canvas import st_canvas
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
import pandas as pd
from scipy import ndimage

# ==========================================
# 1. 模型定义 (带内置特征存储)
# ==========================================
class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, 1)
        self.conv2 = nn.Conv2d(32, 64, 3, 1)
        self.dropout1 = nn.Dropout(0.25)
        self.dropout2 = nn.Dropout(0.5)
        self.fc1 = nn.Linear(9216, 128)
        self.fc2 = nn.Linear(128, 10)
        
        # 特征存储容器
        self.features = {}

    def forward(self, x):
        x = self.conv1(x)
        x = F.relu(x)
        x = self.conv2(x)
        x = F.relu(x)
        x = F.max_pool2d(x, 2)
        x = self.dropout1(x)
        x = torch.flatten(x, 1)
        x = self.fc1(x)
        x = F.relu(x)
        x = self.dropout2(x)
        x = self.fc2(x)
        output = F.log_softmax(x, dim=1)
        return output

# ==========================================
# 2. 加载模型与 Hook
# ==========================================
@st.cache_resource
def load_model_with_hooks():
    device = torch.device("cpu")
    model = Net().to(device)
    try:
        model.load_state_dict(torch.load("mnist_cnn_optimized.pth", map_location=device))
        model.eval()
        
        # 注册 Hook：将中间层输出存入 model.features
        def hook_fn(name):
            def hook(layer, input, output):
                model.features[name] = output.detach()
            return hook

        model.conv1.register_forward_hook(hook_fn('conv1_output'))
        model.conv2.register_forward_hook(hook_fn('conv2_output'))
        
        return model
    except FileNotFoundError:
        return None

# ==========================================
# 3. 纯净版预处理 (无调试信息)
# ==========================================
def smart_preprocess(image_data):
    # 1. 转灰度
    gray = cv2.cvtColor(image_data, cv2.COLOR_RGBA2GRAY)
    
    # 2. 二值化
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # 3. 裁剪
    coords = cv2.findNonZero(thresh)
    if coords is None: return None
    x, y, w, h = cv2.boundingRect(coords)
    digit_roi = thresh[y:y+h, x:x+w]
    
    # 4. 缩放
    target_size = 20
    h_roi, w_roi = digit_roi.shape
    scale = target_size / max(h_roi, w_roi)
    new_w, new_h = int(w_roi * scale), int(h_roi * scale)
    resized_roi = cv2.resize(digit_roi, (new_w, new_h), interpolation=cv2.INTER_AREA)
    
    # 5. 填充
    final_img = np.zeros((28, 28), dtype=np.uint8)
    start_x = (28 - new_w) // 2
    start_y = (28 - new_h) // 2
    final_img[start_y:start_y+new_h, start_x:start_x+new_w] = resized_roi

    # 6. 质心对齐
    cy, cx = ndimage.center_of_mass(final_img)
    shift_x = 14 - cx
    shift_y = 14 - cy
    M = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
    final_img = cv2.warpAffine(final_img, M, (28, 28))

    # 7. 转 Tensor
    tensor_img = final_img / 255.0
    tensor_img = (tensor_img - 0.1307) / 0.3081
    tensor_img = torch.FloatTensor(tensor_img).unsqueeze(0).unsqueeze(0)
    
    return tensor_img

def visualize_feature_maps(layer_name, tensor_data):
    features = tensor_data.squeeze(0)
    num_channels = features.shape[0]
    st.markdown(f"**{layer_name}** ({num_channels} 个特征图)")
    
    # 归一化用于显示
    f_min, f_max = features.min(), features.max()
    features_norm = (features - f_min) / (f_max - f_min + 1e-5)
    
    cols_per_row = 8
    rows = (num_channels + cols_per_row - 1) // cols_per_row
    for r in range(rows):
        cols = st.columns(cols_per_row)
        for c in range(cols_per_row):
            idx = r * cols_per_row + c
            if idx < num_channels:
                img_np = features_norm[idx].cpu().numpy()
                cols[c].image(img_np, use_container_width=True, clamp=True, channels='GRAY')

# ==========================================
# 4. 界面逻辑
# ==========================================
st.set_page_config(page_title="CNN 特征透视", page_icon="🧠", layout="wide")
st.title("🧠 神经网络内部透视：特征图可视化")

col_draw, col_result = st.columns([1, 1.8])
model = load_model_with_hooks()

with col_draw:
    st.markdown("### 1. 绘图区")
    canvas_result = st_canvas(
        fill_color="rgba(0, 0, 0, 1)",
        stroke_width=18,
        stroke_color="#FFFFFF",
        background_color="#000000",
        height=300,
        width=300,
        drawing_mode="freedraw",
        key="canvas",
    )
    st.caption("画一个数字，查看右侧 CNN 如何拆解它。")

with col_result:
    if model is None:
        st.error("❌ 模型文件未找到，请先运行 train.py")
    
    elif canvas_result.image_data is not None and np.sum(canvas_result.image_data) > 0:
        
        # 清理旧特征
        model.features.clear()
        
        # 预处理
        input_tensor = smart_preprocess(canvas_result.image_data.astype('uint8'))
        
        if input_tensor is not None:
            # 推理
            with torch.no_grad():
                output = model(input_tensor)
                probs = torch.exp(output).numpy()[0]
                prediction = np.argmax(probs)
                confidence = probs[prediction]

            st.metric(label="AI 预测结果", value=str(prediction), delta=f"置信度: {confidence*100:.1f}%")
            st.divider()

            # === 只保留核心 Tab ===
            tab1, tab2, tab3 = st.tabs(["🧊 特征图 (CNN内部)", "📊 概率分布", "⚙️ 参数信息"])

            with tab1:
                st.info("💡 下方显示的是 CNN 卷积层提取出的特征。每一张小图都代表网络“关注”到的某种特定形状（如横线、圆弧）。")
                
                if 'conv1_output' in model.features:
                    visualize_feature_maps('第一层卷积 (Conv1) - 提取边缘', model.features['conv1_output'])
                    st.divider()
                
                if 'conv2_output' in model.features:
                    visualize_feature_maps('第二层卷积 (Conv2) - 组合形状', model.features['conv2_output'])

            with tab2:
                st.markdown("#### 预测概率")
                df_probs = pd.DataFrame({"数字": [str(i) for i in range(10)], "概率": probs})
                st.bar_chart(df_probs.set_index("数字"))

            with tab3:
                st.markdown("#### 调试参数")
                st.code(f"Input Shape: {input_tensor.shape}")
                st.write("Captured Features:", list(model.features.keys()))

    else:
        st.info("👈 请在左侧画板绘图...")