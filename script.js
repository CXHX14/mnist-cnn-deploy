// ================= 配置与初始化 =================
const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d");

// 注意：确保此地址指向你的 Python 后端服务
const API_URL = "https://mnist-api-u7p4.onrender.com/predict";

// 绘图状态
let isDrawing = false;
let currentLineWidth = 18; // 默认线宽

// 画笔控制器
const brushSlider = document.getElementById("brush-slider");
const brushDisplay = document.getElementById("brush-size-display");

// 初始化
ctx.lineWidth = currentLineWidth;
ctx.lineCap = "round";
ctx.lineJoin = "round";
ctx.strokeStyle = "#fff";
ctx.fillStyle = "#000";
ctx.fillRect(0, 0, 280, 280);

// ================= 事件监听：画笔调节 =================
brushSlider.addEventListener("input", (e) => {
  currentLineWidth = e.target.value;
  ctx.lineWidth = currentLineWidth;
  brushDisplay.innerText = currentLineWidth + "px";
});

// ================= 事件监听：绘图 =================
function getPos(e) {
  const rect = canvas.getBoundingClientRect();
  const clientX = e.touches ? e.touches[0].clientX : e.clientX;
  const clientY = e.touches ? e.touches[0].clientY : e.clientY;
  return { x: clientX - rect.left, y: clientY - rect.top };
}

["mousedown", "touchstart"].forEach((evType) => {
  canvas.addEventListener(evType, (e) => {
    isDrawing = true;
    ctx.beginPath();
    ctx.moveTo(getPos(e).x, getPos(e).y);
    e.preventDefault();
  });
});

["mousemove", "touchmove"].forEach((evType) => {
  canvas.addEventListener(evType, (e) => {
    if (!isDrawing) return;
    ctx.lineTo(getPos(e).x, getPos(e).y);
    ctx.stroke();
    e.preventDefault();
  });
});

["mouseup", "touchend"].forEach((evType) => {
  canvas.addEventListener(evType, () => {
    isDrawing = false;
  });
});

// ================= 核心逻辑：流程控制 =================

function setStatus(state, msg) {
  const el = document.getElementById("status-display");
  const txt = document.getElementById("status-text");
  el.className = "status-pill"; // reset
  if (state === "processing") el.classList.add("processing");
  txt.innerText = msg;
}

function clearCanvas() {
  ctx.fillStyle = "#000";
  ctx.fillRect(0, 0, 280, 280);
  setStatus("", "Ready for input");
  resetPipeline();
}

function resetPipeline() {
  document
    .querySelectorAll(".layer-card")
    .forEach((c) => c.classList.remove("active"));
  document.getElementById("progress-line").style.height = "0%";
  document.getElementById("final-pred").innerText = "?";
  document.getElementById("vis-input").src =
    "data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7";
  document.getElementById("prob-chart").innerHTML = "";
}

// 运行分析
async function runAnalysis() {
  setStatus("processing", "Running Neural Network...");
  resetPipeline();

  const base64 = canvas.toDataURL("image/png");

  try {
    // 调用后端 API
    const res = await fetch(API_URL, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image: base64 }),
    });
    const data = await res.json();

    if (data.error) throw new Error(data.error);

    setStatus("", "Analysis Complete");
    animatePipeline(data);
  } catch (e) {
    console.error(e);
    setStatus("", "Error: Check Connection");
    // 如果没有后端，可以取消下面这行的注释进行UI测试（使用假数据）
    // mockAnimate();
  }
}

// ================= 动画序列 =================

const layers = [
  { id: "card-input", delay: 0 },
  { id: "card-conv1", delay: 400 },
  { id: "card-conv2", delay: 800 },
  { id: "card-pool", delay: 1200 },
  { id: "card-fc", delay: 1600 },
  { id: "card-output", delay: 2000 },
];

function animatePipeline(data) {
  // 1. 启动管道流光
  const progressLine = document.getElementById("progress-line");
  progressLine.style.height = "100%";

  // 2. 级联显示卡片
  setTimeout(() => {
    activateCard("card-input");
    document.getElementById("vis-input").src =
      "data:image/png;base64," + data.visuals.input;
  }, layers[0].delay);

  setTimeout(() => {
    activateCard("card-conv1");
    renderGrid("grid-conv1", data.visuals.conv1, 32);
  }, layers[1].delay);

  setTimeout(() => {
    activateCard("card-conv2");
    renderGrid("grid-conv2", data.visuals.conv2, 64);
  }, layers[2].delay);

  setTimeout(() => {
    activateCard("card-pool");
    renderGrid("grid-pool", data.visuals.pool, 64);
  }, layers[3].delay);

  setTimeout(() => {
    activateCard("card-fc");
    document.getElementById("vis-fc").src =
      "data:image/png;base64," + data.visuals.fc1;
  }, layers[4].delay);

  setTimeout(() => {
    activateCard("card-output");
    renderResult(data);
  }, layers[5].delay);
}

function activateCard(id) {
  const card = document.getElementById(id);
  card.classList.add("active");
}

function renderGrid(containerId, images, limit) {
  const container = document.getElementById(containerId);
  container.innerHTML = "";
  const showCount = Math.min(images.length, limit || 50);

  images.slice(0, showCount).forEach((b64) => {
    const img = document.createElement("img");
    img.src = "data:image/png;base64," + b64;
    img.className = "feature-map";
    container.appendChild(img);
  });
}

function renderResult(data) {
  // 显示大数字
  const predEl = document.getElementById("final-pred");
  predEl.innerText = data.prediction;

  // 显示条形图
  const chart = document.getElementById("prob-chart");
  chart.innerHTML = "";

  const probs = data.probabilities.map((p, i) => ({ i, p }));

  probs.forEach((item) => {
    const isWinner = item.i === data.prediction;
    const pct = (item.p * 100).toFixed(1);
    const color = isWinner ? "var(--accent-primary)" : "#475569";
    // 确保即使是0%也有一点点宽度，方便看到条形
    const width = Math.max(item.p * 100, 2) + "%";

    const html = `
      <div class="bar-item">
          <span class="bar-label" style="${
            isWinner ? "color:#fff;font-weight:bold" : ""
          }">${item.i}</span>
          <div class="bar-track">
              <div class="bar-fill" style="width:${width}; background:${color}; box-shadow:${
      isWinner ? "0 0 10px var(--accent-primary)" : "none"
    }"></div>
          </div>
          <span class="bar-value">${pct}%</span>
      </div>
      `;
    chart.innerHTML += html;
  });
}

function mockAnimate() {
  const mockData = {
    prediction: 5,
    probabilities: [0.01, 0.02, 0.01, 0.05, 0.01, 0.85, 0.02, 0.01, 0.01, 0.01],
    visuals: {
      input: "",
      conv1: [],
      conv2: [],
      pool: [],
      fc1: "",
    },
  };
  const blank = "R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7";
  mockData.visuals.input = blank;
  mockData.visuals.fc1 = blank;
  mockData.visuals.conv1 = Array(32).fill(blank);
  mockData.visuals.conv2 = Array(64).fill(blank);
  mockData.visuals.pool = Array(64).fill(blank);

  animatePipeline(mockData);
}
