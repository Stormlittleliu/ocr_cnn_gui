"""
GUI 手写数字识别应用 — 支持拖拽/导入任意图片，自动预处理并预测数字

特性:
  - 拖拽图片到窗口 / 点击导入 / 从剪贴板粘贴
  - 自动检测并反转白底黑字图片（适配 MNIST 黑底白字格式）
  - 显示原始图片 + 28×28 处理后预览
  - 概率分布柱状图 + Top-3 高亮
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import numpy as np
from PIL import Image, ImageDraw, ImageTk
import torch
import torch.nn.functional as F
from torchvision import transforms
import os
import io

# ---- 尝试加载拖拽支持 ----
DRAG_DROP_ENABLED = False
try:
    from tkinterdnd2 import DND_FILES, TkinterDnD
    DRAG_DROP_ENABLED = True
    TK_ROOT_CLASS = TkinterDnD.Tk
except ImportError:
    TK_ROOT_CLASS = tk.Tk
    print("[INFO] tkinterdnd2 未安装，拖拽功能不可用。使用 pip install tkinterdnd2 安装。")

# ---- 导入模型 ----
from ocr_cnn import OCR_CNN


# ============================================================
# 模型加载
# ============================================================
def load_model(model_path: str = "ocr_cnn_model.pth"):
    """加载训练好的模型"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = OCR_CNN(num_classes=10).to(device)
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    acc = checkpoint.get('test_acc', 0)
    epoch = checkpoint.get('epoch', '?')
    return model, device, epoch, acc


# ============================================================
# 图像预处理
# ============================================================
def preprocess_image(image: Image.Image) -> tuple[torch.Tensor, Image.Image, bool]:
    """
    将任意图片预处理为模型输入格式 (28×28 灰度 Tensor)

    处理步骤:
      1. 转灰度
      2. 自动检测并反转（白底黑字 → 黑底白字，适配 MNIST 格式）
      3. 自动裁切白边 + 加 padding（防止大片白边把数字压成细线）
      4. 缩放到 28×28
      5. MNIST 标准化
    """
    # 1. 转灰度
    image = image.convert("L")
    img_arr = np.array(image, dtype=np.float32)

    # 2. 自动反转检测（在原始尺寸上检测更准确）
    h, w = img_arr.shape
    top_edge = img_arr[0, :].mean()
    bottom_edge = img_arr[-1, :].mean()
    left_edge = img_arr[:, 0].mean()
    right_edge = img_arr[:, -1].mean()
    edge_mean = (top_edge + bottom_edge + left_edge + right_edge) / 4

    inverted = edge_mean > 128
    if inverted:
        img_arr = 255.0 - img_arr  # 白底黑字 → 黑底白字

    # 3. 自动裁切：找到笔画（亮像素）的边界框
    #    使用 Otsu 阈值找到前景，然后取包围盒
    from scipy import ndimage

    # 二值化找出前景
    threshold = img_arr.mean() + img_arr.std() * 0.5
    binary = img_arr > threshold if not inverted else img_arr > (255 - threshold)
    # 简单取中间 60% 的像素阈值
    flat = np.sort(img_arr.ravel())
    p10 = flat[int(len(flat) * 0.1)]
    p90 = flat[int(len(flat) * 0.9)]
    if p90 - p10 > 30:
        thresh = p10 + (p90 - p10) * 0.3
    else:
        thresh = img_arr.mean() + img_arr.std()

    mask = img_arr > thresh  # 亮像素 = 前景（笔画）

    # 找到前景的连通区域，取最大的包围盒
    labeled, num_features = ndimage.label(mask)
    if num_features == 0:
        # 没有找到任何前景，使用整张图
        crop = img_arr
    else:
        # 找最大的连通区域
        sizes = ndimage.sum(mask, labeled, range(num_features + 1))
        largest_label = sizes[1:].argmax() + 1
        largest_mask = labeled == largest_label

        # 包围盒
        coords = np.argwhere(largest_mask)
        y_min, x_min = coords.min(axis=0)
        y_max, x_max = coords.max(axis=0)

        # 添加 20% padding（至少 2px）
        pad_y = max(2, int((y_max - y_min) * 0.2))
        pad_x = max(2, int((x_max - x_min) * 0.2))

        y_min = max(0, y_min - pad_y)
        y_max = min(h, y_max + pad_y)
        x_min = max(0, x_min - pad_x)
        x_max = min(w, x_max + pad_x)

        crop = img_arr[y_min:y_max, x_min:x_max]

    # 4. 转回 PIL，缩放到 28×28
    crop_img = Image.fromarray(crop.astype(np.uint8))
    crop_img = crop_img.resize((28, 28), Image.LANCZOS)

    # 将缩放的图转回数组做标准化
    crop_arr = np.array(crop_img, dtype=np.float32)

    # 再次确保是黑底白字
    edge_mean_2 = (
        crop_arr[0, :].mean() + crop_arr[-1, :].mean() +
        crop_arr[:, 0].mean() + crop_arr[:, -1].mean()
    ) / 4
    if edge_mean_2 > 128:
        crop_arr = 255.0 - crop_arr
        inverted = True  # 更新反转标志

    processed_img = Image.fromarray(crop_arr.astype(np.uint8))

    # 5. 转 Tensor + MNIST 标准化
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    tensor = transform(processed_img)

    return tensor, processed_img, inverted


# ============================================================
# 推理
# ============================================================
@torch.no_grad()
def predict(model, device, image_tensor: torch.Tensor):
    """执行推理，返回概率分布"""
    batch = image_tensor.unsqueeze(0).to(device)
    output = model(batch)
    probs = F.softmax(output, dim=1).cpu().numpy()[0]
    predicted = int(probs.argmax())
    confidence = float(probs[predicted])
    return predicted, confidence, probs


# ============================================================
# GUI 应用类
# ============================================================
class OCRApp:
    """手写数字识别 GUI 应用"""

    def __init__(self, root):
        self.root = root
        self.root.title("手写数字识别 — CNN OCR")
        self.root.geometry("780x600")
        self.root.minsize(700, 500)
        self.root.configure(bg="#1e1e2e")

        # 状态变量
        self.current_image = None       # 原始 PIL Image
        self.processed_tensor = None    # 处理后的 Tensor
        self.processed_img = None       # 处理后的 28×28 PIL Image
        self.was_inverted = False       # 是否进行了反转
        self.probs = None               # 概率数组
        self.predicted_digit = None
        self.confidence = None

        # 构建界面（必须在加载模型之前，因为模型加载需要更新 UI 元素）
        self._setup_style()
        self._build_ui()

        # 加载模型
        self._load_model_on_startup()

        # 注册拖拽
        if DRAG_DROP_ENABLED:
            self.root.drop_target_register(DND_FILES)
            self.root.dnd_bind('<<Drop>>', self._on_drop)

    # ----------------------------------------------------------
    # 样式
    # ----------------------------------------------------------
    def _setup_style(self):
        """配置 ttk 主题色"""
        self.colors = {
            'bg':        '#1e1e2e',
            'fg':        '#cdd6f4',
            'surface':   '#313244',
            'overlay':   '#45475a',
            'accent':    '#89b4fa',
            'green':     '#a6e3a1',
            'red':       '#f38ba8',
            'yellow':    '#f9e2af',
            'subtext':   '#a6adc8',
            'highlight': '#cba6f7',
        }
        style = ttk.Style()
        style.theme_use('clam')
        style.configure('TFrame', background=self.colors['bg'])
        style.configure('TLabel', background=self.colors['bg'],
                        foreground=self.colors['fg'], font=('Microsoft YaHei UI', 10))
        style.configure('Title.TLabel', font=('Microsoft YaHei UI', 16, 'bold'),
                        foreground=self.colors['accent'])
        style.configure('Result.TLabel', font=('Microsoft YaHei UI', 28, 'bold'),
                        foreground=self.colors['green'])
        style.configure('Subtext.TLabel', foreground=self.colors['subtext'],
                        font=('Microsoft YaHei UI', 9))
        style.configure('TButton', font=('Microsoft YaHei UI', 10))
        style.configure('Accent.TButton', font=('Microsoft YaHei UI', 10))

        # 状态栏标签
        style.configure('Status.TLabel', foreground=self.colors['subtext'],
                        font=('Microsoft YaHei UI', 9))

    # ----------------------------------------------------------
    # UI 构建
    # ----------------------------------------------------------
    def _build_ui(self):
        """构建完整界面布局"""
        # --- 标题栏 ---
        title_frame = ttk.Frame(self.root, padding=(16, 10, 16, 6))
        title_frame.pack(fill=tk.X)
        ttk.Label(title_frame, text="手写数字识别",
                  style='Title.TLabel').pack(side=tk.LEFT)
        self.model_info_label = ttk.Label(
            title_frame, text="加载模型中...", style='Subtext.TLabel')
        self.model_info_label.pack(side=tk.RIGHT, pady=(6, 0))

        # 分隔线
        ttk.Separator(self.root, orient=tk.HORIZONTAL).pack(fill=tk.X, padx=8)

        # --- 主内容区 (左右分栏) ---
        main_frame = ttk.Frame(self.root, padding=(12, 10, 12, 6))
        main_frame.pack(fill=tk.BOTH, expand=True)

        # 左侧: 图片区域
        left_frame = ttk.Frame(main_frame)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 8))

        self._build_image_panel(left_frame)

        # 右侧: 结果区域
        right_frame = ttk.Frame(main_frame, width=320)
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=False, padx=(8, 0))
        right_frame.pack_propagate(False)

        self._build_result_panel(right_frame)

        # --- 底部按钮栏 ---
        btn_frame = ttk.Frame(self.root, padding=(16, 6, 16, 4))
        btn_frame.pack(fill=tk.X)

        self.btn_import = ttk.Button(
            btn_frame, text="📁 导入图片", command=self._on_import)
        self.btn_import.pack(side=tk.LEFT, padx=(0, 8))

        self.btn_paste = ttk.Button(
            btn_frame, text="📋 从剪贴板粘贴", command=self._on_paste)
        self.btn_paste.pack(side=tk.LEFT, padx=(0, 8))

        self.btn_clear = ttk.Button(
            btn_frame, text="🗑 清除", command=self._on_clear)
        self.btn_clear.pack(side=tk.LEFT, padx=(0, 8))

        # --- 状态栏 ---
        self.status_var = tk.StringVar(value="就绪 — 拖拽图片到窗口、点击导入或从剪贴板粘贴")
        status_label = ttk.Label(
            self.root, textvariable=self.status_var,
            style='Status.TLabel', padding=(16, 4))
        status_label.pack(fill=tk.X, side=tk.BOTTOM)

    def _build_image_panel(self, parent):
        """构建左侧图片预览面板"""
        # 标题
        panel_label = ttk.Label(parent, text="图片预览",
                                font=('Microsoft YaHei UI', 12, 'bold'))
        panel_label.pack(anchor=tk.W)

        # 原始图片框
        img_container = tk.Frame(parent, bg=self.colors['surface'],
                                 highlightbackground=self.colors['overlay'],
                                 highlightthickness=1, bd=0)
        img_container.pack(fill=tk.BOTH, expand=True, pady=(6, 8))

        # 居中放置 Canvas
        img_container.grid_rowconfigure(0, weight=1)
        img_container.grid_columnconfigure(0, weight=1)

        self.canvas_original = tk.Canvas(
            img_container, bg=self.colors['surface'],
            highlightthickness=0, bd=0)
        self.canvas_original.grid(row=0, column=0, sticky='nsew')

        # 拖拽提示文字（显示在 Canvas 上）
        self.drop_hint_id = self.canvas_original.create_text(
            200, 180,
            text="拖拽图片到此处\n或点击下方 [导入图片]",
            fill=self.colors['subtext'],
            font=('Microsoft YaHei UI', 13),
            justify=tk.CENTER
        )

        # ---- 底部: 处理后 28×28 预览 ----
        processed_frame = ttk.Frame(parent)
        processed_frame.pack(fill=tk.X, pady=(0, 4))

        ttk.Label(processed_frame, text="网络输入 (28×28):",
                  font=('Microsoft YaHei UI', 10)).pack(side=tk.LEFT)

        self.invert_indicator = ttk.Label(
            processed_frame, text="", style='Subtext.TLabel')
        self.invert_indicator.pack(side=tk.RIGHT)

        # 28×28 预览容器
        mini_container = tk.Frame(parent, bg=self.colors['surface'],
                                  highlightbackground=self.colors['overlay'],
                                  highlightthickness=1, bd=0, height=112)
        mini_container.pack(fill=tk.X, pady=(2, 0))
        mini_container.pack_propagate(False)

        self.canvas_processed = tk.Canvas(
            mini_container, bg=self.colors['surface'],
            highlightthickness=0, bd=0, height=110)
        self.canvas_processed.pack(fill=tk.BOTH, expand=True)

        self.processed_hint_id = self.canvas_processed.create_text(
            160, 55,
            text="处理后的 28×28 图像将显示在此",
            fill=self.colors['subtext'],
            font=('Microsoft YaHei UI', 9),
            justify=tk.CENTER
        )

    def _build_result_panel(self, parent):
        """构建右侧预测结果面板（可滚动）"""
        # ---- 创建外层容器 ----
        outer = tk.Frame(parent, bg=self.colors['bg'])
        outer.pack(fill=tk.BOTH, expand=True)
        outer.grid_rowconfigure(0, weight=1)
        outer.grid_columnconfigure(0, weight=1)

        # ---- Canvas + Scrollbar ----
        self.result_canvas = tk.Canvas(
            outer, bg=self.colors['bg'], highlightthickness=0, bd=0)
        scrollbar = ttk.Scrollbar(
            outer, orient=tk.VERTICAL, command=self.result_canvas.yview)
        self.result_canvas.configure(yscrollcommand=scrollbar.set)

        self.result_canvas.grid(row=0, column=0, sticky='nsew')
        scrollbar.grid(row=0, column=1, sticky='ns')

        # ---- 可滚动内容帧 ----
        self.result_inner = tk.Frame(
            self.result_canvas, bg=self.colors['bg'])
        self._canvas_window = self.result_canvas.create_window(
            (0, 0), window=self.result_inner, anchor=tk.NW, tags="inner")

        # 绑定事件：调整 inner 宽度 + 更新滚动区域
        self.result_canvas.bind('<Configure>', self._on_canvas_configure)
        self.result_inner.bind('<Configure>', self._on_inner_configure)

        # 鼠标滚轮滚动
        self.result_canvas.bind('<Enter>', self._on_canvas_enter)
        self.result_canvas.bind('<Leave>', self._on_canvas_leave)
        self._canvas_scroll_bound = False

        # ---- 内容（全部放入 result_inner） ----
        # 标题
        ttk.Label(self.result_inner, text="预测结果",
                  font=('Microsoft YaHei UI', 12, 'bold')).pack(anchor=tk.W)

        # 大号预测结果
        result_card = tk.Frame(self.result_inner, bg=self.colors['surface'],
                               highlightbackground=self.colors['overlay'],
                               highlightthickness=1, bd=0)
        result_card.pack(fill=tk.X, pady=(6, 8), ipady=8)

        self.result_label = tk.Label(
            result_card,
            text="—",
            font=('Microsoft YaHei UI', 44, 'bold'),
            fg=self.colors['green'],
            bg=self.colors['surface']
        )
        self.result_label.pack(pady=(6, 0))

        self.confidence_label = tk.Label(
            result_card,
            text="导入图片开始识别",
            font=('Microsoft YaHei UI', 10),
            fg=self.colors['subtext'],
            bg=self.colors['surface'],
            wraplength=270
        )
        self.confidence_label.pack(pady=(0, 6))

        # 概率分布标题
        prob_header = ttk.Frame(self.result_inner)
        prob_header.pack(fill=tk.X)
        ttk.Label(prob_header, text="概率分布",
                  font=('Microsoft YaHei UI', 10, 'bold')).pack(side=tk.LEFT)

        # 概率柱状图区域
        prob_container = tk.Frame(
            self.result_inner, bg=self.colors['bg'],
            highlightthickness=0, bd=0)
        prob_container.pack(fill=tk.BOTH, expand=True)

        self.prob_bars = []
        self.prob_labels = []
        self.prob_frames = []

        for digit in range(10):
            row_frame = tk.Frame(prob_container, bg=self.colors['bg'])
            row_frame.pack(fill=tk.X, pady=1)

            # 数字标签
            lbl = tk.Label(row_frame, text=f"{digit}",
                           font=('Consolas', 11), fg=self.colors['fg'],
                           bg=self.colors['bg'], width=2, anchor=tk.E)
            lbl.pack(side=tk.LEFT, padx=(0, 4))
            self.prob_labels.append(lbl)

            # 进度条背景 + 填充
            bar_frame = tk.Frame(row_frame, bg=self.colors['overlay'],
                                 height=18, bd=0)
            bar_frame.pack(side=tk.LEFT, fill=tk.X, expand=True,
                           padx=(0, 4))
            self.prob_frames.append(bar_frame)

            # 实际的填充条
            bar = tk.Frame(bar_frame, bg=self.colors['accent'],
                           height=18, bd=0, width=0)
            bar.place(x=0, y=0, relheight=1.0)
            self.prob_bars.append(bar)

            # 百分比文字
            pct_lbl = tk.Label(row_frame, text=" 0.0%",
                               font=('Consolas', 10),
                               fg=self.colors['subtext'],
                               bg=self.colors['bg'], width=8, anchor=tk.W)
            pct_lbl.pack(side=tk.LEFT)
            self.prob_labels.append(pct_lbl)

    def _on_canvas_configure(self, event):
        """Canvas 大小变化时，调整内部帧宽度"""
        self.result_canvas.itemconfig(
            self._canvas_window, width=event.width)

    def _on_inner_configure(self, event):
        """内部帧大小变化时，更新 Canvas 滚动区域"""
        self.result_canvas.configure(
            scrollregion=self.result_canvas.bbox("all"))

    def _on_canvas_enter(self, event):
        """鼠标进入 Canvas 时绑定滚轮"""
        if not self._canvas_scroll_bound:
            self.result_canvas.bind_all(
                '<MouseWheel>', self._on_mousewheel)
            self._canvas_scroll_bound = True

    def _on_canvas_leave(self, event):
        """鼠标离开 Canvas 时解绑滚轮"""
        if self._canvas_scroll_bound:
            self.result_canvas.unbind_all('<MouseWheel>')
            self._canvas_scroll_bound = False

    def _on_mousewheel(self, event):
        """鼠标滚轮滚动"""
        self.result_canvas.yview_scroll(
            int(-1 * (event.delta / 120)), "units")

    # ----------------------------------------------------------
    # 模型加载
    # ----------------------------------------------------------
    def _load_model_on_startup(self):
        """应用启动时加载模型"""
        model_path = "ocr_cnn_model.pth"
        try:
            self.model, self.device, self.epoch, self.acc = load_model(model_path)
            device_name = "GPU" if self.device.type == "cuda" else "CPU"
            self.model_info_label.config(
                text=f"模型已加载 | {device_name} | 准确率 {self.acc:.2f}%")
        except FileNotFoundError:
            messagebox.showerror(
                "错误",
                f"找不到模型文件 '{model_path}'\n\n"
                "请先运行 ocr_cnn.py 训练模型。")
            self.root.destroy()
            return
        except Exception as e:
            messagebox.showerror("模型加载失败", str(e))
            self.root.destroy()
            return

    # ----------------------------------------------------------
    # 事件处理
    # ----------------------------------------------------------
    def _on_import(self):
        """点击导入图片按钮"""
        file_path = filedialog.askopenfilename(
            title="选择要识别的图片",
            filetypes=[
                ("图片文件", "*.png *.jpg *.jpeg *.bmp *.gif *.tiff *.webp"),
                ("所有文件", "*.*"),
            ]
        )
        if file_path:
            self._load_and_predict(file_path)

    def _on_drop(self, event):
        """拖拽文件到窗口"""
        # tkinterdnd2 传入的 event.data 格式: {file1} {file2} ...
        data = event.data.strip()
        # 去除花括号和引号
        if data.startswith('{'):
            data = data[1:]
        if data.endswith('}'):
            data = data[:-1]
        file_path = data.strip()
        if os.path.isfile(file_path):
            self._load_and_predict(file_path)
        else:
            self.status_var.set(f"无效文件: {file_path}")

    def _on_paste(self):
        """从剪贴板粘贴图片"""
        try:
            image = Image.open(
                io.BytesIO(self.root.clipboard_get(type='image/png')))
            self._process_and_predict(image, source_name="剪贴板")
        except tk.TclError:
            try:
                # Windows 备用方案
                from PIL import ImageGrab
                image = ImageGrab.grabclipboard()
                if image is None:
                    messagebox.showinfo(
                        "提示", "剪贴板中没有图片。\n请先截图或复制一张图片。")
                    return
                self._process_and_predict(image, source_name="剪贴板")
            except Exception:
                messagebox.showinfo(
                    "提示", "剪贴板中没有图片。\n请先截图或复制一张图片。")

    def _on_clear(self):
        """清除当前预测结果"""
        self.current_image = None
        self.processed_tensor = None
        self.processed_img = None
        self.was_inverted = False
        self.probs = None
        self.predicted_digit = None
        self.confidence = None

        # 清空画布
        self.canvas_original.delete("all")
        self.drop_hint_id = self.canvas_original.create_text(
            200, 180,
            text="拖拽图片到此处\n或点击下方 [导入图片]",
            fill=self.colors['subtext'],
            font=('Microsoft YaHei UI', 13),
            justify=tk.CENTER
        )

        self.canvas_processed.delete("all")
        self.processed_hint_id = self.canvas_processed.create_text(
            160, 55,
            text="处理后的 28×28 图像将显示在此",
            fill=self.colors['subtext'],
            font=('Microsoft YaHei UI', 9),
            justify=tk.CENTER
        )

        # 重置结果
        self.result_label.config(text="—")
        self.confidence_label.config(text="导入图片开始识别")
        self.invert_indicator.config(text="")

        # 重置概率条
        for i in range(10):
            self.prob_bars[i].place_configure(width=0)
            self.prob_labels[i].config(fg=self.colors['fg'])
            self.prob_labels[i + 1].config(text=" 0.0%")  # pct labels
            self.prob_frames[i].config(bg=self.colors['overlay'])

        self.status_var.set("就绪 — 拖拽图片到窗口、点击导入或从剪贴板粘贴")

    # ----------------------------------------------------------
    # 核心流程
    # ----------------------------------------------------------
    def _load_and_predict(self, file_path: str):
        """从文件加载图片并预测"""
        try:
            image = Image.open(file_path)
            fname = os.path.basename(file_path)
            self._process_and_predict(image, source_name=fname)
        except Exception as e:
            messagebox.showerror("加载失败", f"无法打开图片:\n{e}")

    def _process_and_predict(self, image: Image.Image, source_name: str = ""):
        """处理图片并执行预测"""
        self.status_var.set(f"正在处理: {source_name} ...")
        self.root.update_idletasks()

        # 保存原始图片（转 RGB 用于显示）
        self.current_image = image.convert("RGB")

        # 预处理
        try:
            tensor, processed_28, inverted = preprocess_image(image)
        except Exception as e:
            messagebox.showerror("预处理失败", str(e))
            self.status_var.set("预处理失败")
            return

        self.processed_tensor = tensor
        self.processed_img = processed_28
        self.was_inverted = inverted

        # 推理
        try:
            digit, conf, probs = predict(
                self.model, self.device, tensor)
        except Exception as e:
            messagebox.showerror("推理失败", str(e))
            self.status_var.set("推理失败")
            return

        self.predicted_digit = digit
        self.confidence = conf
        self.probs = probs

        # 更新 UI
        self._update_display(source_name)

    # ----------------------------------------------------------
    # UI 更新
    # ----------------------------------------------------------
    def _update_display(self, source_name: str):
        """根据最新结果更新所有 UI 元素"""
        # --- 原始图片预览 ---
        self.canvas_original.delete("all")
        cw = self.canvas_original.winfo_width()
        ch = self.canvas_original.winfo_height()
        if cw < 10:
            cw, ch = 400, 350

        # 缩放图片以适应 Canvas
        img = self.current_image.copy()
        img_w, img_h = img.size
        scale = min(cw / img_w, ch / img_h, 1.0)
        new_w, new_h = int(img_w * scale), int(img_h * scale)
        img = img.resize((new_w, new_h), Image.LANCZOS)

        self._photo_original = ImageTk.PhotoImage(img)
        self.canvas_original.create_image(
            cw // 2, ch // 2, image=self._photo_original, anchor=tk.CENTER)

        # --- 28×28 处理后预览 ---
        self.canvas_processed.delete("all")
        # 放大显示 28×28 图像 (×3 = 84px)
        proc_img = self.processed_img.resize((84, 84), Image.NEAREST)
        self._photo_processed = ImageTk.PhotoImage(proc_img)
        pcw = self.canvas_processed.winfo_width()
        pch = self.canvas_processed.winfo_height()
        if pcw < 10:
            pcw, pch = 320, 110
        self.canvas_processed.create_image(
            pcw // 2, pch // 2, image=self._photo_processed, anchor=tk.CENTER)

        # 反转指示
        if self.was_inverted:
            self.invert_indicator.config(
                text="⚠ 已自动反转（白底→黑底）", foreground=self.colors['yellow'])
        else:
            self.invert_indicator.config(
                text="✓ 无需反转", foreground=self.colors['green'])

        # --- 预测结果 ---
        self.result_label.config(
            text=str(self.predicted_digit),
            fg=self.colors['green'] if self.confidence > 0.7 else self.colors['yellow']
        )
        self.confidence_label.config(
            text=f"置信度: {self.confidence:.2%}    文件: {source_name}")

        # --- 概率柱状图 ---
        # 找 Top-3
        top3_indices = np.argsort(self.probs)[::-1][:3]

        for digit in range(10):
            prob = self.probs[digit]
            pct_text = f"{prob:.1%}"

            # 填充条宽度（bar_frame 的实际像素宽度）
            bar_frame = self.prob_frames[digit]
            bar_frame.update_idletasks()
            max_width = bar_frame.winfo_width()
            if max_width < 20:
                max_width = 150  # 合理的默认宽度
            bar_width = int(prob * max_width)
            self.prob_bars[digit].place_configure(width=bar_width)

            # 百分比标签
            self.prob_labels[digit + 1].config(text=f"{pct_text:>6s}")

            # 高亮 Top-3
            if digit in top3_indices:
                rank = list(top3_indices).index(digit)
                if rank == 0:
                    color = self.colors['green']
                elif rank == 1:
                    color = self.colors['accent']
                else:
                    color = self.colors['highlight']
                self.prob_bars[digit].config(bg=color)
                self.prob_labels[digit].config(fg=color)
            else:
                self.prob_bars[digit].config(bg=self.colors['overlay'])
                self.prob_labels[digit].config(fg=self.colors['subtext'])

        # --- 状态栏 ---
        self.status_var.set(
            f"识别完成: 数字 {self.predicted_digit} "
            f"(置信度 {self.confidence:.2%}) | 来源: {source_name}"
        )


# ============================================================
# 入口
# ============================================================
def main():
    root = TK_ROOT_CLASS()
    app = OCRApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
