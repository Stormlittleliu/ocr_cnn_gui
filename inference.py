"""
推理脚本 — 使用训练好的模型识别手写数字
支持单张图片预测和摄像头实时识别
"""

import torch
import torch.nn.functional as F
from torchvision import transforms
import numpy as np
from PIL import Image
import argparse
import os

# 导入模型定义
from ocr_cnn import OCR_CNN


def load_model(model_path: str = "ocr_cnn_model.pth", device=None):
    """加载训练好的模型"""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = OCR_CNN(num_classes=10).to(device)
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    print(f"模型已加载 (Epoch: {checkpoint['epoch']}, 准确率: {checkpoint['test_acc']:.2f}%)")
    return model, device


def predict_image(model, device, image_path: str):
    """预测单张图片中的数字"""
    # 预处理
    transform = transforms.Compose([
        transforms.Grayscale(),                    # 转灰度
        transforms.Resize((28, 28)),               # 缩放到 28x28
        transforms.ToTensor(),                      # 转 Tensor
        transforms.Normalize((0.1307,), (0.3081,)) # 标准化
    ])

    # 加载图片
    image = Image.open(image_path)
    image_tensor = transform(image).unsqueeze(0).to(device)  # 添加 batch 维度

    # 预测
    with torch.no_grad():
        output = model(image_tensor)
        probabilities = F.softmax(output, dim=1)
        confidence, predicted = probabilities.max(1)

    # 打印所有类别的概率
    print(f"\n图片: {image_path}")
    print("-" * 40)
    for digit in range(10):
        bar = '█' * int(probabilities[0][digit].item() * 40)
        print(f"  数字 {digit}: {probabilities[0][digit].item():.4f} {bar}")
    print("-" * 40)
    print(f"预测结果: {predicted.item()} (置信度: {confidence.item():.2%})")

    return predicted.item(), confidence.item()


def main():
    parser = argparse.ArgumentParser(description="手写数字识别推理")
    parser.add_argument("--image", type=str, help="要识别的图片路径")
    parser.add_argument("--model", type=str, default="ocr_cnn_model.pth",
                        help="模型权重路径 (默认: ocr_cnn_model.pth)")
    args = parser.parse_args()

    # 检查模型文件
    if not os.path.exists(args.model):
        print(f"错误: 找不到模型文件 '{args.model}'")
        print("请先运行 python ocr_cnn.py 训练模型")
        return

    # 加载模型
    model, device = load_model(args.model)

    if args.image:
        # 单张图片预测
        if not os.path.exists(args.image):
            print(f"错误: 找不到图片文件 '{args.image}'")
            return
        predict_image(model, device, args.image)
    else:
        print("\n模型已就绪，可以进行预测。")
        print("使用方法:")
        print(f"  python inference.py --image your_digit.png")
        print("\n示例: 用画图工具画一个数字保存为 PNG，然后运行上述命令")


if __name__ == "__main__":
    main()
