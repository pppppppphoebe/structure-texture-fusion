import numpy as np
from PIL import Image

# 加载和预处理图片
def load_image(image_path):
    img = Image.open(image_path).convert('RGB')  # 确保图像为 RGB
    img = np.array(img, dtype=np.float32)  # 转换为 NumPy 数组，使用浮点数
    return img

# 计算两张图片的 L2 距离
def calculate_l2_distance(image_path1, image_path2):
    img1 = load_image(image_path1)
    img2 = load_image(image_path2)
    
    # 确保两张图片大小相同
    if img1.shape != img2.shape:
        raise ValueError("两张图片大小不一致，请确保它们有相同的尺寸。")
    
    # 计算 L2 距离 (欧几里得距离)
    l2_distance = np.sqrt(np.sum((img1 - img2) ** 2))
    
    return l2_distance

# if __name__ == "__main__":
#     image_path1 = 'path_to_image1.jpg'  # 替换为你的第一张图片路径
#     image_path2 = 'path_to_image2.jpg'  # 替换为你的第二张图片路径
    
#     distance = calculate_l2_distance(image_path1, image_path2)
#     print(f"L2 距离: {distance}")