import cv2
import numpy as np
from collections import Counter

def find_dominant_color(image, top_k=2):
    pixels = image.reshape(-1, 3)  # 將圖片展平成 (N, 3) 的像素數組
    counter = Counter(map(tuple, pixels))  # 統計每個顏色的頻次
    dominant_colors = counter.most_common(top_k)  # 找到出現最多的顏色
    print(dominant_colors[top_k-1])
    return dominant_colors[top_k-1][0] #if top_k == 1 else [color[0] for color in dominant_colors]


def create_mask_from_dominant_color(image_path, output_path, threshold=30):
    # 讀取圖片
    image = cv2.imread(image_path)
    if image is None:
        print("Error: Unable to read the image.")
        return
    
    # 將圖片轉為 RGB
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # 找到主色（佔比最多的顏色）
    dominant_color = find_dominant_color(image_rgb)
    print(f"Dominant color: {dominant_color}")

    # 設定顏色範圍（主色容差區間）
    lower_bound = np.array([max(c - threshold, 0) for c in dominant_color], dtype=np.uint8)
    upper_bound = np.array([min(c + threshold, 255) for c in dominant_color], dtype=np.uint8)

    # 生成 mask：主色範圍內為白色，其他為黑色
    mask = cv2.inRange(image_rgb, lower_bound, upper_bound)

    # 反轉 mask，使背景為黑，前景為白
    mask = cv2.bitwise_not(mask)

    # 保存 mask
    cv2.imwrite(output_path, mask)
    print(f"Mask saved to {output_path}")


# 使用範例
image_path = "D:/Research/Self-Rectification/images/Logo/fcb.jpg"  # 輸入圖片路徑
output_path = "mask_image.jpg"  # 輸出的 mask 圖片路徑
threshold = 30  # 容差

create_mask_from_dominant_color(image_path, output_path, threshold)