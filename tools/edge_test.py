import os
import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm


def Sobel_var(image):
    """
    计算图像边缘的平滑程度。
    返回一个字典，包含多个平滑程度指标：
    - 边缘强度方差
    - 边缘梯度变化
    - 边缘宽度
    """
    sobel_x = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3) 
    sobel_y = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3)  

    gradient_magnitude = np.sqrt(sobel_x**2 + sobel_y**2)
    gradient_angle = np.arctan2(sobel_y, sobel_x)  
    # 边缘强度分布的方差
    edge_strength_variance = np.var(gradient_magnitude)

    return edge_strength_variance


def laplacian_var(image):
    """
    Laplacian 模糊度评估：通过 Laplacian 方差衡量清晰度
    """
    laplacian = cv2.Laplacian(image, cv2.CV_64F)  # 計算 Laplacian
    variance = laplacian.var()  # 計算方差
    return variance


def calculate_logo(image):
    '''
    計算logo部分占所有logo關注度比例
    '''
    logo_mask = cv2.imread("../images/mask/amazon_01.jpg", cv2.IMREAD_GRAYSCALE)
    
    if logo_mask.shape != image.shape[:2]:
        logo_mask = cv2.resize(logo_mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)

    _, binary_mask = cv2.threshold(logo_mask, 127, 1, cv2.THRESH_BINARY)
    logo_attention = np.sum(image * binary_mask)
    total_attention = np.sum(image)

    if total_attention == 0:
        return 0.0

    logo_ratio = logo_attention / total_attention

    return logo_ratio
    

def process_images_in_folder(input_folder, output_excel):

    """
    将文件夹中的所有 attnmap_0.jpg 到 attnmap_49.jpg 图片分块，计算每个块的边缘清晰度，并保存结果到 Excel 文件。
    """

    logo_mask = cv2.imread("../images/mask/amazon_01.jpg", cv2.IMREAD_GRAYSCALE)
    logo_mask = cv2.resize(logo_mask, (256, 256), interpolation=cv2.INTER_NEAREST)

    results = {}
    for t in tqdm(range(0,50)):
        filename = f"attnmap_{t}.jpg"
        filepath = os.path.join(input_folder, filename)
            
        image = cv2.imread(filepath, cv2.IMREAD_GRAYSCALE)
        if image is None:
            print(f"Error: Unable to read the image file {filepath}. Skipping.")
            continue
            
        if image.shape[:2] != (256, 4096):
            print(f"File {filename} size mismatch: {image.shape}. Skipping.")
            continue
            
        clarity_scores = []
            
        for i in range(16):  # 每一列是 256 宽度的块
            x_start = i * 256
            block = image[:, x_start:x_start+256]  # 提取当前块
                
            # 检查块是否为空
            if block.size == 0:
                print(f"Error: Empty block at column {i} in {filename}. Skipping.")
                clarity_scores.append(None)
                continue

            # 计算边缘清晰度
            try:
                #org_clarity_score = laplacian_var(logo_mask)
                clarity_score = laplacian_var(block)
                #clarity_score = calculate_logo(block)
                #clarity_score = Sobel_var(block)
                clarity_scores.append(clarity_score)#/org_clarity_score)
            except Exception as e:
                print(f"Error processing block {i} in {filename}: {e}")
                clarity_scores.append(None)
                continue

        # 将清晰度记录到字典中
        results[filename] = clarity_scores

    # 转换为 DataFrame
    df = pd.DataFrame.from_dict(results, orient='index', columns=[f"Col-{i}" for i in range(16)])
    df.index.name = "Image"
    
    # 保存结果到 Excel 文件
    df.to_excel(output_excel)
    print(f"处理完成，结果已保存到：{output_excel}")

def process_image(input_folder, output_excel):

    """
    将文件夹中的所有 attnmap_0.jpg 到 attnmap_49.jpg 图片分块，计算每个块的边缘清晰度，并保存结果到 Excel 文件。
    """
    results = {}
    for t in tqdm(range(0,50)):
        filename = f"attnmap_{t}.jpg"
        filepath = os.path.join(input_folder, filename)
            
        # 读取图片
        image = cv2.imread(filepath, cv2.IMREAD_GRAYSCALE)
        if image is None:
            print(f"Error: Unable to read the image file {filepath}. Skipping.")
            continue
            
        # 确认图片大小为 256x4096
        if image.shape[:2] != (256, 4096):
            print(f"File {filename} size mismatch: {image.shape}. Skipping.")
            continue
            
        # 初始化记录当前图片的清晰度
        clarity_scores = []
            
        # 将图片分块成 16 个 256x256 小块
        for i in range(16):  # 每一列是 256 宽度的块
            x_start = i * 256
            block = image[:, x_start:x_start+256]  # 提取当前块
                
            # 检查块是否为空
            if block.size == 0:
                print(f"Error: Empty block at column {i} in {filename}. Skipping.")
                clarity_scores.append(None)
                continue

            try:
                clarity_score = laplacian_var(block)
                #clarity_score = Sobel_var(block)
                clarity_scores.append(clarity_score)
            except Exception as e:
                print(f"Error processing block {i} in {filename}: {e}")
                clarity_scores.append(None)
                continue

        results[filename] = clarity_scores


    df = pd.DataFrame.from_dict(results, orient='index', columns=[f"Col-{i}" for i in range(16)])
    df.index.name = "Image"
    
    # 保存结果到 Excel 文件
    df.to_excel(output_excel)
    print(f"处理完成，结果已保存到：{output_excel}")

# 输入文件夹和输出文件路径
input_folder = "../workdir/Sample_179_yn_01_yarn_01_P(30)S(50)R(50)_res_block1_)"  # 替换为存放 attnmap_*.jpg 图片的文件夹路径
output_excel = "../workdir/Sample_179_yn_01_yarn_01_P(30)S(50)R(50)_res_block1_)/laplacian_var.xlsx"
#input_folder = "../workdir/exp/Sample_41_mcdonald_01_yarn_01_P(37)S(50)R(50)_res_block1_)"  # 替换为存放 attnmap_*.jpg 图片的文件夹路径
#output_excel = "../workdir/exp/Sample_41_mcdonald_01_yarn_01_P(37)S(50)R(50)_res_block1_)/laplacian_var.xlsx"

# 执行程序
process_images_in_folder(input_folder, output_excel)