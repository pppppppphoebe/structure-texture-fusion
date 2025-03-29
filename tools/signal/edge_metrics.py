import cv2
import numpy as np

def laplacian_blur_score(image):
    """
    Laplacian 模糊度评估：通过 Laplacian 方差衡量清晰度
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)  # 转为灰度图
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)  # 计算 Laplacian
    variance = laplacian.var()  # 计算方差
    return variance

def high_frequency_energy(image):
    """
    高频分量能量：计算图像的高频部分的能量
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)  # 转为灰度图
    fft = np.fft.fft2(gray)  # 计算 2D 傅里叶变换
    fft_shift = np.fft.fftshift(fft)  # 将低频移动到中心
    high_freq = np.abs(fft_shift[int(fft_shift.shape[0]/2):, int(fft_shift.shape[1]/2):])  # 提取高频部分
    energy = np.sum(high_freq ** 2)  # 计算能量
    return energy



def canny_edge_coverage(image, threshold1=50, threshold2=150):
    """
    Canny 边缘覆盖率：计算边缘像素占比
    缺點:
    (1)对噪声敏感，噪声会导致伪边缘。
    (2)对低对比度区域可能提取不足。
    """

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)  # 转为灰度图
    edges = cv2.Canny(gray, threshold1, threshold2)  # Canny 边缘检测
    edge_coverage = np.sum(edges > 0) / edges.size  # 计算边缘像素占比
    return edge_coverage

def edge_width(image, threshold1=50, threshold2=150):
    """
    Edge Width（边缘宽度）：通过膨胀和腐蚀计算平均边缘宽度
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)  # 转为灰度图
    edges = cv2.Canny(gray, threshold1, threshold2)  # Canny 边缘检测
    dilated = cv2.dilate(edges, np.ones((3, 3), np.uint8))  # 扩展边缘
    eroded = cv2.erode(edges, np.ones((3, 3), np.uint8))  # 收缩边缘
    edge_width_map = dilated - eroded  # 计算边缘宽度
    avg_width = np.mean(edge_width_map[edge_width_map > 0])  # 计算平均边缘宽度
    return avg_width

def edge_density(image, threshold1=50, threshold2=150):
    """
    Edge Density（边缘密度）：计算边缘像素密度
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)  # 转为灰度图
    edges = cv2.Canny(gray, threshold1, threshold2)  # Canny 边缘检测
    edge_density = np.sum(edges > 0) / edges.size  # 边缘像素占比
    return edge_density

#testing
if __name__ == "__main__":
    image_path = "image.jpg"  
    image = cv2.imread(image_path)

    if image is None:
        print("Error: Unable to load the image.")
        exit()

    print("Laplacian Blur Score:", laplacian_blur_score(image))
    print("High Frequency Energy:", high_frequency_energy(image))
    print("Canny Edge Coverage:", canny_edge_coverage(image))
    print("Average Edge Width:", edge_width(image))
    print("Edge Density:", edge_density(image))