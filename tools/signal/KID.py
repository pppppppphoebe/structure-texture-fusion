from sklearn.metrics.pairwise import polynomial_kernel
import numpy as np
from PIL import Image
from scipy.linalg import sqrtm
from skimage.transform import resize
from keras.applications.inception_v3 import InceptionV3, preprocess_input
from keras.models import Model


def calculate_kid(real_images, generated_images):
    # 加载Inception V3模型
    inception = InceptionV3(include_top=False, pooling='avg')
    # 预处理图像
    real_images = preprocess_input(real_images)
    generated_images = preprocess_input(generated_images)
    # 提取真实图像和生成图像的特征向量
    real_features = inception.predict(real_images)
    generated_features = inception.predict(generated_images)
    # 计算特征向量之间的核矩阵
    kernel_matrix = polynomial_kernel(real_features, generated_features)
    # 计算核矩阵的Fréchet距离
    kid = np.trace(kernel_matrix) + np.trace(real_features) + np.trace(generated_features) - 3 * np.trace(
    sqrtm(kernel_matrix))
    return kid

from PIL import Image
import os

target_size = (512, 512)

dataset_path = "D:/Research/Self-Rectification/images/Texture"
image_paths = sorted([os.path.join(dataset_path, x) for x in os.listdir(dataset_path)])
real_images = [np.array(Image.open(path).convert("RGB").resize(target_size)) for path in image_paths]
real_images = np.stack(real_images, axis=0)
print(real_images.shape)


img1_path = "D:/Research/Self-Rectification/workdir/Sample_242/result_01.jpg" #Result
img2_path = "D:/Research/Self-Rectification/images/Texture/yarn_01.jpg" #Texture
img3_path = "D:/Research/Self-Rectification/workdir/Sample_241/target.jpg" #Target
# 讀取圖片
image = Image.open(img1_path).resize(target_size)
img1= [np.array(image)]
img1 = np.stack(img1, axis=0)

image = Image.open(img2_path)
img2= [np.array(image)] 
img2 = np.stack(img2, axis=0)

image = Image.open(img3_path)
img3= [np.array(image)] 
img3 = np.stack(img3, axis=0)

# 示例用法
#real_images = np.random.rand(100, 299, 299, 3)  # 100张真实图像
#generated_images = np.random.rand(100, 299, 299, 3)  # 100张生成图像
kid = calculate_kid(real_images=img2, generated_images=img3)
print("KID:", kid)