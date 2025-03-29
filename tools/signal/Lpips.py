import lpips
import torch
from PIL import Image
from torchvision import transforms as T

#LPIPS一對一比較圖片相似性

# 初始化 LPIPS 损失函数
#loss_fn_alex = lpips.LPIPS(net='alex')  # 使用 AlexNet 进行感知相似性比较
loss_fn_vgg = lpips.LPIPS(net='vgg')    # 使用 VGG 网络进行感知相似性比较

# 图像预处理函数，将图片缩放到相同的大小并归一化到 [-1, 1]
preprocess = T.Compose([
    T.Resize((512, 512)),          # 调整图像大小为 64x64
    T.ToTensor(),                # 将图像转换为 Tensor
    T.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))  # 归一化到 [-1, 1]
])

# 加载和预处理图片
def load_image(image_path):
    img = Image.open(image_path).convert('RGB')  # 确保图片为 RGB 格式
    img = preprocess(img).unsqueeze(0)  # 增加 batch 维度
    return img

# 比较两张图片的 LPIPS 感知相似性
def compare_images(image_path1, image_path2):
    img0 = load_image(image_path1)
    img1 = load_image(image_path2)
    
    # 使用 VGG 计算相似度
    d_vgg = loss_fn_vgg(img0, img1)
    return d_vgg.item()
    
    #print(f"LPIPS VGG distance: {d_vgg.item()}")

#if __name__ == "__main__":
#    img1_path = "D:/Research/Self-Rectification/workdir/Sample_242/result_01.jpg" #Result
#    img3_path = "D:/Research/Self-Rectification/workdir/Sample_241/target.jpg" #Target
#    img2_path = "D:/Research/Self-Rectification/images/Texture/yarn_01.jpg" #Texture
#    
#    compare_images(img1_path, img3_path)
