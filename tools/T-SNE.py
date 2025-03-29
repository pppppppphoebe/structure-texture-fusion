import torch
import torchvision.models as models
import torchvision.transforms as transforms
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.decomposition import PCA

# 1. 使用预训练的 ResNet50 提取图像特征
def extract_features(image_path, model, transform):
    image = Image.open(image_path).convert("RGB")
    image = transform(image).unsqueeze(0)  # 加一维Batch
    with torch.no_grad():
        features = model(image)
    return features.squeeze(0).flatten().cpu().numpy()  # 提取特征并返回numpy数组

img1_path = "D:/Research/Self-Rectification/workdir/Sample_273/result_01_30.jpg" #Result
img12_path = "D:/Research/Self-Rectification/workdir/Sample_273/result_01_30.jpg" #Result
img13_path = "D:/Research/Self-Rectification/workdir/Sample_273/result_01_31.jpg" #Result
img14_path = "D:/Research/Self-Rectification/workdir/Sample_273/result_01_32.jpg" #Result
img15_path = "D:/Research/Self-Rectification/workdir/Sample_273/result_01_33.jpg" #Result
img16_path = "D:/Research/Self-Rectification/workdir/Sample_273/result_01_34.jpg" #Result
img17_path = "D:/Research/Self-Rectification/workdir/Sample_273/result_01_35.jpg" #Result
img18_path = "D:/Research/Self-Rectification/workdir/Sample_273/result_01_36.jpg" #Result
img19_path = "D:/Research/Self-Rectification/workdir/Sample_273/result_01_37.jpg" #Result
img3_path = "D:/Research/Self-Rectification/images/Logo/shopee_01.jpg" #Target
img2_path = "D:/Research/Self-Rectification/images/Texture/yarn_01.jpg" #Texture

# 2. 准备数据集：Logo、Texture 和生成结果的图像路径
logo_images = [img3_path,img3_path,img3_path]   # Logo 图像路径
texture_images = [img2_path,img2_path,img2_path]  # Texture 图像路径
generated_images = [img1_path,img12_path,img13_path]  # 生成结果的图像路径

# 3. 设置图片预处理（与 ResNet 预训练模型一致）
transform = transforms.Compose([
    transforms.Resize((224, 224)),  # ResNet 需要224x224输入
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# 4. 加载预训练的 ResNet 模型，并移除最后的分类层
resnet50 = models.resnet50(pretrained=True)
resnet50 = torch.nn.Sequential(*list(resnet50.children())[:-1])  # 移除最后一层分类器

# 5. 提取所有图像的特征
all_images = logo_images + texture_images + generated_images
features = []
#print(all_images)
for image_path in all_images:
    features.append(extract_features(image_path, resnet50, transform))

# 转换为 numpy 数组
features = np.array(features)
#print("kk",features)
print("kk",len(features))


# 可视化结果（Logo、Texture 和生成结果分别使用不同的颜色）
plt.figure(figsize=(8, 6))
colors = ['r'] * len(logo_images) + ['g'] * len(texture_images) + ['b'] +['y']+['r']  # 红色表示Logo，绿色表示Texture，蓝色表示生成结果
labels = ['Logo'] * len(logo_images) + ['Texture'] * len(texture_images) + ['Generated1'] + ['Generated2']+['Generated3']
'''
# 6. 使用 t-SNE 将高维特征降至 2D
tsne = TSNE(n_components=2,perplexity=5, random_state=42)
tsne_results = tsne.fit_transform(features)

# 创建一个空列表来存储已经显示的标签
shown_labels = set()
for i in range(len(tsne_results)):
    label = labels[i]
    plt.scatter(tsne_results[i, 0], tsne_results[i, 1], c=colors[i], label=label)
'''

pca = PCA(n_components=2)
pca_results = pca.fit_transform(features)
# 创建一个空列表来存储已经显示的标签
shown_labels = set()
for i in range(len(pca_results)):
    label = labels[i]
    plt.scatter(pca_results[i, 0], pca_results[i, 1], c=colors[i], label=label)

plt.legend()
plt.title('t-SNE visualization of Logo, Texture, and Generated Images')
plt.xlabel('t-SNE Dimension 1')
plt.ylabel('t-SNE Dimension 2')
plt.show()
