# from zipfile import ZipFile
# import requests


# def download(url, local_filepath):
#     r = requests.get(url)
#     with open(local_filepath, "wb") as f:
#         f.write(r.content)
#     return local_filepath

# dummy_dataset_url = "https://hf.co/datasets/sayakpaul/sample-datasets/resolve/main/sample-imagenet-images.zip"
# local_filepath = download(dummy_dataset_url, dummy_dataset_url.split("/")[-1])

# with ZipFile(local_filepath, "r") as zipper:
#     zipper.extractall(".")

# from PIL import Image
# import os

# dataset_path = "sample-imagenet-images"
# image_paths = sorted([os.path.join(dataset_path, x) for x in os.listdir(dataset_path)])

# real_images = [np.array(Image.open(path).convert("RGB")) for path in image_paths]

from pytorch_fid import fid_score

img1_path = "D:/Research/Self-Rectification/workdir/Sample_242/result_01.jpg" #Result
img3_path = "D:/Research/Self-Rectification/workdir/Sample_241/target.jpg" #Target
# 使用 FID 计算两个图片文件夹之间的分布差异
fid_value = fid_score.calculate_fid_given_paths([img1_path,img3_path], batch_size=50, device='cuda', dims=2048)
print("FID Score:", fid_value)