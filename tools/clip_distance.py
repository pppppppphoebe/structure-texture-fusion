import os
import torch
import clip
from PIL import Image
import pandas as pd
import torch
from transformers import CLIPImageProcessor, CLIPModel, CLIPTokenizer
import cv2

# 設定資料夾
logo_dir = "D:/Research/Self-Rectification/images/Logo"
texture_dir = "D:/Research/Self-Rectification/images/Texture_tmp"
output_dir = "D:/Research/Self-Rectification/workdir/Sample_115_reebok_30"
output_excel = f"{output_dir}/clip_distances.xlsx"

# # 載入 CLIP 模型
# device = "cuda" if torch.cuda.is_available() else "cpu"
# model, preprocess = clip.load("ViT-B/32", device=device)

# # 計算 CLIP 餘弦距離的函數
# def compute_clip_distance(img1_path, img2_path):
#     image1 = preprocess(Image.open(img1_path)).unsqueeze(0).to(device)
#     image2 = preprocess(Image.open(img2_path)).unsqueeze(0).to(device)

#     with torch.no_grad():
#         image1_features = model.encode_image(image1).float()
#         image2_features = model.encode_image(image2).float()

#     # 正規化特徵
#     image1_features /= image1_features.norm(dim=-1, keepdim=True)
#     image2_features /= image2_features.norm(dim=-1, keepdim=True)

#     # 計算餘弦距離 (1 - 餘弦相似度)
#     cosine_similarity = (image1_features @ image2_features.T).item()
#     cosine_distance = 1 - cosine_similarity
#    return cosine_distance

# Load the CLIP model
device = "cuda" if torch.cuda.is_available() else "cpu"
model_ID = "openai/clip-vit-large-patch14"
model = CLIPModel.from_pretrained(model_ID)
model = model.to(device)
preprocess = CLIPImageProcessor.from_pretrained(model_ID)
#preprocess = preprocess.to(device)

# Define a function to load an image and preprocess it for CLIP
def load_and_preprocess_image(image_path):
    # Load the image from the specified path
    image = Image.open(image_path)
    # Apply the CLIP preprocessing to the image
    image = preprocess(image, return_tensors="pt")
    image = image.to(device)
    # Return the preprocessed image
    return image

def clip_img_score (img1_path,img2_path):
    # Load the two images and preprocess them for CLIP
    image_a = load_and_preprocess_image(img1_path)["pixel_values"]
    image_b = load_and_preprocess_image(img2_path)["pixel_values"]

    # Calculate the embeddings for the images using the CLIP model
    with torch.no_grad():
        embedding_a = model.get_image_features(image_a)
        embedding_b = model.get_image_features(image_b)

    # Calculate the cosine similarity between the embeddings
    similarity_score = torch.nn.functional.cosine_similarity(embedding_a, embedding_b)
    return similarity_score.item()

#讀取 logo 與 texture 的實際檔名
logo_files = {f: os.path.splitext(f)[0] for f in os.listdir(logo_dir)}
texture_files = {f: os.path.splitext(f)[0] for f in os.listdir(texture_dir)}

# 儲存結果
results = []

# 讀取 output 資料夾中的結果圖片
for filename in os.listdir(output_dir):
    if filename.startswith("result_") and filename.endswith(".jpg"):
        try:
            # 去掉 "result_" 和 ".jpg"
            base_name = filename[7:-4]

            # 根據已知的 logo 和 texture 名稱來解析
            found_logo = None
            found_texture = None

            for logo_file, logo_name in logo_files.items():
                if base_name.startswith(logo_name + "_"):
                    found_logo = logo_file
                    remaining_part = base_name[len(logo_name) + 1:]  # 去掉 logo 名稱

                    for texture_file, texture_name in texture_files.items():
                        if remaining_part == texture_name+"_":
                            found_texture = texture_file
                            break
                    break

            # 確保找到正確的 logo 和 texture
            if found_logo and found_texture:
                logo_path = os.path.join(logo_dir, found_logo)
                texture_path = os.path.join(texture_dir, found_texture)
                result_path = os.path.join(output_dir, filename)

                # 獲取嵌入向量
                # logo_emb = get_image_embedding(logo_path)
                # texture_emb = get_image_embedding(texture_path)
                # result_emb = get_image_embedding(result_path)

                # 計算餘弦距離
                logo_distance = clip_img_score(result_path, logo_path)
                texture_distance = clip_img_score(result_path, texture_path)
                print(f"{found_logo}_{filename} : {logo_distance}")
                print(f"{found_texture}_{filename} : {texture_distance}")

                results.append([filename, found_logo, found_texture, logo_distance, texture_distance])
            else:
                print(f"無法解析 {filename}，請檢查檔名格式")

        except Exception as e:
            print(f"處理 {filename} 時發生錯誤: {e}")

# 建立 DataFrame
df = pd.DataFrame(results, columns=["Result Filename", "Logo Filename", "Texture Filename", "Logo Distance", "Texture Distance"])

# 計算 logo 與 texture 的總距離
logo_totals = df.groupby("Logo Filename")["Logo Distance"].sum().reset_index()
logo_totals.columns = ["Logo Filename", "Total Logo Distance"]

texture_totals = df.groupby("Texture Filename")["Texture Distance"].sum().reset_index()
texture_totals.columns = ["Texture Filename", "Total Texture Distance"]

# 儲存到 Excel
with pd.ExcelWriter(output_excel) as writer:
    df.to_excel(writer, sheet_name="Distance Results", index=False)
    logo_totals.to_excel(writer, sheet_name="Logo Totals", index=False)
    texture_totals.to_excel(writer, sheet_name="Texture Totals", index=False)

print("計算完成，結果已儲存到 output.xlsx")