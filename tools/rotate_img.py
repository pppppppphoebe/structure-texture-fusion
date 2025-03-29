from PIL import Image
import os

def rotate_image(image_path, output_dir, angles):
    """
    将图片旋转多个角度并保存。

    参数:
    image_path (str): 输入图片的路径。
    output_dir (str): 保存旋转后图片的输出目录。
    angles (list): 要旋转的角度列表（例如 [45, 90, 180]）。
    """
    # 打开图像
    image = Image.open(image_path)

    # 确保输出目录存在
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # 获取图片名称和扩展名
    image_name = os.path.splitext(os.path.basename(image_path))[0]

    # 遍历每个角度并保存旋转后的图片
    for angle in angles:
        # 旋转图片
        rotated_image = image.rotate(angle, expand=False)  # expand=True 保证旋转后图片不会被裁剪

        # 保存旋转后的图片
        output_path = os.path.join(output_dir, f"{image_name}_rotated_{angle}.png")
        rotated_image.save(output_path)

        print(f"图片旋转 {angle} 度并保存为: {output_path}")

# 示例使用
image_path = "./images/refs/yarn_skin.jpg"  # 输入图片的路径
output_dir = "rotated_images"  # 输出目录
angles = [45,90,135]  # 要旋转的角度列表

rotate_image(image_path, output_dir, angles)