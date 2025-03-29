import pandas as pd
import matplotlib.pyplot as plt

# 读取两个文件的数据
file1 = 'new/Sample_213_reebok_e5/sharpness_reebok_1.xlsx'
# file2 = './workdir/Sample_359/attn_strength.xlsx'
# file3 = './workdir/Sample_357/attn_strength.xlsx'
#file4 = './workdir/Sample_351/attn_strength.xlsx'
#file1 = './workdir/Sample_345/ssim_logo.xlsx'
#file2 = './workdir/Sample_349/ssim_logo.xlsx'
#file3 = './workdir/Sample_348/ssim_logo.xlsx'
#file4 = './workdir/Sample_344/attn_strength.xlsx'

#334/336/335
#337/338/339
#345/346/347
#349/350/351
#353/354/355
#357/359/360



# 假设文件的每个 layer 存储在不同的表格中
data1 = pd.read_excel(file1)
#data2 = pd.read_excel(file2)
#data3 = pd.read_excel(file3)
#data4 = pd.read_excel(file4)

# 选择要比较的 layer，例如 Layer_1
# 假设 Layer_1 数据存储在 "Layer_1" 列，2-51 行是第 1 到第 50 步的数据

layer1_file1 = data1.iloc[0:50]["total"]  # 选择 2~51 行的数据data1.iloc[1:51]["Value"]
#layer1_file1 = data1.iloc[0:50][[0,1,2,3]].sum(axis=1)  # 选择 2~51 行的数据data1.iloc[1:51]["Value"]
#layer1_file2 = data2.iloc[0:50]["Layer_1"]
#layer1_file3 = data3.iloc[0:50]["Layer_1"]
#layer1_file4 = data4.iloc[0:50]["Layer_1"]

# 创建步数 (step) 序列
steps = range(1, 51)

# 绘制比较图表
plt.figure(figsize=(10, 6))
plt.plot(steps, layer1_file1, marker='o')
# plt.plot(steps, layer1_file2, label="File 2 - Layer_1", marker='o')
# plt.plot(steps, layer1_file3, label="File 3 - Layer_1", marker='o')
#plt.plot(steps, layer1_file4, label="File 4 - Layer_1", marker='o')
plt.xlabel("Step")
plt.ylabel("sharpness")
#plt.ylim(0, 1)
plt.title("Logo Attention sharpness sum (in Unet Decoder Block)")
plt.legend()
plt.grid(True)
plt.show()