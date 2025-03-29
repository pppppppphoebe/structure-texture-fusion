import pandas as pd
import matplotlib.pyplot as plt

# 读取两个文件的数据
file1 = './workdir/Sample_179_yn_01_yarn_01_P(30)S(50)R(50)_res_block1_)/laplacian_var.xlsx'
#file1 = './workdir/exp/Sample_41_mcdonald_01_yarn_01_P(37)S(50)R(50)_res_block1_)/laplacian_var.xlsx'
#file2 = './workdir/Sample_359/attn_strength.xlsx'
#file3 = './workdir/Sample_357/attn_strength.xlsx'


# 假设文件的每个 layer 存储在不同的表格中
data1 = pd.read_excel(file1)
#data2 = pd.read_excel(file2)
#data3 = pd.read_excel(file3)
#data4 = pd.read_excel(file4)

# 选择要比较的 layer，例如 Layer_1
# 假设 Layer_1 数据存储在 "Layer_1" 列，2-51 行是第 1 到第 50 步的数据


# layer_range = range(10, 16)
# regex_pattern = f"^({'|'.join(map(str, layer_range))})$"
# layers_data = data1.filter(regex=regex_pattern).iloc[0:50]
# layer_sum = layers_data.sum(axis=1)
# data1['layer_sum'] = layer_sum

layer10 = data1.filter(regex="10$").iloc[0:50]
layer11 = data1.filter(regex="11$").iloc[0:50]
layer12 = data1.filter(regex="12$").iloc[0:50]
layer13 = data1.filter(regex="13$").iloc[0:50]
layer14 = data1.filter(regex="14$").iloc[0:50]
layer15 = data1.filter(regex="15$").iloc[0:50]
#layer_sum = (layer10+layer11+layer12+layer13+layer14+layer15)
#layer_sum = layer10.add(layer11).add(layer12).add(layer13).add(layer14).add(layer15)
layer_sum = data1[["Col-10", "Col-11", "Col-12", "Col-13", "Col-14", "Col-15"]].sum(axis=1)
#print(layer_sum)
#layer_sum = layer_sum.sum(axis=0)
#layer1_file4 = data4.iloc[0:50]["Layer_1"]

# 创建步数 (step) 序列
steps = range(1, 51)

# 绘制比较图表
plt.figure(figsize=(10, 6))
#plt.plot(steps, layer10, label="Layer_10", marker='o')
#plt.plot(steps, layer11, label="Layer_11", marker='o')
#plt.plot(steps, layer12, label="Layer_12", marker='o')
#plt.plot(steps, layer13, label="Layer_13", marker='o')
#plt.plot(steps, layer14, label="Layer_14", marker='o')
#plt.plot(steps, layer15, label="Layer_15", marker='o')
plt.plot(steps, layer_sum, label="Layer_1015", marker='o')

plt.xlabel("Step")
plt.ylabel("laplacian_var_value")
#plt.ylim(0, 1)
plt.title("")
plt.legend()
plt.grid(True)
plt.show()