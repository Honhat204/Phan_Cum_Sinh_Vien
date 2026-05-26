import os
import time
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

from openpyxl import load_workbook
from openpyxl.drawing.image import Image

# =========================================================
# STYLE BIỂU ĐỒ
# =========================================================

plt.style.use("ggplot")

# =========================================================
# ĐỌC FILE EXCEL
# =========================================================

file_path = "TỔNG HỢP ĐIỂM K58KTP.xlsx"

df = pd.read_excel(file_path, header=None)

print("========== KIỂM TRA DỮ LIỆU ==========")
print(df.head())

# =========================================================
# CẤU TRÚC FILE
# =========================================================
# Dòng 0 : Tiêu đề
# Dòng 1 : MSSV
# Dòng 2 : Họ tên
# Dòng 3 : STT
# Dòng 4 : Trống
# Dòng 5 trở đi : Điểm các môn
# =========================================================

# =========================================================
# LẤY MSSV VÀ HỌ TÊN
# =========================================================

mssv = df.iloc[1, 4:].values
ho_ten = df.iloc[2, 4:].values

# =========================================================
# LẤY TÊN MÔN HỌC
# =========================================================

mon_hoc = df.iloc[5:, 1].values

# =========================================================
# LẤY DỮ LIỆU ĐIỂM
# =========================================================

data = df.iloc[5:, 4:].T

# đặt tên cột
data.columns = mon_hoc

# ép kiểu string
data.columns = data.columns.astype(str)

# =========================================================
# XỬ LÝ DỮ LIỆU
# =========================================================

# chuyển sang số
data = data.apply(pd.to_numeric, errors='coerce')

# thay NaN bằng 0
data = data.fillna(0)

# =========================================================
# TÍNH ĐIỂM TRUNG BÌNH
# =========================================================

data["Điểm TB"] = data.mean(axis=1)

# =========================================================
# CHUẨN HÓA DỮ LIỆU
# =========================================================

scaler = StandardScaler()

data_scaled = scaler.fit_transform(
    data.drop(columns=["Điểm TB"])
)

# =========================================================
# KMEANS
# =========================================================

kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

clusters = kmeans.fit_predict(data_scaled)

# =========================================================
# THÊM THÔNG TIN
# =========================================================

data["Cum"] = clusters

data["MSSV"] = mssv

data["Họ tên"] = ho_ten

data["STT"] = range(1, len(data) + 1)

# =========================================================
# ĐỔI TÊN NHÓM THEO ĐIỂM TB
# =========================================================

cluster_mean = data.groupby("Cum")["Điểm TB"].mean()

sorted_clusters = cluster_mean.sort_values().index.tolist()

mapping = {
    sorted_clusters[0]: "Yếu",
    sorted_clusters[1]: "Khá",
    sorted_clusters[2]: "Giỏi"
}

data["Tên nhóm"] = data["Cum"].map(mapping)

# reset index tránh lỗi PCA
data = data.reset_index(drop=True)

# =========================================================
# IN KẾT QUẢ
# =========================================================

print("\n========== KẾT QUẢ PHÂN CỤM ==========\n")

for group_name in ["Giỏi", "Khá", "Yếu"]:

    print(f"\n===== NHÓM {group_name} =====")

    group = data[data["Tên nhóm"] == group_name]

    for index, row in group.iterrows():

        print(
            "STT:", row["STT"],
            "| MSSV:", row["MSSV"],
            "| Họ tên:", row["Họ tên"],
            "| Điểm TB:", round(row["Điểm TB"], 2)
        )

# =========================================================
# XUẤT FILE EXCEL
# =========================================================

ket_qua = data[[
    "STT",
    "MSSV",
    "Họ tên",
    "Điểm TB",
    "Tên nhóm"
]]

# đổi tên cột
ket_qua.columns = [
    "STT",
    "MSSV",
    "Họ tên",
    "Điểm TB",
    "Cụm"
]

output_excel = "ket_qua_phan_cum.xlsx"

ket_qua.to_excel(
    output_excel,
    index=False
)

print("\nĐã xuất file Excel")

# =========================================================
# PCA GIẢM CHIỀU
# =========================================================

pca = PCA(n_components=2)

pca_data = pca.fit_transform(data_scaled)

x = pca_data[:, 0]
y = pca_data[:, 1]

# =========================================================
# ĐẾM SỐ LƯỢNG NHÓM
# =========================================================

so_luong_nhom = data["Tên nhóm"].value_counts()

# =========================================================
# BIỂU ĐỒ 1: KMEANS
# =========================================================

plt.figure(figsize=(12, 8))

colors = {
    "Yếu": "red",
    "Khá": "blue",
    "Giỏi": "green"
}

for group_name in ["Yếu", "Khá", "Giỏi"]:

    group = data[data["Tên nhóm"] == group_name]

    idx = group.index.to_numpy()

    plt.scatter(
        x[idx],
        y[idx],
        color=colors[group_name],
        s=150,
        edgecolors="black",
        label=group_name
    )

plt.title(
    "PHÂN CỤM KMEANS",
    fontsize=20,
    fontweight="bold"
)

plt.xlabel("PCA 1")
plt.ylabel("PCA 2")

plt.legend()

plt.grid(True)

plt.tight_layout()

plt.savefig("bieudo_kmeans.png")

time.sleep(1)

plt.close()

print("Đã lưu biểu đồ KMeans")

# =========================================================
# BIỂU ĐỒ 2: BIỂU ĐỒ CỘT
# =========================================================

plt.figure(figsize=(10, 7))

bar_colors = ["green", "blue", "red"]

plt.bar(
    so_luong_nhom.index,
    so_luong_nhom.values,
    color=bar_colors
)

plt.title(
    "SỐ LƯỢNG SINH VIÊN MỖI NHÓM",
    fontsize=20,
    fontweight="bold"
)

plt.xlabel("Nhóm", fontsize=12)
plt.ylabel("Số lượng", fontsize=12)

plt.grid(True, linestyle="--", alpha=0.5)

plt.tight_layout()

plt.savefig("bieudo_cot.png")

time.sleep(1)

plt.close()

print("Đã lưu biểu đồ cột")

# =========================================================
# KIỂM TRA ẢNH
# =========================================================

print(os.path.exists("bieudo_kmeans.png"))
print(os.path.exists("bieudo_cot.png"))

# =========================================================
# CHÈN ẢNH VÀO EXCEL
# =========================================================

wb = load_workbook(output_excel)

ws = wb.active

print("ĐANG CHÈN ẢNH...")

# =========================================================
# ẢNH 1: KMEANS
# =========================================================

img1 = Image("bieudo_kmeans.png")

img1.width = 850
img1.height = 550

ws.add_image(img1, "H2")

# =========================================================
# ẢNH 2: BIỂU ĐỒ CỘT
# =========================================================

img2 = Image("bieudo_cot.png")

img2.width = 600
img2.height = 400

ws.add_image(img2, "H40")

# =========================================================
# LƯU FILE
# =========================================================

wb.save(output_excel)

wb.close()

print("\nĐã chèn biểu đồ vào Excel")

print("\n===================================")
print("HOÀN THÀNH CHƯƠNG TRÌNH")
print("FILE:", output_excel)
print("===================================")