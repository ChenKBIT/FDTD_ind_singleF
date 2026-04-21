import sys
import os
import numpy as np
import scipy.ndimage as ndimage
import matplotlib.pyplot as plt
import csv

# 导入你之前修改好的工具包
import fdtd_utils_singleF as utils

# 1. 动态添加 lumapi 路径
lumapi_path = r"D:\Program Files\Lumerical\v241\api\python"
if lumapi_path not in sys.path:
    sys.path.append(lumapi_path)

try:
    import lumapi
except ImportError:
    print("未能找到 lumapi，请检查路径是否正确。")
    sys.exit()

# 🎯 第 1 部分：全局统一参数配置区 (GUI 替代方案)
# 所有需要独立修改的参数都在这里集中管理，无需再深入代码内部寻找
CONFIG = {
    # 1. 核心运行参数
    "num_iters": 120,  # 总迭代次数
    "model_file": "Gauss_model_singleF.fsp",  # 基础模型文件名

    # 2. 空间与网格参数 (必须与 Lumerical 中的 opt_span_xy 和 dx, dy 匹配)
    "nx": 41,  # X方向像素数
    "ny": 41,  # Y方向像素数
    "span_xy": 2e-6,  # 核心优化区跨度 (2.0 um)
    "fdtd_span": 2e-6,
    "opt_span_xy": 3e-6,

    # 3. 物理与光源参数
    "wavelength": 365e-9,  # 工作波长
    "I_th": 0.5,  # 光刻胶曝光阈值
    "A_sigmoid": 10,  # Sigmoid 映射陡峭度

    # 4. 优化器算法参数 (Adam & 形态学)
    "alpha": 0.05,  # 学习率
    "filter_radius": 2.0,  # 高斯滤波半径 (防奇点，建议 1.5 - 2.0)
    "beta_initial": 1.0,  # 初始二值化陡峭度
    "eta": 0.5,  # 投影中心点

    # 5. 数据导出与保存设置
    "export_folder": "Optimization_Results",  # 导出的文件夹名称
    "export_interval": 1,  # 每隔几次迭代保存一次矩阵数据 (设为1则每次都存)
}

# 📁 第 2 部分：初始化数据保存目录
output_dir = CONFIG["export_folder"]
rho_dir = os.path.join(output_dir, "Rho_Matrices")
field_dir = os.path.join(output_dir, "E_Field_Matrices")

# 创建多级文件夹
os.makedirs(rho_dir, exist_ok=True)
os.makedirs(field_dir, exist_ok=True)

# 初始化 FOM 记录文件 (CSV格式，用Excel打开很直观)
fom_log_path = os.path.join(output_dir, "FOM_History.csv")
with open(fom_log_path, mode='w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(["Iteration", "FOM_MSE", "Max_Gradient"]) # 写入表头

# 🎨 第 3 部分：构建目标图案与初始猜想
# =============================================================================
nx, ny = CONFIG["nx"], CONFIG["ny"]

# --- 1. 目标图案 (Target Pattern) ---
target_pattern = np.zeros((nx, ny))
target_pattern[16:18, 10:30] = 1.0  # 竖杠
target_pattern[19:24, 28:30] = 1.0  # 上横杠
target_pattern[19:23, 19:21] = 1.0  # 中横杠
target_pattern[19:24, 10:12] = 1.0  # 下横杠

# --- 2. 初始介电常数分布 (Initial Guess) ---
# 使用“中心开窗 + 灰度底色”策略，引导优化器，防四个角死锁
rho = np.ones((nx, ny)) * 0.9
center_x, center_y = nx // 2, ny // 2
window = 10
rho[center_x-window:center_x+window, center_y-window:center_y+window] = 0.3

# 🖥️ 第 4 部分：初始化实时 GUI 仪表盘 (Matplotlib)
plt.ion()
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 5))
fig.canvas.manager.set_window_title('Nanophotonics Inverse Design Dashboard')
fig.suptitle(f"Topology Optimization Real-time Monitor (λ={CONFIG['wavelength']*1e9:.0f}nm)", fontsize=16, fontweight='bold')
# 子图 1: FOM
line1, = ax1.plot([], [], 'b-o', markersize=4, linewidth=1.5)
ax1.set_title("Objective Function (FOM)")
ax1.set_xlabel("Iteration")
ax1.set_ylabel("Mean Squared Error")
ax1.grid(True, linestyle='--', alpha=0.6)
# 子图 2: 结构图
# 注意: 加入 origin='lower' 和 .T 以对其物理坐标
img2 = ax2.imshow(rho.T, cmap='gray', extent=[-1, 1, -1, 1], origin='lower', vmin=0, vmax=1)
ax2.set_title("Cr Mask Distribution (rho)")
plt.colorbar(img2, ax=ax2, fraction=0.046, pad=0.04)
# 子图 3: 光场图
img3 = ax3.imshow(np.zeros((nx, ny)), cmap='hot', extent=[-1, 1, -1, 1], origin='lower')
ax3.set_title("Normalized E-Field Intensity")
plt.colorbar(img3, ax=ax3, fraction=0.046, pad=0.04)

plt.tight_layout()

# 🚀 第 5 部分：启动 FDTD 与主优化循环
utils.build_base_model(
    opt_span_xy=CONFIG["opt_span_xy"],
    fdtd_span=CONFIG["fdtd_span"],
    span_xy=CONFIG["span_xy"],
    wavelength=CONFIG["wavelength"],
    model_file=CONFIG["model_file"]
)
fdtd = lumapi.FDTD(hide=True)
fdtd.load(CONFIG["model_file"])
fdtd.switchtolayout()

# Adam 优化器状态变量
m_t = np.zeros((nx, ny))
v_t = np.zeros((nx, ny))
beta = CONFIG["beta_initial"]

fom_history = []
# I_ref = None  # 全局基准光强 (防锁死核心变量)

for t in range(1, CONFIG["num_iters"] + 1):

    # 1. 变量映射与结构更新
    rho_tilde, rho_bar = utils.apply_filters(rho, beta, CONFIG["eta"], CONFIG["filter_radius"])
    utils.update_lumerical_material(fdtd, rho_bar, CONFIG["span_xy"])

    # 2. 前向仿真 (TM + TE)
    fdtd.setnamed("source", "enabled", 1)
    fdtd.setnamed("adjoint_source", "enabled", 0)

    try:
        # TM
        fdtd.setnamed("source", "polarization angle", 0)
        fdtd.run()
        E_TM_target = np.nan_to_num(fdtd.getresult("target_monitor", "E")["E"][:, :, 0, 0, 0], nan=0.0)
        E_TM_mask = np.nan_to_num(fdtd.getresult("mask_monitor", "E")["E"][:, :, 0, 0, 0], nan=0.0)
        fdtd.switchtolayout()

        # TE
        fdtd.setnamed("source", "polarization angle", 90)
        fdtd.run()
        E_TE_target = np.nan_to_num(fdtd.getresult("target_monitor", "E")["E"][:, :, 0, 0, 1], nan=0.0)
        E_TE_mask = np.nan_to_num(fdtd.getresult("mask_monitor", "E")["E"][:, :, 0, 0, 1], nan=0.0)

        # 提取坐标字典
        x_arr = np.array(fdtd.getdata("target_monitor", "x")).flatten()
        y_arr = np.array(fdtd.getdata("target_monitor", "y")).flatten()
        z_arr = np.array(fdtd.getdata("target_monitor", "z")).flatten()
        fdtd.switchtolayout()

    except Exception as e:
        print(f"\n[崩溃] 仿真异常: {e}")
        input(">>> FDTD 界面已保留。按回车键结束 Python 进程...")
        break

    # 3. 计算物理误差与伴随源 (Adjoint Source)
    # 取电场的特定分量或模长平方，这里简化为模长
    I_TM = np.abs(E_TM_target) ** 2
    I_TE = np.abs(E_TE_target) ** 2
    I_total = I_TM + I_TE
    I_norm = I_total / max(np.max(I_total), 1.0)

    P_a = 1 / (1 + np.exp(-CONFIG["A_sigmoid"] * (I_norm - CONFIG["I_th"])))
    current_fom = np.mean((P_a - target_pattern) ** 2)
    fom_history.append(current_fom)

    # 4. 计算并注入伴随源
    J_adj_TM = 2 * CONFIG["A_sigmoid"] * (P_a - target_pattern) * (P_a ** 2) * np.exp(
        -CONFIG["A_sigmoid"] * (I_norm - CONFIG["I_th"])) * np.conj(E_TM_target)
    J_adj_TE = 2 * CONFIG["A_sigmoid"] * (P_a - target_pattern) * (P_a ** 2) * np.exp(
        -CONFIG["A_sigmoid"] * (I_norm - CONFIG["I_th"])) * np.conj(E_TE_target)

    fdtd.setnamed("source", "enabled", 0)
    fdtd.setnamed("adjoint_source", "enabled", 1)
    f_freq = 3e8 / CONFIG["wavelength"]

    # 伴随 TM
    utils.inject_custom_adjoint_source(fdtd, "adjoint_source", J_adj_TM, np.zeros_like(J_adj_TM),
                                       np.zeros_like(J_adj_TM), x_arr, y_arr, z_arr, f_freq)
    fdtd.run()
    E_adj_TM_mask_E = fdtd.getresult("mask_monitor", "E")["E"][:, :, 0, 0, 0]
    fdtd.switchtolayout()

    # 伴随 TE
    utils.inject_custom_adjoint_source(fdtd, "adjoint_source", np.zeros_like(J_adj_TE), J_adj_TE,
                                       np.zeros_like(J_adj_TE), x_arr, y_arr, z_arr, f_freq)
    fdtd.run()
    E_adj_TE_mask_E = fdtd.getresult("mask_monitor", "E")["E"][:, :, 0, 0, 1]
    fdtd.switchtolayout()

    # 5. 梯度计算与截断归一化
    # 【防锁死修复】：确保梯度方向正确 (此处为正)
    g_phys = 2 * np.real(E_TM_mask * E_adj_TM_mask_E) + 2 * np.real(E_TE_mask * E_adj_TE_mask_E)

    d_rho_bar = utils.get_filter_derivatives(rho_tilde, beta, CONFIG["eta"])
    g_project = g_phys * d_rho_bar
    g_final = ndimage.gaussian_filter(g_project, sigma=CONFIG["filter_radius"])

    # 【防边缘效应】：冻结边缘 3 圈像素的梯度
    margin = 3
    g_final[0:margin, :] = 0.0
    g_final[-margin:, :] = 0.0
    g_final[:, 0:margin] = 0.0
    g_final[:, -margin:] = 0.0

    # 【防奇点】：99%分位数截断 + 归一化
    clip_val = np.percentile(np.abs(g_final), 99)
    if clip_val > 0:
        g_final = np.clip(g_final, -clip_val, clip_val)
    max_g = np.max(np.abs(g_final))
    if max_g > 1e-8:
        g_final = g_final / max_g
    else:
        g_final = np.zeros_like(g_final)  # 梯度已经极小，停止盲目更新

    # 6. Adam 变量更新
    m_t = CONFIG["alpha"] * m_t + (1 - 0.9) * g_final
    v_t = 0.999 * v_t + (1 - 0.999) * (g_final ** 2)
    m_hat = m_t / (1 - 0.9 ** t)
    v_hat = v_t / (1 - 0.999 ** t)

    rho = rho - CONFIG["alpha"] * m_hat / (np.sqrt(v_hat) + 1e-8)
    rho = np.clip(rho, 0.0, 1.0)

    # 逐渐加深二值化
    if t % 20 == 0 and beta < 64:
        beta *= 2

    # 💾 第 6 部分：数据自动化导出与 GUI 刷新
    # 1. 记录 FOM 日志
    with open(fom_log_path, mode='a', newline='') as f:
        csv.writer(f).writerow([t, current_fom, max_g])

    # 2. 保存每次迭代的矩阵数据 (保存为txt文本，可以直接用Excel/Matlab打开)
    if t % CONFIG["export_interval"] == 0:
        np.savetxt(os.path.join(rho_dir, f"rho_iter_{t:03d}.txt"), rho, fmt="%.4f", delimiter="\t")
        np.savetxt(os.path.join(field_dir, f"E_intensity_iter_{t:03d}.txt"), I_norm, fmt="%.4e", delimiter="\t")

    # 3. 实时刷新 GUI
    line1.set_xdata(range(1, len(fom_history) + 1))
    line1.set_ydata(fom_history)
    ax1.relim()
    ax1.autoscale_view()

    img2.set_data(rho.T)
    img3.set_data(I_norm.T)
    img3.set_clim(0, np.max(I_norm))

    plt.draw()
    plt.pause(0.1)

    print(f"[{t:03d}/{CONFIG['num_iters']}] FOM: {current_fom:.5f} | Max Grad: {max_g:.2e} | Beta: {beta}")

print("\n🎉 逆向设计优化全部完成！数据已保存至 'Optimization_Results' 文件夹。")
plt.ioff()
plt.show()