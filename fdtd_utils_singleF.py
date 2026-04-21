import sys
import numpy as np
import scipy.ndimage as ndimage

# 1. 动态添加 lumapi 路径 (请根据你的实际安装路径修改)
lumapi_path = r"D:\Program Files\Lumerical\v241\api\python"
if lumapi_path not in sys.path:
    sys.path.append(lumapi_path)

try:
    import lumapi
except ImportError:
    print("未能找到 lumapi，请检查路径是否正确。")
    sys.exit()

# ==========================================
# 定义形态学处理函数
# ==========================================
def apply_filters(rho, beta, eta, filter_radius):
    # 1. 密度滤波 (高斯平滑)
    rho_tilde = ndimage.gaussian_filter(rho, sigma=filter_radius)
    # 2. 投影滤波 (tanh二值化)
    numerator = np.tanh(beta * eta) + np.tanh(beta * (rho_tilde - eta))
    denominator = np.tanh(beta * eta) + np.tanh(beta * (1 - eta))
    rho_bar = numerator / denominator
    return rho_tilde, rho_bar


def get_filter_derivatives(rho_tilde, beta, eta):
    # 计算投影函数的导数 (根据链式法则)
    denominator = np.tanh(beta * eta) + np.tanh(beta * (1 - eta))
    d_rho_bar = beta * (1 - np.tanh(beta * (rho_tilde - eta)) ** 2) / denominator
    return d_rho_bar


def update_lumerical_material(fdtd, rho_bar, span_xy):
    n_air = 1.0
    eps_cr = -8.55 + 8.96j
    n_cr = np.sqrt(eps_cr)
    n_matrix = n_air + rho_bar * (n_cr - n_air)
    nx, ny = rho_bar.shape  # 这里会自动变成 41, 41

    # 强行转换为列向量
    half_span = span_xy / 2.0
    x = np.linspace(-half_span, half_span, nx).reshape(-1, 1)
    y = np.linspace(-half_span, half_span, ny).reshape(-1, 1)
    z = np.array([120e-9, 160e-9]).reshape(-1, 1)

    # 扩充为 NxMx2 的三维体积矩阵
    n_matrix_3d = np.repeat(n_matrix[:, :, np.newaxis], 2, axis=2)

    fdtd.putv("x_coords", x)
    fdtd.putv("y_coords", y)
    fdtd.putv("z_coords", z)
    fdtd.putv("n_matrix", n_matrix_3d)

    fdtd.eval('select("mask_import"); out = importnk2(n_matrix, x_coords, y_coords, z_coords);')


def inject_custom_adjoint_source(fdtd, source_name, J_x, J_y, J_z, x, y, z, f):
    """
    将计算得到的伴随场/电流密度注入到 FDTD 的 Import Source 中。
    参数:
    - fdtd: lumapi.FDTD 实例
    - source_name: 字符串, FDTD 中 Import Source 对象的名称 (例如 "adjoint_source")
    - J_x, J_y, J_z: NumPy 数组, 伴随源的三个电场极化分量。
                     注意：它们的维度必须严格为 (Nx, Ny, Nz, Nf)
    - x, y, z: NumPy 1D 数组, 空间坐标向量
    - f: 浮点数, 光源频率 (例如 c/365e-9)
    """
    # ---------------------------------------------------------
    # 1. 维度校验与转换 (极其重要)
    # ---------------------------------------------------------
    # FDTD 强制要求输入的场矩阵是 4 维的：(x, y, z, f)
    # 如果你的系统是 2.5D (z 只有一个平面)，且是单频，NumPy 的 shape 必须是 (Nx, Ny, 1, 1)
    if J_x.ndim == 2:
        J_x = J_x[:, :, np.newaxis, np.newaxis]
        J_y = J_y[:, :, np.newaxis, np.newaxis]
        J_z = J_z[:, :, np.newaxis, np.newaxis]
    elif J_x.ndim == 3:
        J_x = J_x[:, :, :, np.newaxis]
        J_y = J_y[:, :, :, np.newaxis]
        J_z = J_z[:, :, :, np.newaxis]

    # ---------------------------------------------------------
    # 2. 物理设定：构建磁场 H (触发"全空间"伴随)
    # ---------------------------------------------------------
    # 将 H 场全部设为 0。
    # 物理意义：根据等效原理，只注入电场 E (或电流 J) 而不注入磁场 H，
    # 会形成一个纯电偶极子式的辐射源。它会同时向 +z (掩模) 和 -z (基底) 辐射。
    # 这完美契合了论文中 Note 8 强调的“全空间伴随法 (Full-space adjoint)”的核心要求！
    H_zero = np.zeros_like(J_x)

    # ---------------------------------------------------------
    # 3. 将 Python 变量推送到 FDTD 的工作区内存
    # ---------------------------------------------------------
    fdtd.putv("x_coord", x)
    fdtd.putv("y_coord", y)
    fdtd.putv("z_coord", z)
    fdtd.putv("f_coord", np.array([f]))

    fdtd.putv("Ex_data", J_x)
    fdtd.putv("Ey_data", J_y)
    fdtd.putv("Ez_data", J_z)

    fdtd.putv("Hx_data", H_zero)
    fdtd.putv("Hy_data", H_zero)
    fdtd.putv("Hz_data", H_zero)

    # ---------------------------------------------------------
    # 4. 使用 Lumerical 底层脚本语言打包 Dataset 并注入
    # ---------------------------------------------------------
    # 构建 Lumerical 脚本字符串
    script = f"""
    # 1. 创建标准的直线网格数据集
    EM = rectilineardataset("adjoint_field", x_coord, y_coord, z_coord);

    # 2. 添加频率参数
    EM.addparameter("f", f_coord);

    # 3. 挂载 E 场和 H 场的三维数据
    EM.addattribute("E", Ex_data, Ey_data, Ez_data);
    EM.addattribute("H", Hx_data, Hy_data, Hz_data);

    # 4. 选中 Import Source 对象，并将数据集强行灌入
    select("{source_name}");
    importdataset(EM);
    """

    # 执行脚本
    fdtd.eval(script)
    print(f"伴随源已成功注入到 {source_name}。")


def build_base_model(opt_span_xy, fdtd_span, span_xy, wavelength, model_file):
    print("正在启动 Lumerical FDTD 引擎...")
    fdtd = lumapi.FDTD(hide=False)

    # 物理参数定义
    um = 1e-6
    nm = 1e-9

    print("1. 构建物理几何结构...")
    # ---------------------------------------------------------
    # 1. 物理层堆叠 (自下而上)
    # ---------------------------------------------------------
    # Si 基底 (z: -1um 到 0)
    fdtd.addrect()
    fdtd.set("name", "Si_substrate")
    fdtd.set("x span", span_xy)
    fdtd.set("y span", span_xy)
    fdtd.set("z min", -1 * um)
    fdtd.set("z max", 0)
    fdtd.set("material", "Si (Silicon) - Palik")
    fdtd.set("alpha", 0.3)  # 设置透明度方便观察

    # Ag 银膜 (z: 0 到 70nm)
    fdtd.addrect()
    fdtd.set("name", "Ag_layer")
    fdtd.set("x span", span_xy)
    fdtd.set("y span", span_xy)
    fdtd.set("z min", 0)
    fdtd.set("z max", 70 * nm)
    fdtd.set("material", "Ag (Silver) - Palik (0-2um)")

    # Photoresist 光刻胶 (z: 70nm 到 100nm)
    fdtd.addrect()
    fdtd.set("name", "Photoresist")
    fdtd.set("x span", span_xy)
    fdtd.set("y span", span_xy)
    fdtd.set("z min", 70 * nm)
    fdtd.set("z max", 100 * nm)
    fdtd.set("material", "<Object defined dielectric>")
    fdtd.set("index", np.sqrt(2.59))
    fdtd.set("override mesh order from material database", 1)
    fdtd.set("mesh order", 3)

    # SiO2 顶部基底 (z: 160nm 到 1um)
    fdtd.addrect()
    fdtd.set("name", "SiO2_substrate")
    fdtd.set("x span", span_xy)
    fdtd.set("y span", span_xy)
    fdtd.set("z min", 160 * nm)
    fdtd.set("z max", 1 * um)
    fdtd.set("material", "SiO2 (Glass) - Palik")
    fdtd.set("alpha", 0.3)

    print("2. 创建拓扑优化 Import 占位符...")

    dummy_x = np.linspace(-1e-6, 1e-6, 2).reshape(-1, 1)
    dummy_y = np.linspace(-1e-6, 1e-6, 2).reshape(-1, 1)
    dummy_z = np.array([120e-9, 160e-9]).reshape(-1, 1)
    dummy_index = np.ones((2, 2, 2), dtype=complex) * 1.0

    fdtd.addimport()
    fdtd.set("name", "mask_import")
    fdtd.set("x", 0.0)
    fdtd.set("y", 0.0)
    fdtd.set("z", 140e-9)

    fdtd.putv("x_coords", dummy_x)
    fdtd.putv("y_coords", dummy_y)
    fdtd.putv("z_coords", dummy_z)
    fdtd.putv("n_matrix", dummy_index)

    fdtd.eval('out = importnk2(n_matrix, x_coords, y_coords, z_coords);')

    print("3. 设置 FDTD 求解区与高精度网格...")
    # ---------------------------------------------------------
    # 3. FDTD 仿真区域与网格
    # ---------------------------------------------------------
    fdtd.addfdtd()
    fdtd.set("dimension", "3D")
    fdtd.set("x span", fdtd_span)
    fdtd.set("y span", fdtd_span)
    fdtd.set("z min", -200 * nm)
    fdtd.set("z max", 600 * nm)
    # 边界条件：横向周期性(或PML)，纵向PML
    fdtd.set("x min bc", "PML")
    fdtd.set("x max bc", "PML")
    fdtd.set("y min bc", "PML")
    fdtd.set("y max bc", "PML")
    fdtd.set("z min bc", "PML")
    fdtd.set("z max bc", "PML")

    # 1. 降低时间步长安全因子 (Courant Stability Factor)
    # 默认是 0.99，对于包含复杂金属和极细网格的微腔，必须降到 0.9 甚至 0.8
    fdtd.set("dt stability factor", 0.8)
    # 2. 增加 PML 吸收层的厚度
    # 防止高 Q 值腔体溢出的能量在边界反射回来引发发散，默认是 8 层，增加到 12 层或以上
    fdtd.set("pml layers", 12)
    # 3. 延长最大仿真时间
    # FP 腔里的光场衰减很慢，如果时间太短还没衰减完就被掐断，数据也会不准确
    fdtd.set("simulation time", 3000e-15)  # 设为 3000 飞秒

    # 添加高精度覆盖网格 (Override Mesh)
    fdtd.addmesh()
    fdtd.set("name", "high_res_mesh")
    fdtd.set("x span", opt_span_xy)
    fdtd.set("y span", opt_span_xy)
    fdtd.set("z min", 0 * nm)
    fdtd.set("z max", 160 * nm)  # 覆盖从银膜到底部基底
    fdtd.set("dx", 50 * nm)
    fdtd.set("dy", 50 * nm)
    fdtd.set("dz", 10 * nm)

    print("4. 设置正向与伴随光源...")
    # ---------------------------------------------------------
    # 4. 光源设置
    # ---------------------------------------------------------
    # 正向高斯光源 (365nm)
    fdtd.addgaussian()
    fdtd.set("name", "source")
    fdtd.set("injection axis", "z-axis")
    fdtd.set("direction", "Backward")  # 向下照射
    fdtd.set("x", 0.0)
    fdtd.set("y", 0.0)
    fdtd.set("z", 300 * nm)
    fdtd.set("center wavelength", wavelength)

    # 设置束腰半径 (Waist Radius)。假设优化区域为 2um，设置 0.8um ~ 1.0um 比较合适
    fdtd.set("waist radius w0", 1.0 * um)

    # 伴随源 Import 占位符
    fdtd.addimportedsource()
    fdtd.set("name", "adjoint_source")
    #fdtd.set("x span", opt_span_xy)
    #fdtd.set("y span", opt_span_xy)
    #fdtd.set("z", 85 * 1e-9)  # 光刻胶中心
    fdtd.set("enabled", 0)  # 初始状态设为关闭

    print("5. 放置场监视器...")
    # ---------------------------------------------------------
    # 5. 监视器设置
    # ---------------------------------------------------------
    # 目标平面监视器 (在光刻胶中心)
    fdtd.addpower()
    fdtd.set("name", "target_monitor")
    fdtd.set("monitor type", "2D Z-normal")
    fdtd.set("x span", opt_span_xy)
    fdtd.set("y span", opt_span_xy)
    fdtd.set("z", 85 * nm)
    fdtd.setnamed("target_monitor", "override global monitor settings", 1)  # 先开启覆盖全局设置
    fdtd.setnamed("target_monitor", "frequency points", 1)  # 正确的属性名是 frequency points

    # 掩模平面监视器 (在掩模层中心)
    fdtd.addpower()
    fdtd.set("name", "mask_monitor")
    fdtd.set("monitor type", "2D Z-normal")
    fdtd.set("x span", opt_span_xy)
    fdtd.set("y span", opt_span_xy)
    fdtd.set("z", 140 * nm)
    fdtd.setnamed("mask_monitor", "override global monitor settings", 1)
    fdtd.setnamed("mask_monitor", "frequency points", 1)

    # ---------------------------------------------------------
    # 6. 保存模型
    # ---------------------------------------------------------
    fdtd.save(model_file)
    print(f"\n模型建立完毕并已保存为: {model_file}")
    # print("你可以直接在后续的逆向设计主循环代码中加载此文件了！")