from Module import PV_Ana
from CANN_ser import CANN1D_STP_single
import numpy as np
import brainpy.math as bm
import brainpy as bp
import os
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d

# --- 1. 设置路径与环境 ---
base_path = os.path.join('Pics', 'Postcue_within_STD')
os.makedirs(base_path, exist_ok=True)

bm.set_dt(0.005)
dt = bp.share['dt']

# --- 2. 空间与网络参数 ---
num = 100  # 神经元数量
x_space = np.linspace(-np.pi / 2, np.pi / 2, num, endpoint=False)
x_degrees = np.degrees(x_space) # 转换为角度用于绘图

tau = 0.01
tau_d = 3
tau_f = 0.3
U = 0.5
J0 = 0.13
k = 0.0018
a = 0.5
A_enc = 20
a_enc = 0.3
A_res = 2.5
a_res = 0.4

# --- 3. 时间参数 ---
S1_delay = 1
S2_delay = 3.4
recall_time = 0.5
ITI = 1.

dur1, dur2, dur3, dur4, dur5, dur6 = 0.5, S1_delay, 0.5, S2_delay, recall_time, ITI
duration = dur1 + dur2 + dur3 + dur4 + dur5 + dur6

# --- 4. 初始化网络与分析器 ---
cann = CANN1D_STP_single(num=num, tau=tau, tau_d=tau_d, tau_f=tau_f, U=U,
                  k=k, J0=J0, a=a,
                  A_enc=A_enc, a_enc=a_enc, A_res=A_res, a_res=a_res,
                  mu=0, mu_enc=0, mu_res=0)

pv_ana = PV_Ana(num, a, x_min=-np.pi/2, x_max=np.pi/2)

# --- 5. 定义刺激位置 ---
# S1 设为 -30 度，S2 设为 0 度
pos_s1 = -30.0 * np.pi / 180 
pos_s2 = 0 * np.pi / 180 

I_S1 = cann.get_stimulus_by_pos(pos_s1, A=cann.A_enc, a=cann.a_enc)
I_S2 = cann.get_stimulus_by_pos(pos_s2, A=cann.A_enc, a=cann.a_enc)
I_recall = cann.get_stimulus_by_pos(pos_s2, A=cann.A_res, a=cann.a_res)

I = bp.inputs.section_input(values=[I_S1, 0., I_S2, 0., 0., 0., 0.],
                            durations=[dur1, dur2, dur3, dur4, dur5, dur6, 1.],
                            return_length=False)

# --- 6. 运行仿真 ---
print("Running simulation...")
runner = bp.DSRunner(cann, inputs=['input', I, 'iter'], monitors=['u', 'x'])
runner.run(duration + 1)
print("Simulation finished.")

# --- 7. 数据处理与平滑 ---
# 计算 S2 延迟期结束后的时间点
idx = int((dur1 + dur2 + dur3 + dur4) / dt)

# 计算 Q (Effective Input)
Q_raw = np.mean(runner.mon['x'][idx : idx+50], axis=0) * np.mean(runner.mon['u'][idx : idx+50], axis=0)

# 对 Q 进行预平滑 (针对 num=100, sigma=2 效果较好)
Q_smooth = gaussian_filter1d(Q_raw, sigma=2.0, mode='wrap')

# 计算漂移速度
drift_field = np.zeros_like(x_space)
for j, theta in enumerate(x_space):
    drift_field[j] = pv_ana.drift_velocity(Q_smooth, theta)

# 对结果曲线再次平滑，消除导数计算带来的微小锯齿
drift_field_final = gaussian_filter1d(drift_field, sigma=1.5, mode='wrap')

## --- 8. 绘图 (优化出版级风格 - 最大化视图) ---
# 设置全局字体参数以确保一致性 (可选，但推荐)
plt.rcParams.update({
    'font.size': 14,
    'axes.labelsize': 16,
    'axes.titlesize': 18,
    'xtick.labelsize': 14,
    'ytick.labelsize': 14,
    'legend.fontsize': 13,
    'axes.linewidth': 1.5,
    'xtick.major.width': 1.5,
    'ytick.major.width': 1.5,
    'xtick.major.size': 6,
    'ytick.major.size': 6,
    'font.family': 'sans-serif', # 使用无衬线字体通常在屏幕和幻灯片上更清晰
    'mathtext.fontset': 'stix', # 使用更美观的数学字体
})

# 1. 显著增加画布尺寸以"最大化图像"
fig, ax = plt.subplots(figsize=(8, 5))

# (1) 绘制零线 (稍微加粗)
ax.axhline(0, color='gray', linestyle=':', linewidth=1.5, alpha=0.6)

# (2) 绘制漂移速度曲线 (显著加粗线条以突出显示)
# 使用略微更鲜艳的蓝色
ax.plot(x_degrees, drift_field_final, linewidth=4.0, alpha=0.95, color='#1f77b4', label='Drift Velocity')

# (3) 标注 S1 (N trial) - 黑色 (加粗)
ax.axvline(x=np.degrees(pos_s1), color='#111111', linestyle='--', linewidth=2.0,
           label=f'S1 (N trial): {np.degrees(pos_s1):.0f}$\degree$')

# (4) 标注 S2 (N-1 trial) - 橙色 (加粗)
ax.axvline(x=np.degrees(pos_s2), color='#ff7f0e', linestyle='--', linewidth=2.0,
           label=f'S2 (N-1 trial): {np.degrees(pos_s2):.0f}$\degree$')

# 设置坐标轴标签 (使用更明确的标签)
ax.set_xlabel(r'Position ($\degree$)')
# 假设漂移速度单位是 rad/s 或 similar，如果知道具体单位最好加上
ax.set_ylabel(r'Drift Velocity (arbitrary units)')

# 设置刻度范围和位置
ax.set_xlim(-90, 90)
ax.set_xticks(np.arange(-90, 91, 30))

# 美化边框 (去右上)
ax.spines['right'].set_color('none')
ax.spines['top'].set_color('none')

# 添加淡雅的垂直网格，帮助辅助对齐位置
ax.xaxis.grid(True, linestyle='-', which='major', color='lightgrey', alpha=0.5)

# 添加图例 (字体已通过rcParams全局设置变大，frameon=False保持简洁)
# bbox_to_anchor 用于微调图例位置，使其不遮挡曲线关键部分
ax.legend(frameon=False, loc='upper left', bbox_to_anchor=(0.01, 0.99))

plt.tight_layout()

# --- 保存为 .png ---
# 使用更高的 dpi (例如 450 或 600) 可以获得极高质量的出版级图像
save_file = os.path.join(base_path, "Drift_Double_Stimulus_Maximized.png")
plt.savefig(save_file, format="png", dpi=450, bbox_inches='tight')
print(f"Figure saved to: {save_file}")
plt.show()

# ... (前接你提供的代码中的 "--- 8. 绘图 ..." 部分) ...

# plt.show() # 如果在脚本运行，第一个 plt.show() 可能会阻塞，可以注释掉，最后统一 show

# ... (保留你代码的前面部分，直接替换 "--- 9. 新增绘图" 及其之后的内容) ...

# ==========================================
# --- 9. 新增绘图：0点附近放大视图 (Zoomed In) ---
# ==========================================
print("Generating zoomed-in plot...")

# 1. 创建画布
fig_zoom, ax_zoom = plt.subplots(figsize=(8, 5))

# 2. 绘制基础元素
# 零线
ax_zoom.axhline(0, color='gray', linestyle=':', linewidth=1.5, alpha=0.6)

# 漂移速度曲线
ax_zoom.plot(x_degrees, drift_field_final, linewidth=4.0, alpha=0.95, color='#1f77b4', label='Drift Velocity')

# 标注 S2 位置
ax_zoom.axvline(x=np.degrees(pos_s2), color='#ff7f0e', linestyle='--', linewidth=2.0,
           label=f'S2: {np.degrees(pos_s2):.0f}$\degree$')

# 3. --- 关键修改：调整坐标轴范围与刻度 ---

# (A) 设置 X 轴范围与刻度
zoom_span = 10  # 修改：将视野设为 +/- 10 度，比 5 度更能看清趋势
tick_step = 2   # 修改：刻度步长设为 2 度 (即显示 -10, -8, ..., 0, ..., 8, 10)

ax_zoom.set_xlim(-zoom_span, zoom_span)
ax_zoom.set_xticks(np.arange(-zoom_span, zoom_span + 1, tick_step))

# (B) 动态设置 Y 轴范围 (Smart Auto-scaling)
# 说明：为了防止 Y 轴因为 S1 处的巨大漂移而被拉得太长，
# 我们只根据当前 X 轴视野内的数据来决定 Y 轴的高度。
mask = (x_degrees >= -zoom_span) & (x_degrees <= zoom_span)
y_local_data = drift_field_final[mask]

if len(y_local_data) > 0:
    y_min, y_max = y_local_data.min(), y_local_data.max()
    y_range = y_max - y_min
    if y_range == 0: y_range = 0.01 # 防止数据全为0导致报错
    # 上下各留 10% 的余量
    pad = y_range * 0.1
    ax_zoom.set_ylim(y_min - pad, y_max + pad)
    print(f"Zoom Y-axis limits set to: [{y_min - pad:.4f}, {y_max + pad:.4f}]")

# 4. 标签与美化
ax_zoom.set_xlabel(r'Position ($\degree$) - Zoomed')
ax_zoom.set_ylabel(r'Drift Velocity (arbitrary units)')

# 美化边框
ax_zoom.spines['right'].set_color('none')
ax_zoom.spines['top'].set_color('none')

# 添加精细网格
ax_zoom.xaxis.grid(True, linestyle='-', which='major', color='lightgrey', alpha=0.5)
ax_zoom.yaxis.grid(True, linestyle=':', which='major', color='lightgrey', alpha=0.5)

# 图例 (放在左上角或根据曲线位置自动调整，'best' 可能会比较慢但通常较准)
ax_zoom.legend(frameon=False, loc='upper left', fontsize=12)

plt.tight_layout()

# --- 保存图片 ---
save_file_zoom = os.path.join(base_path, "Drift_Double_Stimulus_Zoomed_Refined.png")
plt.savefig(save_file_zoom, format="png", dpi=450, bbox_inches='tight')
print(f"Zoomed figure saved to: {save_file_zoom}")

plt.show()

# ... (前接你的绘图代码) ...

# ==========================================
# --- 9. 保存数据为 CSV ---
# ==========================================

# 定义 CSV 文件保存路径
csv_file_path = os.path.join(base_path, "Drift_Field_Data.csv")

# 准备要保存的数据
# 我们保存三列：
# 1. 位置 (弧度) - Position (Radians)
# 2. 位置 (角度) - Position (Degrees)
# 3. 漂移速度 - Drift Velocity
data_to_save = np.column_stack((x_space, x_degrees, drift_field_final))

# 定义 CSV 表头
header_txt = "Position_Radians,Position_Degrees,Drift_Velocity"

# 保存文件
# fmt='%.6f' 保留6位小数，delimiter=',' 使用逗号分隔
np.savetxt(csv_file_path, data_to_save, delimiter=",", header=header_txt, comments='', fmt='%.6f')

print(f"Data saved successfully to: {csv_file_path}")

# plt.show()

#get data of A and D
cann_new = CANN1D_STP_single(num=num, tau=tau, tau_d=tau_d, tau_f=tau_f, U=U,
                  k=k, J0=J0, a=a,
                  A_enc=A_enc, a_enc=a_enc, A_res=A_res, a_res=a_res,
                  mu=0, mu_enc=0, mu_res=0)

I = bp.inputs.section_input(values=[I_S1, 0., I_S2, 0., I_recall, 0.],
                            durations=[dur1, dur2, dur3, dur4, dur5, dur6],
                            return_length=False)

# --- 运行仿真 ---
print("Running simulation...")
runner = bp.DSRunner(cann, inputs=['input', I, 'iter'], monitors=['u', 'x', 'r', 'h'])
runner.run(duration)
print("Simulation finished.")

#for second sample start
start = int((dur1 + dur2 + dur3 + dur4)/dt) + 5

r = np.mean(runner.mon['r'][idx : idx+20], axis=0)

h = np.mean(runner.mon['h'][idx : idx+20], axis=0)

#integral kernel
kernel = np.ones_like(x_space) * (x_space[2] - x_space[1])

A = np.dot(kernel, r)
D = np.dot(kernel, h)

res = A / (np.sqrt(2)*D)

print(res)

