from Module import PV_Ana
from CANN_ser import CANN1D_STP_single
import numpy as np
import brainpy.math as bm
import brainpy as bp
import os
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d

# --- 1. 设置路径与环境 ---
base_path = os.path.join('Pics', 'Postcue_within_STF')
os.makedirs(base_path, exist_ok=True)

bm.set_dt(0.005)
dt = bp.share['dt']

# --- 2. 空间与网络参数 ---
num = 100  # 神经元数量
x_space = np.linspace(-np.pi / 2, np.pi / 2, num, endpoint=False)
x_degrees = np.degrees(x_space) # 转换为角度用于绘图

tau = 0.01
tau_d = 0.3
tau_f = 5.
U = 0.2
J0 = 0.09
k = 0.0095
a = 0.15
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
Q_raw = np.mean(runner.mon['x'][idx : idx+20], axis=0) * np.mean(runner.mon['u'][idx : idx+20], axis=0)

# 对 Q 进行预平滑 (针对 num=100, sigma=2 效果较好)
Q_smooth = gaussian_filter1d(Q_raw, sigma=2.0, mode='wrap')

# 计算漂移速度
drift_field = np.zeros_like(x_space)
for j, theta in enumerate(x_space):
    drift_field[j] = pv_ana.drift_velocity(Q_smooth, theta)

# 对结果曲线再次平滑，消除导数计算带来的微小锯齿
drift_field_final = gaussian_filter1d(drift_field, sigma=1.5, mode='wrap')

# 1. 显著增加画布尺寸 (8x5 inch)
fig, ax = plt.subplots(figsize=(8, 5))

# (1) 绘制零线
ax.axhline(0, color='gray', linestyle=':', linewidth=1.5, alpha=0.6)

# (2) 绘制漂移速度曲线 (加粗线条)
# 这里使用与 STD 相同的蓝色系，或者使用偏红/紫色区分 STF (可选)
# 此处保持一致的深蓝色风格，突出数据本身
ax.plot(x_degrees, drift_field_final, linewidth=4.0, alpha=0.95, color='#2171B5', label='Drift Velocity')

# (3) 标注 S1 (N trial) - 黑色
ax.axvline(x=np.degrees(pos_s1), color='#111111', linestyle='--', linewidth=2.0, 
           label=f'S1: {np.degrees(pos_s1):.0f}$\degree$')

# (4) 标注 S2 (N-1 trial) - 橙色
ax.axvline(x=np.degrees(pos_s2), color='#ff7f0e', linestyle='--', linewidth=2.0, 
           label=f'S2: {np.degrees(pos_s2):.0f}$\degree$')

# 设置坐标轴标签
ax.set_xlabel(r'Position ($\degree$)')
ax.set_ylabel(r'Drift Velocity (rad/s)') # 假设单位为 rad/s，根据实际情况调整

# 设置刻度范围
ax.set_xlim(-90, 90)
ax.set_xticks(np.arange(-90, 91, 30))

# 美化边框 (隐藏上边和右边)
ax.spines['right'].set_color('none')
ax.spines['top'].set_color('none')

# 添加淡雅的垂直网格，辅助定位
ax.xaxis.grid(True, linestyle='-', which='major', color='lightgrey', alpha=0.5)

# 添加图例
# frameon=False 去除图例边框，使其更简洁
ax.legend(frameon=False, loc='upper left', bbox_to_anchor=(0.01, 0.99))

plt.tight_layout()

# --- 保存图片 ---
# 增加 dpi 到 450 以获得极高清晰度
save_file = os.path.join(base_path, "Drift_Double_Stimulus_STF_Maximized.png")
plt.savefig(save_file, format="png", dpi=450, bbox_inches='tight') 
print(f"Figure saved to: {save_file}")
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

