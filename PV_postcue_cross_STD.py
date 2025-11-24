from Module import PV_Ana
from CANN_ser import CANN1D_STP_single
import numpy as np
import brainpy.math as bm
import brainpy as bp
import os
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d

# --- 1. 设置路径与环境 ---
base_path = os.path.join('Pics', 'Postcue_cross_STD')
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
# 两个 trial 的总时长
duration = dur1 + dur2 + dur3 + dur4 + dur5 + dur6 + dur1 + dur2 + dur3 + dur4 + dur5

# --- 4. 初始化网络与分析器 ---
cann = CANN1D_STP_single(num=num, tau=tau, tau_d=tau_d, tau_f=tau_f, U=U,
                  k=k, J0=J0, a=a,
                  A_enc=A_enc, a_enc=a_enc, A_res=A_res, a_res=a_res,
                  mu=0, mu_enc=0, mu_res=0)

pv_ana = PV_Ana(num, a, x_min=-np.pi/2, x_max=np.pi/2)

# --- 5. 定义刺激位置 ---
# 注意：90度在 [-90, 90) 的空间中通常对应边界，brainpy 的环形边界会处理它
pos_s1 = 90.0 * np.pi / 180 
pos_s2 = 30 * np.pi / 180 
pos_s3 = -30 * np.pi / 180 
pos_s4 = 0 * np.pi / 180 

I_S1 = cann.get_stimulus_by_pos(pos_s1, A=cann.A_enc, a=cann.a_enc)
I_S2 = cann.get_stimulus_by_pos(pos_s2, A=cann.A_enc, a=cann.a_enc)
I_S3 = cann.get_stimulus_by_pos(pos_s3, A=cann.A_enc, a=cann.a_enc)
I_S4 = cann.get_stimulus_by_pos(pos_s4, A=cann.A_enc, a=cann.a_enc)
I_recall = cann.get_stimulus_by_pos(pos_s2, A=cann.A_res, a=cann.a_res)
I_recall_2 = cann.get_stimulus_by_pos(pos_s4, A=cann.A_res, a=cann.a_res)

I = bp.inputs.section_input(values=[I_S1, 0., I_S2, 0., I_recall, 0., I_S3, 0., I_S4, 0., 0.],
                            durations=[dur1, dur2, dur3, dur4, dur5, dur6, dur1, dur2, dur3, dur4, dur5],
                            return_length=False)

# --- 6. 运行仿真 ---
print("Running simulation...")
runner = bp.DSRunner(cann, inputs=['input', I, 'iter'], monitors=['u', 'x'])
runner.run(duration)
print("Simulation finished.")

# --- 7. 数据处理与平滑 ---
# 计算 idx：在第二个 trial 的 S4 之后的延迟期进行采样
idx = int((dur1 + dur2 + dur3 + dur4 + dur5 + dur6 + dur1 + dur2 + dur3 + dur4 ) / dt)

# 计算 Q (Effective Input)
Q_raw = np.mean(runner.mon['x'][idx : idx+20], axis=0) * np.mean(runner.mon['u'][idx : idx+20], axis=0)

# 对 Q 进行预平滑 (针对 num=100)
Q_smooth = gaussian_filter1d(Q_raw, sigma=2.0, mode='wrap')

# 计算漂移速度
drift_field = np.zeros_like(x_space)
for j, theta in enumerate(x_space):
    drift_field[j] = pv_ana.drift_velocity(Q_smooth, theta)

# 对结果曲线再次平滑
drift_field_final = gaussian_filter1d(drift_field, sigma=1.5, mode='wrap')

# --- 8. 绘图 (出版级风格) ---
# 【修改点1】增大 Figure 尺寸以容纳更多标签
fig, ax = plt.subplots(figsize=(8, 5)) 

# (1) 绘制零线
ax.axhline(0, color='gray', linestyle=':', linewidth=1, alpha=0.6)

# (2) 绘制漂移速度曲线
ax.plot(x_degrees, drift_field_final, linewidth=3, alpha=0.9, color='#2171B5', label='Drift Velocity')

# --- 【修改点2】绘制四条刺激线并添加 LaTeX 标签 ---

# 样式设置：
# N-1 Trial (过去) 使用灰色/黑色虚线
# N Trial (当前) 使用彩色虚线 (如橙色、红色) 以示强调

# S1: theta_1^{N-1}
ax.axvline(x=np.degrees(pos_s1), color='#555555', linestyle='--', linewidth=1.5, alpha=0.7,
           label=r'$\theta_1^{N-1} (' + f'{np.degrees(pos_s1):.0f}' + r'^{\degree})$')

# S2: theta_2^{N-1}
ax.axvline(x=np.degrees(pos_s2), color='#000000', linestyle='--', linewidth=1.5, alpha=0.8,
           label=r'$\theta_2^{N-1} (' + f'{np.degrees(pos_s2):.0f}' + r'^{\degree})$')

# S3: theta_1^{N}
ax.axvline(x=np.degrees(pos_s3), color='#ff7f0e', linestyle='--', linewidth=1.5, 
           label=r'$\theta_1^{N} (' + f'{np.degrees(pos_s3):.0f}' + r'^{\degree})$')

# S4: theta_2^{N}
ax.axvline(x=np.degrees(pos_s4), color='#d62728', linestyle='--', linewidth=1.5, 
           label=r'$\theta_2^{N} (' + f'{np.degrees(pos_s4):.0f}' + r'^{\degree})$')

# 设置坐标轴
ax.set_xlabel(r'$\mathrm{Position (\degree)}$', fontsize=12)
ax.set_ylabel(r'$\mathrm{Drift\ Velocity}$', fontsize=12)

# 设置刻度范围
ax.set_xlim(-90, 90)
ax.set_xticks(np.arange(-90, 91, 30))

# 美化边框 (去右上)
ax.spines['right'].set_color('none')
ax.spines['top'].set_color('none')

# 设置线条宽度和刻度字体大小
width = 1.5
for spine in ax.spines.values():
    spine.set_linewidth(width)
ax.tick_params(axis='x', width=width, labelsize=10)
ax.tick_params(axis='y', width=width, labelsize=10)

# 【修改点3】图例位置调整
# frameon=True 可以加个白底，防止线条和图例重叠
ax.legend(frameon=True, fontsize=10, loc='best')

plt.tight_layout()

# 保存
save_file = os.path.join(base_path, "Drift_Four_Stimuli_Labeled.png")
plt.savefig(save_file, format="png", dpi=300, bbox_inches='tight') 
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

I = bp.inputs.section_input(values=[I_S1, 0., I_S2, 0., I_recall, 0., I_S3, 0., I_S4, 0., I_recall_2],
                            durations=[dur1, dur2, dur3, dur4, dur5, dur6, dur1, dur2, dur3, dur4, dur5],
                            return_length=False)

# --- 运行仿真 ---
print("Running simulation...")
runner = bp.DSRunner(cann, inputs=['input', I, 'iter'], monitors=['u', 'x', 'r', 'h'])
runner.run(duration)
print("Simulation finished.")

#for second sample start
start = int((dur1 + dur2 + dur3 + dur4 + dur5 + dur6 + dur1 + dur2 + dur3 + dur4)/dt) + 5

r = np.mean(runner.mon['r'][idx : idx+20], axis=0)

h = np.mean(runner.mon['h'][idx : idx+20], axis=0)

#integral kernel
kernel = np.ones_like(x_space) * (x_space[2] - x_space[1])

A = np.dot(kernel, r)
D = np.dot(kernel, h)

res = A / (np.sqrt(2)*D)

print(res)

