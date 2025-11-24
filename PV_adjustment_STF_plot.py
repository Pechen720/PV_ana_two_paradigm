from Module import PV_Ana
from CANN_ser import CANN1D_STP_single
import numpy as np
import brainpy.math as bm
import brainpy as bp
import os
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d

# --- 设置路径 ---
base_path = os.path.join('Pics', 'Formatted_Figures')
os.makedirs(base_path, exist_ok=True)

# --- BrainPy 设置 ---
bm.set_dt(0.005)
dt = bp.share['dt']

# --- 空间与网络参数 (STF) ---
num = 100
x_space = np.linspace(-np.pi / 2, np.pi / 2, num, endpoint=False)
x_degrees = np.degrees(x_space) # 用于绘图的角度坐标

tau = 0.01 
J0 = 0.09
k = 0.095
a = 0.15
U = 0.2
tau_d = 0.3
tau_f = 5    # STF 关键参数
A_enc = 5
a_enc = 0.3
A_res = 2.5
a_res = 0.4

# --- 刺激时间与位置 ---
S1_delay = 0
S2_delay = 1.25
recall_time = 1
ITI = 2

dur1, dur2, dur3, dur4, dur5, dur6 = 0., S1_delay, 0.5, S2_delay, recall_time, ITI
# STF 场景包含两个脉冲后
duration = dur1 + dur2 + dur3 + dur4 + dur5 + dur6 + dur3 + dur4

# 刺激位置
pos_s1 = 0.0                  # N trial
pos_s2 = -30 * np.pi / 180    # N-1 trial

# 初始化网络
cann = CANN1D_STP_single(num=num, tau=tau, tau_d=tau_d, tau_f=tau_f, U=U,
                  k=k, J0=J0, a=a,
                  A_enc=A_enc, a_enc=a_enc, A_res=A_res, a_res=a_res,
                  mu=0, mu_enc=0, mu_res=0)

pv_ana = PV_Ana(num, a, x_min=-np.pi/2, x_max=np.pi/2)

I_S1 = cann.get_stimulus_by_pos(pos_s1, A=cann.A_enc, a=cann.a_enc)
I_S2 = cann.get_stimulus_by_pos(pos_s2, A=cann.A_enc, a=cann.a_enc)
I_recall = cann.get_stimulus_by_pos(pos_s2, A=cann.A_res, a=cann.a_res)

I = bp.inputs.section_input(values=[I_S1, 0., I_S2, 0., I_recall, 0., I_S1, 0.],
                            durations=[dur1, dur2, dur3, dur4, dur5, dur6, dur3, dur4+1],
                            return_length=False)

# --- 运行仿真 ---
print("Running STF Simulation...")
runner = bp.DSRunner(cann, inputs=['input', I, 'iter'], monitors=['u', 'x'])
runner.run(duration + 1) 

# --- 数据分析 ---
idx = int((dur1 + dur2 + dur3 + dur4 + dur5 + dur6 + dur3 + dur4) / dt)

# 计算 Q 并进行平滑处理
Q_raw = np.mean(runner.mon['x'][idx : idx+20], axis=0) * np.mean(runner.mon['u'][idx : idx+20], axis=0)
Q_smooth = gaussian_filter1d(Q_raw, sigma=20, mode='wrap')

# 计算漂移速度
drift_field = np.zeros_like(x_space)
for j, theta in enumerate(x_space):
    drift_field[j] = pv_ana.drift_velocity(Q_smooth, theta)

# --- 绘图 ---
fig, ax = plt.subplots(figsize=(3, 2))

# 1. 绘制零线 (放在最底层)
ax.axhline(0, color='gray', linestyle=':', linewidth=1, alpha=0.8)

# 2. 绘制漂移曲线
ax.plot(x_degrees, drift_field, linewidth=3, alpha=0.9, color='#2171B5', label='Drift')

# 3. 绘制垂直辅助线
# Black: Previous trial (N-1) at -30 deg
ax.axvline(x=np.degrees(pos_s2), color='#111111', linestyle='--', linewidth=1.5, label='N-1 trial')
# Orange: Current trial (N) at 0 deg
ax.axvline(x=np.degrees(pos_s1), color='#ff7f0e', linestyle='--', linewidth=1.5, label='N trial')

# 4. 坐标轴与标签设置
ax.set_xlabel(r'$\mathrm{S(\degree)}$')
ax.set_ylabel(r'$\mathrm{Drift\ Velocity}$')  # 修改此处

ax.set_xticks(np.arange(-90, 91, 30))
ax.set_xlim(-90, 90)

# 去除上方和右侧边框
ax.spines['right'].set_color('none')
ax.spines['top'].set_color('none')

# 设置边框和刻度线宽度
width = 1
for spine in ax.spines.values():
    spine.set_linewidth(width)
ax.tick_params(axis='x', width=width)
ax.tick_params(axis='y', width=width)

plt.tight_layout()
save_file = os.path.join(base_path, "STF_Result_WithZero.pdf")
plt.savefig(save_file, format="pdf", dpi=300)
print(f"STF Figure saved to {save_file}")
plt.show()