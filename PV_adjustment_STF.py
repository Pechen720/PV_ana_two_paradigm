from Module import PV_Ana
from CANN_ser import CANN1D_STP_single
import numpy as np
import brainpy.math as bm
import brainpy as bp
import os
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d

base_path = os.path.join('Pics', 'PV_adjustment_STF_1')
os.makedirs(base_path, exist_ok=True)

bm.set_dt(0.005)
dt = bp.share['dt']

# 空间定义 [-pi/2, pi/2]
num = 100
x_space = np.linspace(-np.pi / 2, np.pi / 2, num, endpoint=False)

# 参数定义
tau = 0.01 
J0 = 0.09
k = 0.013
a = 0.15
U = 0.2
tau_d = 0.3
tau_f = 5
A_enc = 5
a_enc = 0.3
A_res = 2.5
a_res = 0.4
trial_num = 2
recall_cue = [1, 1]

S1_delay = 0
S2_delay = 1.25
recall_time = 1
ITI = 2

# 初始化网络
cann = CANN1D_STP_single(num=num, tau=tau, tau_d=tau_d, tau_f=tau_f, U=U,
                  k=k, J0=J0, a=a,
                  A_enc=A_enc, a_enc=a_enc, A_res=A_res, a_res=a_res,
                  mu=0, mu_enc=0, mu_res=0)

# 初始化 PV_Ana
pv_ana = PV_Ana(num, a, x_min=-np.pi/2, x_max=np.pi/2)

dur1, dur2, dur3, dur4, dur5, dur6= 0., S1_delay, 0.5, S2_delay, recall_time, ITI

# 计算总时长
duration = dur1 + dur2 + dur3 + dur4 + dur5 + dur6 + dur3 + dur4

# 时间步长计算
num1 = int(dur1 / bm.get_dt())
num2 = int(dur2 / bm.get_dt())
num3 = int(dur3 / bm.get_dt())
num4 = int(dur4 / bm.get_dt())
num5 = int(dur5 / bm.get_dt())
num6 = int(dur6 / bm.get_dt())

# 刺激位置定义
pos_s1 = 0.0
pos_s2 = -30 * np.pi / 180

I_S1 = cann.get_stimulus_by_pos(pos_s1, A=cann.A_enc, a=cann.a_enc)
I_S2 = cann.get_stimulus_by_pos(pos_s2, A=cann.A_enc, a=cann.a_enc)
I_recall = cann.get_stimulus_by_pos(pos_s2, A=cann.A_res, a=cann.a_res)

I = bp.inputs.section_input(values=[I_S1, 0., I_S2, 0., I_recall, 0., I_S1, 0.],
                            durations=[dur1, dur2, dur3, dur4, dur5, dur6, dur3, dur4+1],
                            return_length=False)

print("Running simulation...")
runner = bp.DSRunner(cann, inputs=['input', I, 'iter'], 
                     monitors=['u', 'x'])
runner.run(duration + 1) 
print("Simulation finished.")

# 计算索引位置
idx = int((dur1 + dur2 + dur3 + dur4 + dur5 + dur6 + dur3 + dur4) / dt)

# 计算原始 Q
Q_raw = np.mean(runner.mon['x'][idx : idx+20], axis=0) * np.mean(runner.mon['u'][idx : idx+20], axis=0)
Q = Q_raw # 如果需要可以在这里对Q进行平滑

# 计算漂移速度
drift_field = np.zeros_like(x_space)
for j, theta in enumerate(x_space):
    drift_field[j] = pv_ana.drift_velocity(Q, theta)

# 结果平滑
drift_field_smooth = gaussian_filter1d(drift_field, sigma=1.5)

# --- 绘图部分 ---
fig, ax = plt.subplots(figsize=(10, 6))

# 1. 绘制漂移速度曲线
ax.plot(x_space, drift_field_smooth, label='Smoothed Drift Velocity', linewidth=2, color='#1f77b4')

# 2. 添加垂直线标注 (N-1 trial 和 N trial)
# N-1 trial (S2): -30 degrees
ax.axvline(x=pos_s2, color='orange', linestyle='--', alpha=0.8, linewidth=1.5, label='N-1 trial (-30°)')

# N trial (S1): 0 degrees
ax.axvline(x=pos_s1, color='green', linestyle='--', alpha=0.8, linewidth=1.5, label='N trial (0°)')

# 设置坐标轴范围 (可选，确保线能看清)
ylim_val = np.max(np.abs(drift_field_smooth)) * 1.2
ax.set_ylim(-ylim_val, ylim_val)

# 添加零线参考
ax.axhline(0, color='gray', linestyle=':', linewidth=1)

ax.set_title("Drift Velocity Analysis After N Trial")
ax.set_xlabel("Position (rad)")
ax.set_ylabel("Drift Velocity")

# 显示图例
ax.legend()
ax.grid(True)

save_path = os.path.join(base_path, 'drift_velocity_labeled.png')
plt.savefig(save_path, dpi=300)
print(f"Saved labeled plot to: {save_path}")
plt.show()