from Module import PV_Ana
from CANN_ser import CANN1D_STP_single
import numpy as np
import brainpy.math as bm
import brainpy as bp
import os
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d

base_path = os.path.join('Pics', 'PV_adjustment_STD_1')
os.makedirs(base_path, exist_ok=True)

bm.set_dt(0.005)
dt = bp.share['dt']
# 空间定义 [-pi/2, pi/2]

num = 100
x_space = np.linspace(-np.pi / 2, np.pi / 2, num, endpoint=False)

# 网络参数
tau = 0.01
J0 = 0.13
k = 0.0018
a = 0.5
U = 0.5
tau_d = 3
tau_f = 0.3

# 刺激与实验参数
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

dur1, dur2, dur3, dur4, dur5, dur6 = 0., S1_delay, 0.5, S2_delay, recall_time, ITI

duration = dur1 + dur2 + dur3 + dur4 + dur5 + dur6

num1 = int(dur1 / bm.get_dt())
num2 = int(dur2 / bm.get_dt())
num3 = int(dur3 / bm.get_dt())
num4 = int(dur4 / bm.get_dt())
num5 = int(dur5 / bm.get_dt())
num6 = int(dur6 / bm.get_dt())
T1_sti_start = 0
T1_sti_end = num1
T2_sti_start = num1+num2
T2_sti_end = num1+num2+num3
T_response_start = num1+num2+num3+num4
T_response_end = num1+num2+num3+num4+num5
T_end = num1+num2+num3+num4+num5+num6

# --- 修改点 1: 明确定义刺激位置变量 ---
pos_s1 = 0.0
pos_s2 = 0.0 * np.pi / 180  # 你代码中设置为 0 度

I_S1 = cann.get_stimulus_by_pos(pos_s1, A=cann.A_enc, a=cann.a_enc)
I_S2 = cann.get_stimulus_by_pos(pos_s2, A=cann.A_enc, a=cann.a_enc)
I_recall = cann.get_stimulus_by_pos(pos_s2, A=cann.A_res, a=cann.a_res)

I = bp.inputs.section_input(values=[I_S1, 0., I_S2, 0., I_recall, 0., 0.],
                                         durations=[dur1, dur2, dur3, dur4, dur5, dur6, 1.],
                                         return_length=False)

print("Running simulation...")
runner = bp.DSRunner(cann, inputs=['input', I, 'iter'], 
                     monitors=['u', 'x'])
# 此时运行时间比 duration 多 1s，确保 idx 后面还有数据
runner.run(duration + 1) 
print("Simulation finished.")

# 计算索引位置
idx = int((dur1 + dur2 + dur3 + dur4 + dur5 + dur6) / dt)

# 计算原始 Q
Q_raw = np.mean(runner.mon['x'][idx : idx+20], axis=0) * np.mean(runner.mon['u'][idx : idx+20], axis=0)

# 对 Q 进行平滑 (此处你设为 Q_raw，如果锯齿严重建议开启 gaussian_filter1d)
Q = Q_raw 

# 计算漂移速度 (移除了你代码中重复的循环)
drift_field = np.zeros_like(x_space)
for j, theta in enumerate(x_space):
    drift_field[j] = pv_ana.drift_velocity(Q, theta) 

# --- 绘图与标注 ---
drift_field_smooth = gaussian_filter1d(drift_field, sigma=1.5)

fig, ax = plt.subplots(figsize=(10, 6))

# 1. 绘制漂移速度曲线
ax.plot(x_space, drift_field_smooth, label='Smoothed Drift Velocity', linewidth=2, color='#1f77b4')

# 2. --- 修改点 2: 标注 IS_2 刺激位置 ---
# 使用垂直虚线标注 S2 的位置
ax.axvline(x=pos_s2, color='red', linestyle='--', alpha=0.8, linewidth=1.5, label=f'N-1 trial({np.degrees(pos_s2):.0f}°)')

# 3. 添加零线 (方便看正负)
ax.axhline(0, color='gray', linestyle=':', linewidth=1)

ax.set_title("Drift Velocity Analysis After N-1 Trial")
ax.set_xlabel("Position (rad)")
ax.set_ylabel("Drift Velocity")
ax.legend()
ax.grid(True)

save_path = os.path.join(base_path, 'drift_velocity_labeled.png')
plt.savefig(save_path, dpi=300)
print(f"Saved labeled plot to: {save_path}")
plt.show()