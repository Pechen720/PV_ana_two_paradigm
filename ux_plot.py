from Module import PV_Ana
from CANN_ser import CANN1D_STP_single
import numpy as np
import brainpy.math as bm
import brainpy as bp
import os
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d

# --- 1. 设置路径与环境 ---
base_path = os.path.join('Pics', 'uxr_plot')
os.makedirs(base_path, exist_ok=True)

bm.set_dt(0.005)
dt = bp.share['dt']

# --- 2. 空间与网络参数 ---
num = 100  # 神经元数量
x_space = np.linspace(-np.pi / 2, np.pi / 2, num, endpoint=False)
x_degrees = np.degrees(x_space) # 转换为角度用于绘图

tau = 0.01
tau_d = 0.3
tau_f = 5.0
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
runner = bp.DSRunner(cann, inputs=['input', I, 'iter'], monitors=['u', 'x', 'r'])
runner.run(duration)
print("Simulation finished.")



def plot_and_save_heatmap(data, var_name, duration, x_bounds, save_dir):
    """
    Plots a heatmap for a given variable and saves it.
    
    Args:
        data: The numpy array of shape (Time, Neurons)
        var_name: String name of the variable (e.g., 'u', 'x')
        duration: Total simulation time in seconds
        x_bounds: Tuple of (min_pos, max_pos) for the Y-axis
        save_dir: Directory to save the image
    """
    plt.figure(figsize=(10, 6))
    
    # Transpose data to shape (Neurons, Time) for standard heatmap orientation
    # extent=[xmin, xmax, ymin, ymax] maps array indices to physical units
    extent = [0, duration, x_bounds[0], x_bounds[1]]
    
    # Plot heatmap
    # origin='lower' ensures the -pi/2 index is at the bottom
    im = plt.imshow(data.T, aspect='auto', origin='lower', 
                    cmap='viridis', extent=extent)
    
    plt.colorbar(im, label=var_name)
    plt.title(f'Spatiotemporal Pattern: {var_name}')
    plt.xlabel('Time (s)')
    plt.ylabel('Position (rad)')
    
    # Save file
    filename = f"{var_name}_heatmap.png"
    save_path = os.path.join(save_dir, filename)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close() # Close figure to free memory
    print(f"Saved {var_name} heatmap to: {save_path}")

# Define the spatial bounds for the Y-axis
x_bounds = (x_space[0], x_space[-1])

# 1. Plot u (Firing rate / Membrane potential)
plot_and_save_heatmap(runner.mon.u, 'u', duration, x_bounds, base_path)

# 2. Plot x (Short-term depression variable)
plot_and_save_heatmap(runner.mon.x, 'x', duration, x_bounds, base_path)

plot_and_save_heatmap(runner.mon['r'], 'r', duration, x_bounds, base_path)



print("All heatmaps generated and saved.")