import pandas as pd
import matplotlib.pyplot as plt
import os
import numpy as np  # 必须引入 numpy
from mpl_toolkits.axes_grid1.inset_locator import zoomed_inset_axes, mark_inset

def process_and_plot(file1_path, file2_path, a_L, a_H, J_L, J_H, AdD_L, AdD_H, plot_title, output_image='Pics/postcue_combined/velocity_plot_cross.png'):
    try:
        # 1. 读取两个CSV文件
        df1 = pd.read_csv(file1_path)
        df2 = pd.read_csv(file2_path)
        
        # 2. 合并数据
        merged_df = pd.merge(df1, df2, on='Position_Degrees', suffixes=('_1', '_2'), how='inner')

        # 3. 运算生成新的 Velocity
        merged_df['New_Velocity'] = AdD_L * a_L * J_L * merged_df['Drift_Velocity_1'] + AdD_H * a_H * J_H * merged_df['Drift_Velocity_2']
        
        # 4. 画图
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # --- 基础参考线 ---
        # 仅保留水平0线 (灰色)，垂直0线由下面您的 S4 代替
        ax.axhline(0, color='gray', linestyle='--', linewidth=0.8, alpha=0.7)

        # --- 绘制主数据曲线 ---
        # 建议将主曲线改为蓝色或黑色，以免和红色的 S3/S4 线混淆，这里暂用深蓝色
        ax.plot(merged_df['Position_Degrees'], merged_df['New_Velocity'], 
                 label='Combined Velocity', color='navy', linewidth=2, alpha=0.9)
        
        # ==========================================
        # 添加指定的四条垂直线
        # ==========================================
        pos_s1 = 90.0 * np.pi / 180 
        pos_s2 = 30 * np.pi / 180 
        pos_s3 = -30 * np.pi / 180 
        pos_s4 = 0 * np.pi / 180

        # 注意：matplotlib 默认不支持 \degree，这里使用 ^\circ 代替
        
        # S1: theta_1^{N-1} (90度)
        ax.axvline(x=np.degrees(pos_s1), color='#555555', linestyle='--', linewidth=1.5, alpha=0.7,
                   label=r'$\theta_1^{N-1} (' + f'{np.degrees(pos_s1):.0f}' + r'^{\circ})$')

        # S2: theta_2^{N-1} (30度)
        ax.axvline(x=np.degrees(pos_s2), color='#000000', linestyle='--', linewidth=1.5, alpha=0.8,
                   label=r'$\theta_2^{N-1} (' + f'{np.degrees(pos_s2):.0f}' + r'^{\circ})$')

        # S3: theta_1^{N} (-30度)
        ax.axvline(x=np.degrees(pos_s3), color='#ff7f0e', linestyle='--', linewidth=1.5, 
                   label=r'$\theta_1^{N} (' + f'{np.degrees(pos_s3):.0f}' + r'^{\circ})$')

        # S4: theta_2^{N} (0度)
        ax.axvline(x=np.degrees(pos_s4), color='#d62728', linestyle='--', linewidth=1.5, 
                   label=r'$\theta_2^{N} (' + f'{np.degrees(pos_s4):.0f}' + r'^{\circ})$')
        
        # ==========================================

        # 设置标题和标签
        ax.set_title(plot_title, fontsize=14)
        ax.set_xlabel('Position (Degrees)')
        ax.set_ylabel('Velocity')
        
        # 图例位置调整，防止遮挡
        ax.legend(loc='upper right', fontsize='small', framealpha=0.9) 
        ax.grid(True, alpha=0.3)

        # ==========================================
        # 5. 添加局部放大 (Zoom Inset)
        # ==========================================
        
        # zoom = 6 表示放大6倍
        '''

        axins = zoomed_inset_axes(ax, zoom=6, loc='lower right') 
        
        # 放大图的基础参考线
        axins.axhline(0, color='gray', linestyle='--', linewidth=0.8, alpha=0.7)
        
        # 在放大图中也画出 S4 (0度) 线，保持一致性
        axins.axvline(x=np.degrees(pos_s4), color='#d62728', linestyle='--', linewidth=1.5)

        # 在放大框里再画一遍数据曲线
        axins.plot(merged_df['Position_Degrees'], merged_df['New_Velocity'], color='navy', linewidth=2)

        # --- 设置放大的区域 ---
        x1, x2 = -5, 5 # 关注 X轴 -5 到 5
        
        # 自动计算 Y轴范围
        y_data_slice = merged_df[(merged_df['Position_Degrees'] >= x1) & (merged_df['Position_Degrees'] <= x2)]['New_Velocity']
        if not y_data_slice.empty:
            y_min, y_max = y_data_slice.min(), y_data_slice.max()
            if y_min == y_max:
                y_margin = 0.0001
            else:
                y_margin = (y_max - y_min) * 0.2 
            y1, y2 = y_min - y_margin, y_max + y_margin
            axins.set_ylim(y1, y2)
        else:
            axins.set_ylim(-0.0005, 0.0005)

        axins.set_xlim(x1, x2)

        # 画出连线框
        mark_inset(ax, axins, loc1=2, loc2=4, fc="none", ec="0.5")
        '''
        
        # ==========================================

        # 保存图片
        plt.savefig(output_image, dpi=300, bbox_inches='tight')
        print(f"图表已保存为: {output_image}")
        
        plt.show()

    except FileNotFoundError as e:
        print(f"错误: 找不到文件 - {e}")
    except KeyError as e:
        print(f"错误: 列名错误 - {e}")

# ==========================================
# 主程序入口
# ==========================================
if __name__ == "__main__":
    path_base = 'Pics/postcue_combined'
    os.makedirs(path_base, exist_ok=True)
    
    csv_file_1 = 'Pics/Postcue_cross_STD/Drift_Field_Data.csv' 
    csv_file_2 = 'Pics/Postcue_cross_STF/Drift_Field_Data.csv'

    a_L = 0.5
    a_H = 0.15
    J_L = 0.13
    J_H = 0.09
    AdD_L = 1.24
    AdD_H = 0.35

    output = os.path.join(path_base, 'bet_zoomed.png')
    
    my_title = "Combined Drift Velocity (Between Trial)"
    
    process_and_plot(csv_file_1, csv_file_2, a_L, a_H, J_L, J_H, AdD_L, AdD_H,
                     plot_title=my_title, 
                     output_image=output)