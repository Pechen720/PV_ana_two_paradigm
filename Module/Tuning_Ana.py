import numpy as np
from scipy.special import gammaln

class Tuning_Ana():
    def __init__(self, tuning_curve, space_min=-np.pi / 2, space_max=np.pi / 2, **kwargs):
        """
        初始化调谐曲线分析器

        参数:
        tuning_curve (np.array): 调谐曲线, 维度 (N, M)
                                 N = 表征空间划分数 (例如, 100个不同的刺激角度)
                                 M = 神经元数 (例如, 50个神经元)
        dt (float): 时间窗口大小 (秒)
        space_min (float): 表征空间的最小值 (例如, -pi/2)
        space_max (float): 表征空间的最大值 (例如, pi/2)
        **kwargs:
            rep_space (np.array, optional): 一个一维数组, 长度为 N, 包含 N 个刺激点的值。
                                            如果未提供, 将自动使用 linspace 生成。
        """
        self.tuning_curve = tuning_curve

        # <<< 修正: 从调谐曲线的形状中获取 N 和 M 是最可靠的
        self.N = tuning_curve.shape[0] # 表征空间划分数
        self.M = tuning_curve.shape[1] # 神经元数

        self.space_max = space_max
        self.space_min = space_min
        self.range = space_max - space_min

        # <<< 修正: 强化了 rep_space 的初始化逻辑
        # 1. 尝试从 kwargs 获取
        self.rep_space = kwargs.get('rep_space', None)
        
        # 2. 检查 rep_space 是否被提供
        if self.rep_space is not None:
            # 如果提供了, 确保其长度与 tuning_curve 的第一维匹配
            # <<< 修正: 之前的 assert 在 if 之外, 如果 rep_space=None 会失败
            assert self.N == len(self.rep_space), f"提供的 rep_space 长度 ({len(self.rep_space)}) 与 tuning_curve 第一维 ({self.N}) 不匹配"
        else:
            # 3. 如果未提供, 则自动生成
            # <<< 新增: 这是使类健壮的关键一步
            print("注意: 未提供 'rep_space', 正在使用 'space_min' 和 'space_max' 自动生成...")
            # 我们使用 endpoint=False, 因为在计算导数时, 最后一个点 (pi/2) 
            # 通常会被视为与第一个点 (-pi/2) 循环连接
            self.rep_space = np.linspace(self.space_min, self.space_max, num=self.N, endpoint=False)


    def likelihood(self, firing_rate, T_window=None, target_count = 100.0):
        """
        计算观测到的 firing_rate 在当前调谐曲线模型下的对数似然 (Log-Likelihood)。
        
        参数:
        firing_rate (np.array): 观测到的神经元放电率向量，形状 (M,)。
        T_window (float, optional) and target_count(float， optional): 观测的时间窗口长度 (秒)。
                                    - 如果为 None (默认)，算法会自动检测放电率的量级，
                                      并计算一个足以产生约 target_count(默认为100.0) 个 spike 的虚拟窗口，
                                      以保证泊松统计的有效性。
                                    - 你也可以手动指定一个浮点数。

        返回:
        log_likes (np.array): 形状 (N,)。每个空间位置的对数似然值。
        """
        # 1. 输入检查
        assert firing_rate.ndim == 1, "firing_rate 应该是一个一维数组 (M,)"
        assert firing_rate.shape[0] == self.M, f"firing_rate 长度 ({firing_rate.shape[0]}) 必须等于神经元数 M ({self.M})"

        # 2. --- 自动检测 T_window (新增逻辑) ---
        if T_window is None:
            max_r = np.max(firing_rate)
            if max_r > 1e-9: # 避免除以0
                # 目标：让最大放电率对应的 spike 计数达到约 100 个
                # 这样可以形成平滑的高斯状似然函数
                target_count = target_count
                T_window = target_count / max_r
                print(f"[Auto-T] Max Rate={max_r:.4e} Hz. Auto-setting T_window={T_window:.2f}s (Target count=100)")
            else:
                T_window = 1.0
                print("[Auto-T] Max Rate is 0. Setting default T_window=1.0s")
        # -------------------------------------

        # 3. 将 "率 (Hz)" 转换为 "计数 (Count)"
        n_obs = np.round(firing_rate * T_window) 
        lambda_model = self.tuning_curve * T_window

        # 4. 泊松对数似然公式 (矢量化计算)
        # Log L = sum( n * ln(lambda) - lambda - ln(n!) )
        
        # --- 第一项: n * ln(lambda) ---
        with np.errstate(divide='ignore'): # 忽略除以0的警告
            log_lambda = np.log(lambda_model)
        
        term1 = n_obs * log_lambda
        
        # 修正: 当 lambda=0 时
        mask_zero_lambda = (lambda_model == 0)
        # 情况 A: lambda=0 且 n=0 -> 贡献为 0
        term1[mask_zero_lambda & (n_obs == 0)] = 0.0
        # 情况 B: lambda=0 且 n>0 -> 贡献为 -inf
        term1[mask_zero_lambda & (n_obs > 0)] = -np.inf

        # --- 第二项: -lambda ---
        term2 = -lambda_model

        # --- 第三项: -ln(n!) ---
        term3 = -gammaln(n_obs + 1)

        # 5. 对所有神经元求和
        log_likes = np.sum(term1 + term2 + term3, axis=1)

        return log_likes

    def fisher_information(self):
        """
        (已修正) 计算每个表征空间点 (N) 的费雪信息 (Fisher Information)。
        使用“中心差分”和周期性边界条件来获得准确的导数。
        """
        
        # --- 1. 确定空间步长 (h) ---
        # 假设 rep_space 是均匀分布的
        if self.N > 1:
            # h = (x[1] - x[0])
            h = self.rep_space[1] - self.rep_space[0]
        else:
            h = self.range # 如果只有一个点，h 无关紧要
            
        # 确保 h 是一个正数
        if h == 0:
            print("警告: rep_space 步长为 0。")
            return np.zeros(self.N)

        # --- 2. 使用中心差分 (Central Difference) 计算导数 dr ---
        # np.roll(A, shift, axis) 是计算周期性边界的最佳方法
        
        # y[i+1]
        y_plus_1 = np.roll(self.tuning_curve, shift=-1, axis=0) 
        # y[i-1]
        y_minus_1 = np.roll(self.tuning_curve, shift=1, axis=0)

        # delta_r = y[i+1] - y[i-1]
        delta_r = y_plus_1 - y_minus_1
        
        # delta_theta = x[i+1] - x[i-1] = 2*h
        delta_theta = 2 * h
        
        dr = delta_r / delta_theta # 导数矩阵, 形状 (N, M)

        # --- 3. 计算 Fisher Information (矢量化) ---
        rates = self.tuning_curve # 原始调谐率 (N, M)
        
        # (dr/d(theta))^2
        dr_squared = dr**2 # (N, M)
        
        # 安全地计算 1 / r (当 r=0 时，结果为 0)
        inv_rates = np.divide(1.0, rates, 
                              out=np.zeros_like(rates), 
                              where=(rates > 0)) # (N, M)
        
        # 逐元素相乘
        terms = dr_squared * inv_rates # (N, M)
        
        # 沿着 "神经元" 轴 (axis=1) 求和
        fishers = np.sum(terms, axis=1) # (N,)

        return fishers