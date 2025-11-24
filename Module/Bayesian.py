import numpy as np

class Bayesian_Fisher_Ana():
    def __init__(self, rep_space, x_min = - np.pi / 2, x_max = np.pi / 2):
       """
       初始化分析器。
       假设 rep_space 是 endpoint=False 生成的，即表示一个闭合圆环。
       x_min 对应 rep_space[0]
       x_max 对应 rep_space 绕回的终点（不包含在数组中）
       """
       self.rep_space = rep_space
       self.x_min = x_min
       self.x_max = x_max
       
       # 计算步长 h
       # 对于 endpoint=False 的均匀网格，h = (x_max - x_min) / N
       # 或者直接用相邻点差分（假设均匀）
       if len(self.rep_space) > 1:
           self.h = self.rep_space[1] - self.rep_space[0]
       else:
           self.h = 1.0

    def _central_diff(self, y):
        """
        计算中心差分导数。
        
        针对 endpoint=False (环形拓扑):
        - y[0] 的左邻居是 y[-1]
        - y[-1] 的右邻居是 y[0]
        
        np.roll(shift=-1) 将数组左移，实现了 "取右邻居"
        np.roll(shift=1)  将数组右移，实现了 "取左邻居"
        """
        # y[i+1]: 对应右邻居 (周期性)
        y_plus = np.roll(y, shift=-1)
        
        # y[i-1]: 对应左邻居 (周期性)
        y_minus = np.roll(y, shift=1)
        
        # 中心差分公式: f'(x) ≈ (f(x+h) - f(x-h)) / 2h
        dy = (y_plus - y_minus) / (2 * self.h)
        
        return dy

    def bayesian_bias(self, fisher, prior = None, p = 0):
        '''
        计算贝叶斯偏差 (Bayesian Bias)。
        [cite_start]公式来源: [cite: 173, 175] (Eq 4.12, 4.13)
        '''
        # 1. 计算 Fisher Information 的倒数 1/J(theta)
        eps = 1e-10
        inv_fisher = 1.0 / (fisher + eps)

        # 2. 计算 (1/J)'
        # 利用 np.roll 处理环形边界的微分
        d_inv_fisher = self._central_diff(inv_fisher)

        # 3. 计算先验项 (log(prior))'
        if prior is None:
            prior_term_prime = 0.0
        else:
            log_prior = np.log(prior + eps)
            prior_term_prime = self._central_diff(log_prior)

        # [cite_start]4. 确定系数 [cite: 173, 175]
        # p=0 (MLE) -> 1/4; p>0 (General) -> (p+2)/4
        if p == 0:
            coef = 0.25
        else:
            coef = (p + 2) / 4.0

        # 5. 组合 Bias
        # Bias = (1/J) * (log P)' + coef * (1/J)'
        bias = (inv_fisher * prior_term_prime) + (coef * d_inv_fisher)

        return bias
    
    def rep_trans(self, fisher):
        '''
        表征变换 (Representation Transformation)。
        [cite_start]根据 Eq 4.6 [cite: 146]，使得变换后的空间中 F' \propto \sqrt{J}。
        
        处理 endpoint=False:
        通过积分重新分布网格点，保持首个点对齐 x_min，并确保整体覆盖 (x_max - x_min)。
        '''
        
        # 1. 计算变换指标 (Metric) = sqrt(J)
        # 这是新空间的局部密度
        metric = np.sqrt(np.maximum(fisher, 0) + 1e-10)

        # 2. 计算归一化系数 k
        # 总物理长度 Target Range
        target_range = self.x_max - self.x_min
        
        # 当前 Metric 下的总“质量” (黎曼和近似积分)
        # 注意：对于 endpoint=False，sum(metric) * h 恰好是对整个圆环的积分
        current_integral = np.sum(metric) * self.h
        
        # 计算缩放比例，使得总长度等于 x_max - x_min
        k = target_range / (current_integral + 1e-10)

        # 3. 计算每个网格点对应的“新步长”
        # f_prime 实际上是变形后的局部导数
        f_prime = metric * k

        # 4. 累积求和得到新坐标
        # np.cumsum 得到 [y0, y0+y1, y0+y1+y2, ...]
        # 这对应的是每个间隔的右端点（如果从0开始积分）
        f_theta_cumulative = np.cumsum(f_prime) * self.h
        
        # 5. 调整偏移量
        # 我们希望第一个点 f_theta[0] 依然对应 x_min
        # 原理：cumsum 的第一个元素是 (metric[0]*k*h)，我们需要将其移动到 0 (相对位置)，然后加上 x_min
        # 这样 f_theta 序列就变成了: 
        # [x_min, x_min + d1, x_min + d1 + d2, ...]
        # 这符合 endpoint=False 的网格定义 (即最后一个点不等于 x_max)
        f_theta = f_theta_cumulative - f_theta_cumulative[0] + self.x_min

        # 返回新坐标 f_theta 
        return f_theta