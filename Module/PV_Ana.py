import numpy as np

class PV_Ana():
    def __init__(self, N,sigma, x_min = - np.pi / 2, x_max = np.pi / 2):
        '''
        传入参数：
        N：等效神经元数量；
        sigma：sensory noise，即固有内信号方差；

        一定要与需要计算的神经网络保持一致！！
        仅能处理sensory noise均衡的网络！！
        '''
        self.N = N
        self.x_min = x_min
        self.x_max = x_max
        self.x_range = x_max - x_min
        # 生成网格点，endpoint=False 适合周期性边界
        self.x_space = np.linspace(x_min, x_max, N, endpoint=False)
        self.dx = self.x_range / self.N
        self.sigma = sigma


    def dis(self, d):
        """
        计算周期性边界下的最短距离
        """
        d = np.remainder(d, self.x_range)
        d = np.where(d > 0.5 * self.x_range, d - self.x_range, d)
        return d
    
    def drift_velocity(self, Q, theta_target):
        '''
        计算特定角度 theta_target 处的漂移速度。
        计算公式
        $velocity \approx \int Q(\vartheta) * e^(\frac{-(\vartheta - theta_t)^2}{8 \sigma^2}) * sin(\frac{\vartherta - \tehta_t}{2})
        
        参数:
        Q (np.array): 长度为 N 的数组。近似取为 efficacy 变量 ux 。
        sigma (float): 对应文档中的 a_l，高斯波包的宽度参数。
        theta_target (float): 当前神经系统的中心角度（theta_t）。
        '''
        sigma = self.sigma
        # 校验输入维度
        if Q.shape[0] != self.N:
            raise ValueError(f"Q 的长度 ({Q.shape[0]}) 必须与网格点数 N ({self.N}) 相等")

        # 1. 计算积分变量 vartheta 与当前角度 theta_t 的差值
        # 对应公式中的 (vartheta - theta_t) 或相反，因为平方和sin的对称性，方向需注意
        # diff = vartheta - theta_target
        diff = self.dis(self.x_space - theta_target)

        # 2. 高斯项: exp(- (delta)^2 / 8a^2)
        # 
        gaussian = np.exp(-(diff**2) / (8 * (sigma**2)))

        # 3. 正弦项: sin((vartheta - theta_t) / 2)
        # 
        # 注意：这里 diff = x_space - theta_target，即 vartheta - theta_t，符号正确
        sine = np.sin(diff / 2.0)

        # 4. 被积函数组合
        # integrand = Q * Gaussian * Sine
        pre_int = Q * gaussian * sine

        # 5. 黎曼积分近似
        # int f(x) dx approx sum(f(x)) * dx
        velocity = np.sum(pre_int) * self.dx

        return velocity
    
