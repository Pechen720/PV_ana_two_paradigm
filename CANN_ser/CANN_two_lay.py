import brainpy as bp
import brainpy.math as bm

class CANN1D_STP(bp.NeuGroupNS):
  def __init__(self, num=100, tau=0.01, tau_d=5, tau_f=0.3, U=0.5, 
                J0=0.1, k=0.002, a=0.3,
                tau_f_H=5., tau_d_H=0.3, U_H=0.2, 
                J0_H=4., k_H=0.1, a_H=0.3, 
                J0_HL=0.1, a_HL=0.3,
                A_enc=1., a_enc=0.2, A_res=0.1, a_res=0.3, 
                mu=0.1, mu_H=0.1, mu_enc=0.1, mu_res=0.2,
                z_min=-bm.pi/2, z_max=bm.pi/2, stop_time=None, **kwargs):
    super(CANN1D_STP, self).__init__(size=num, **kwargs)

    # 初始化参数
    self.tau = tau
    self.tau_f = tau_f 
    self.tau_d = tau_d 
    self.U = U
    self.J0 = J0
    self.k = k
    self.a = a
    self.tau_f_H = tau_f_H
    self.tau_d_H = tau_d_H
    self.U_H = U_H
    self.J0_H = J0_H
    self.k_H = k_H
    self.a_H = a_H
    self.J0_HL = J0_HL
    self.a_HL = a_HL
    self.A_enc = A_enc
    self.A_res = A_res
    self.a_enc = a_enc
    self.a_res = a_res    
    self.mu = mu
    self.mu_H = mu_H
    self.mu_enc = mu_enc
    self.mu_res = mu_res
      
    # 初始化特征空间相关参数
    self.z_min = z_min
    self.z_max = z_max
    self.z_range = z_max - z_min
    self.theta = bm.linspace(z_min, z_max, num, endpoint=False)
    self.rho = num / self.z_range
    self.dtheta = self.z_range / num

    # 初始化变量
    self.h = bm.Variable(bm.zeros(num))
    self.r = bm.Variable(bm.zeros(num))
    self.u = bm.Variable(bm.zeros(num)) 
    self.x = bm.Variable(bm.ones(num)) 
    self.h_H = bm.Variable(bm.zeros(num))
    self.r_H = bm.Variable(bm.zeros(num))
    self.u_H = bm.Variable(bm.zeros(num))
    self.x_H = bm.Variable(bm.ones(num))
    self.input = bm.Variable(bm.zeros(num))
    
    self.conn_mat = self.make_conn(self.theta, self.J0, self.a) 
    self.conn_mat_H = self.make_conn(self.theta, self.J0_H, self.a_H) 
    self.conn_mat_HL = self.make_conn(self.theta, self.J0_HL, self.a_HL)
    
    # 定义积分函数
    self.integral = bp.odeint(self.derivative)
    self.integral_u = bp.odeint(self.derivative_u)
    self.integral_H = bp.odeint(self.derivative_H)
    self.integral_u_H = bp.odeint(self.derivative_u_H)

    # [修改点 1] 处理 stop_time，如果是 None 则设为无穷大，保证类型一致性（Float）
    if stop_time is None:
        self.stop_time = 1e9  # 一个足够大的数字，相当于永不停止
    else:
        self.stop_time = float(stop_time)

  @property
  def derivative_u(self):
        du = lambda u, t, r:  (self.U- u) / self.tau_f + self.U * (1 - u) * r 
        return du

  @property
  def derivative(self):
    dx = lambda x, t, u, r:  (1 - x) / self.tau_d - u * x * r
    dh = lambda h, t, Irec, Iext, noise: (-h + Irec + Iext + noise) / self.tau
    return bp.JointEq([dx, dh])
  
  @property
  def derivative_u_H(self):
    du = lambda u, t, r: (self.U_H-u) / self.tau_f_H + self.U_H * (1 - u) * r 
    return du

  @property
  def derivative_H(self):
    dx = lambda x, t, u, r:  (1 - x) / self.tau_d_H - u * x * r
    dh = lambda h, t, Irec, Iext, noise: (-h + Irec + Iext + noise) / self.tau
    return bp.JointEq([dx, dh])
  
  def dist(self, d):
    d = bm.remainder(d, self.z_range)
    d = bm.where(d > 0.5 * self.z_range, d - self.z_range, d)
    return d

  def make_conn(self, theta, J0, a):
    assert bm.ndim(theta) == 1
    d = self.dist(theta - theta[:, None]) 
    Jxx = J0 * bm.exp(
      -0.5 * bm.square(d / a)) / (bm.sqrt(2 * bm.pi) * a) 
    return Jxx
  
  def make_conn_HL(self, theta, J0, a):
    assert bm.ndim(theta) == 1
    d = self.dist(theta - theta[:, None])
    Jxx = J0 * bm.exp(
      -0.5 * bm.square(d / a)) / (bm.sqrt(2 * bm.pi)) 
    return Jxx

  def get_stimulus_by_pos(self, pos, A, a):
    return A * bm.exp(-0.25 * bm.square(self.dist(self.theta - pos) / a))

  # [修改点 2] 使用 bm.cond 重构 update 函数
  def update(self, theta=None):
    current_time = bp.share['t']

    # --- 定义 "时停" 逻辑 (只冻结 u, x; h 正常积分) ---
    def frozen_step():
        # ====== Layer 1 (L) ======
        noise = self.mu * bm.random.randn(*bm.shape(self.u)) * bm.sqrt(bp.share['dt'])
        
        # 1. 计算 r (正常计算)
        h2 = bm.square(self.h)
        r = h2 / (1.0 + self.k * bm.sum(h2)) 
        self.r.value = r
        
        # 2. 计算电流 (使用冻结的 u, x)
        Irec = bm.dot(self.conn_mat, self.u * self.x * r)
        
        # 3. 积分更新 h，但忽略 x 的变化
        # self.integral 返回 (x_new, h_new)，我们只取 h_new
        # 注意：u 不更新，所以不调用 integral_u
        x_ignored, h_new = self.integral(h=self.h, u=self.u, x=self.x, t=current_time, 
                                         Irec=Irec, Iext=self.input, noise=noise, r=r, dt=bm.dt)
        
        # 4. 只更新 h
        self.h[:] = bm.where(h_new > 0, h_new, 0)
        # self.x 保持原值，不更新
        # self.u 保持原值，不更新


        # ====== Layer 2 (H) ======
        noise_H = self.mu_H * bm.random.randn(*bm.shape(self.u_H)) * bm.sqrt(bp.share['dt'])
        
        # 1. 计算 r_H
        h2_H = bm.square(self.h_H)
        r_H = h2_H / (1.0 + self.k_H * bm.sum(h2_H))
        self.r_H.value = r_H
        
        # 2. 计算电流
        Irec_H = bm.dot(self.conn_mat_H, self.u_H * self.x_H * r_H)
        Iext_H = bm.dot(self.conn_mat_HL, r)
        
        # 3. 积分更新 h_H，但忽略 x_H 的变化
        x_H_ignored, h_H_new = self.integral_H(h=self.h_H, u=self.u_H, x=self.x_H, t=current_time, 
                                               Irec=Irec_H, Iext=Iext_H, noise=noise_H, r=r_H, dt=bm.dt)
        
        # 4. 只更新 h_H
        self.h_H[:] = bm.where(h_H_new > 0, h_H_new, 0)
        # self.x_H 保持原值
        # self.u_H 保持原值

        # 重置外部电流 (BrainPy 标准操作)
        self.input[:] = 0

    # --- 定义 "正常运行" 逻辑 (全部更新) ---
    def normal_step():
        # ====== Layer 1 (L) ======
        noise = self.mu * bm.random.randn(*bm.shape(self.u)) * bm.sqrt(bp.share['dt'])
        h2 = bm.square(self.h)
        r = h2 / (1.0 + self.k * bm.sum(h2)) 
        self.r.value = r
        Irec = bm.dot(self.conn_mat, self.u * self.x * r)
        
        # 正常更新 u
        u = self.integral_u(u=self.u, t=current_time, r=r, dt=bm.dt)
        self.u.value = u
        
        # 正常更新 x 和 h
        x, h = self.integral(h=self.h, u=self.u, x=self.x, t=current_time, 
                             Irec=Irec, Iext=self.input, noise=noise, r=r, dt=bm.dt)
        self.h[:] = bm.where(h > 0, h, 0)

        # 【修改点】强制 x 不小于 0，防止数值崩坏
        #self.x.value = bm.maximum(x, 0.)
        self.x.value = x

        # ====== Layer 2 (H) ======
        noise_H = self.mu_H * bm.random.randn(*bm.shape(self.u_H)) * bm.sqrt(bp.share['dt'])
        h2_H = bm.square(self.h_H)
        r_H = h2_H / (1.0 + self.k_H * bm.sum(h2_H))
        self.r_H.value = r_H
        
        Irec_H = bm.dot(self.conn_mat_H, self.u_H * self.x_H * r_H)
        Iext_H = bm.dot(self.conn_mat_HL, r)
        
        # 正常更新 u_H
        u_H = self.integral_u_H(u=self.u_H, t=current_time, r=r_H, dt=bm.dt)
        self.u_H.value = u_H
        
        # 正常更新 x_H 和 h_H
        x_H, h_H = self.integral_H(h=self.h_H, u=self.u_H, x=self.x_H, t=current_time, 
                                   Irec=Irec_H, Iext=Iext_H, noise=noise_H, r=r_H, dt=bm.dt)
        self.h_H[:] = bm.where(h_H > 0, h_H, 0)
        self.x_H.value = x_H

        # 重置外部电流
        self.input[:] = 0

    # --- 执行条件判断 ---
    bm.cond(current_time > self.stop_time, frozen_step, normal_step)

  def reset_state(self):
    self.h[:] = 0
    self.r[:] = 0
    self.u[:] = 0
    self.x[:] = 1
    self.h_H[:] = 0
    self.r_H[:] = 0
    self.u_H[:] = 0
    self.x_H[:] = 1
    self.input[:] = 0