import brainpy as bp
import brainpy.math as bm



class CANN1D_STP_single(bp.NeuGroupNS):
  def __init__(self, num=100, tau=0.01, tau_d=5, tau_f=0.3, U=0.5, 
                J0=0.1, k=0.002, a=0.3,
                A_enc=1., a_enc=0.2, A_res=0.1, a_res=0.3, 
                mu=0.1, mu_enc=0.1, mu_res=0.2,
                z_min=-bm.pi/2, z_max=bm.pi/2, **kwargs):
    super(CANN1D_STP_single, self).__init__(size=num, **kwargs)

    # 初始化参数
    self.tau = tau
    self.tau_f = tau_f #time constant of u
    self.tau_d = tau_d #time constant of x
    self.U = U
    self.J0 = J0
    self.k = k
    self.a = a
    self.A_enc = A_enc
    self.A_res = A_res
    self.a_enc = a_enc
    self.a_res = a_res    
    self.mu = mu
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
    self.u = bm.Variable(bm.zeros(num)) #neuro-transmitter release probability
    self.x = bm.Variable(bm.ones(num)) #neuro-transmitter available fraction
    self.input = bm.Variable(bm.zeros(num))
    self.conn_mat = self.make_conn(self.theta,self.J0,self.a) 
    
    # 定义积分函数
    self.integral = bp.odeint(self.derivative)
    self.integral_u = bp.odeint(self.derivative_u)

  # 微分方程
  @property
  def derivative_u(self):
    du = lambda u, t, r: (0.05-u) / self.tau_f + self.U * (1 - u) * r  #please set inner bias to allow approximation
    return du

  @property
  def derivative(self):
    dx = lambda x, t, u, r:  (1 - x) / self.tau_d - u * x * r
    dh = lambda h, t, Irec, Iext, noise: (-h + Irec + Iext + noise) / self.tau
    return bp.JointEq([dx, dh])

  # 将距离转换到[-z_range/2, z_range/2)之间
  def dist(self, d):
    d = bm.remainder(d, self.z_range)
    d = bm.where(d > 0.5 * self.z_range, d - self.z_range, d)
    return d

  # 计算连接矩阵
  def make_conn(self, theta, J0, a):
    assert bm.ndim(theta) == 1
    d = self.dist(theta - theta[:, None])  # 距离矩阵
    Jxx = J0 * bm.exp(
      -0.5 * bm.square(d / a)) / (bm.sqrt(2 * bm.pi) * a) 
    return Jxx
  
  def make_conn_HL(self, theta, J0, a):
    assert bm.ndim(theta) == 1
    d = self.dist(theta - theta[:, None])  # 距离矩阵
    Jxx = J0 * bm.exp(
      -0.5 * bm.square(d / a)) / (bm.sqrt(2 * bm.pi)) 
    return Jxx

  # 获取各个神经元到pos处神经元的输入
  def get_stimulus_by_pos(self, pos, A, a):
    return A * bm.exp(-0.25 * bm.square(self.dist(self.theta - pos) / a))

  def update(self, theta=None):
    noise = self.mu*bm.random.randn(*bm.shape(self.u))* bm.sqrt(bp.share['dt'])
    h2 = bm.square(self.h)
    r = h2 / (1.0 + self.k * bm.sum(h2)) 
    self.r.value = r
    Irec = bm.dot(self.conn_mat, self.u*self.x*r)
    u = self.integral_u(u=self.u, t=bp.share['t'], r=r, dt=bm.dt)
    self.u.value = u
    x, h = self.integral(h=self.h, u=self.u, x=self.x, t=bp.share['t'], Irec=Irec, Iext=self.input, noise=noise, r=r, dt=bm.dt)
    self.h[:] = bm.where(h>0,h,0)
    self.x.value = x

    self.input[:] = 0.  # 重置外部电流
