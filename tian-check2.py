import gymnasium as gym, numpy as np
from tianshou.data import Batch, ReplayBuffer
b=ReplayBuffer(4); t=lambda a: Batch(obs=np.zeros(1),act=a,rew=0.,terminated=False,truncated=False,obs_next=np.zeros(1),info={})
b.add(t(np.zeros(1,np.float32))); b.reset(); b.add(t(np.array([0.1],np.float64))); print("after reset:", b.act.dtype)
