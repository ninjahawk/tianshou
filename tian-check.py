import gymnasium as gym, numpy as np
from tianshou.algorithm.algorithm_base import RandomActionPolicy
from tianshou.data import Batch
print("gym", gym.__version__)
S=gym.spaces
cases={"f64 narrow":S.Box(1,1.0000001,shape=(2,),dtype=np.float64,seed=0),"f16":S.Box(0,10,shape=(2,),dtype=np.float16,seed=0),"i32":S.Box(0,10,shape=(2,),dtype=np.int32,seed=0),"u8":S.Box(0,255,shape=(4,4),dtype=np.uint8,seed=0),"unbounded":S.Box(-np.inf,np.inf,shape=(2,),seed=0),"disc5":S.Discrete(3,start=5),"disc neg":S.Discrete(3,start=-2)}
try: cases["disc int8"]=S.Discrete(3,dtype=np.int8)
except TypeError as e: print("no dtype arg:",e)
for k,s in cases.items():
    try:
        p=RandomActionPolicy(s); a=p.map_action(p(Batch(obs=np.zeros((50,2)))).act); print(k, a.dtype, a.shape, "all valid:", all(s.contains(x) for x in a))
    except Exception as e: print(k,"ERR",type(e).__name__,e)
