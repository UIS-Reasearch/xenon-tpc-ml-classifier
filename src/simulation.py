import numpy as np
DT = 10e-9; NS = 1024; RNG = np.random.default_rng(42)
def gen_S1(): return RNG.normal(0,1,NS)
def gen_S2(): return RNG.normal(0,1,NS)
def gen_SE(): return RNG.normal(0,1,NS)
def make_dataset(n=100):
    waves, labs = [], []
    for lab, fn in [("S1",gen_S1),("S2",gen_S2),("SE",gen_SE)]:
        for _ in range(n): waves.append(fn()); labs.append(lab)
    return np.stack(waves,0), np.array(labs)
