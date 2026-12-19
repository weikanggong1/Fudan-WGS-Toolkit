"""Compressed genotype state identifiers and input checks."""
import numpy as np
STATE_ENCODING='ref-homo-first-six-v1'
MAPPING=[[2,2],[1,2],[0,2],[0,0],[1,1],[0,1]]
def _integer(v,name):
 if type(v) is not int or v<0:raise ValueError(name+' must be a nonnegative integer')
 return v

def _states(states):
 s=np.asarray(states)
 if s.ndim!=2 or s.dtype.kind not in 'iu' or s.dtype.kind=='b':raise ValueError('states must be a 2D integer array')
 if s.size and (s.min()<0 or s.max()>5):raise ValueError('Only six states 0..5 are valid')
 return s

def _zstd():
 try:import zstandard
 except ImportError as e:raise ImportError('Explicit optional zstandard package is required for compression') from e
 return zstandard
