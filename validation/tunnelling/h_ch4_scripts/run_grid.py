import warnings; warnings.filterwarnings("ignore")
from catrina import rpmd_reduced as RR
RR.compute_grids(path="/home/claude/work/hch4/hch4_grids.json", log=lambda s: print(s, flush=True))
