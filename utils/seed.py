# =============================================================================
# utils/seed.py
# Reproducibility — fix all random seeds
# =============================================================================

import random
import numpy as np
import torch
from config.config import SEED


def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
