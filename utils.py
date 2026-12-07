import os
import random

import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    """Fix all random seeds so that experiments can be reproduced by every team member."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
