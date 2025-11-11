from collections import deque
import numpy as np

class AverageMeter:
    """Computes and stores the average and current value"""
    def __init__(self, name, fmt=':f'):
        self.name = name
        self.fmt = fmt
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count if self.count != 0 else 0

    def __str__(self):
        fmtstr = "{name}:{val" + self.fmt +"}"
        return fmtstr.format(**self.__dict__)

from collections import deque
import numpy as np

class RollingAverageMeter:
    """Maintains a moving (rolling) average over the last N updates."""
    def __init__(self, name: str, window_size: int = 20, fmt: str = ":.4f"):
        self.name = name
        self.fmt = fmt
        self.window_size = window_size
        self.values = deque(maxlen=window_size)
        self.val = 0.0
        self.avg = 0.0
        self.count_total = 0  # total number of updates since reset
        self.count_window = 0  # number of values currently in window

    def reset(self):
        self.values.clear()
        self.val = 0.0
        self.avg = 0.0
        self.count_total = 0
        self.count_window = 0

    def update(self, val: float):
        self.val = val
        self.values.append(val)
        self.count_total += 1
        self.count_window = len(self.values)
        self.avg = float(np.mean(self.values)) if self.values else 0.0

    def __str__(self):
        return f"{self.name}: {self.avg:{self.fmt}} (n={self.count_window}/{self.count_total})"
