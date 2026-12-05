"""Public entry for paged FP8 sparse attention on Ascend 950DT."""
from .qsfa_group_wide import run
_MODE2_MAX_PAGES_PER_SEQ = 8192
_MODE2_SINGLE_LAUNCH_ROWS = 1 << 19
