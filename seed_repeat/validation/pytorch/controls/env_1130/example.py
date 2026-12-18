import sys, platform, torch, triton
from torch.utils.collect_env import get_pretty_env_info
print(sys.version, platform.libc_ver(),torch.__version__,torch.version.git_version,triton.__version__)
print(get_pretty_env_info())
