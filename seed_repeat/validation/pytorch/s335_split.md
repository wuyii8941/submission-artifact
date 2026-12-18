# S335 按原始错误重新切分

共 5831 例，9 个机制键。

| 机制键 | 案例 |
|---|---:|
| `nvcc/NVRTC failed, diagnostic truncated out of the saved tail` | 5823 |
| `<n>) + (ax2_0 * <n>)) + (((int)threadIdx.y) * <n>)) + ((int)threadIdx.x));` | 1 |
| `_v134 = ((((int)threadIdx.x) * <n>) + <n>);` | 1 |
| `int cse_v134 = ((((int)threadIdx.x) * <n>) + <n>);` | 1 |
| `ed but never referenced` | 1 |
| `^` | 1 |
| `<n>): warning #<n>-D: variable "cse_v135" was declared but never referenced` | 1 |
| `int cse_v1 = (((int)blockIdx.x) * <n>);` | 1 |
| `e_v2 = (ax1_0 * <n>);` | 1 |
