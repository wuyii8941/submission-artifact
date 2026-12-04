# Coverage and K2 (seed 2026, torch 2.16.0.dev20261125+cu132)

Line/branch coverage: real-time per-program coverage (tfk.livecov), branch = arc from a multi-exit line (cov_v1 definition), denominators from the installed torch. K2 = distinct Inductor-generated kernel names (triton_* / cpp_*) with the trailing number stripped (from cov_k2 observer). B = B_s2026 (turn<758) + B_s2026_r2; D = D_s2026 (turn<27) + D_s2026_r2; OAT = OAT_s2026 + OAT_s2026_x*_g* (first record per task id). Unique = items no other processed arm reached.

| arm | programs | with coverage | lines | branches | K2 | unique lines | unique branches | unique K2 |
|---|---|---|---|---|---|---|---|---|
| A TorchFuzz | 100000 | 99722 | 87124 | 16531 | 22949 | 4 | 5 | 13835 |
| B LLM+TorchFuzz | 100000 | 99821 | 99330 | 20303 | 61366 | 216 | 92 | 48894 |
| C Ours (TFK) | 100000 | 99980 | 107515 | 22732 | 42494 | 258 | 47 | 25623 |
| D Ours+LLM | 100000 | 99984 | 110077 | 23659 | 47002 | 398 | 178 | 29217 |
| OATest | 93693 | 93527 | 80838 | 14332 | 29982 | 963 | 363 | 29618 |
| WhiteFox | 90206 | 89894 | 100976 | 20732 | 6052 | 3314 | 1097 | 5158 |

## Curves vs program count

| arm | n=1000 | n=10000 | n=50000 | n=100000 |
|---|---|---|---|---|
| A TorchFuzz | 84754/15561/932 | 86339/16223/5047 | 87000/16497/14775 | 87124/16531/22949 |
| B LLM+TorchFuzz | 88030/16713/1418 | 93061/18218/8780 | 95023/18962/33531 | 99330/20303/61366 |
| C Ours (TFK) | 94208/18673/1059 | 104846/21720/6285 | 106961/22557/23746 | 107515/22732/42494 |
| D Ours+LLM | 91663/18019/1219 | 105843/22079/7011 | 108593/23184/26685 | 110077/23659/47002 |
| OATest | 78210/13246/1029 | 79924/13935/9127 | 80505/14202/22110 | - |
| WhiteFox | 82079/14710/189 | 92985/18380/1267 | 98196/20072/4035 | - |

Cells: lines/branches/K2. Figures: curves.png, curves.pdf (log x).

