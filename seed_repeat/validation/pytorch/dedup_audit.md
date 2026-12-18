# Dedup audit

## 1. A case recorded under two roots
- total duplicated case ids: **0**

## 2. Cross-catalogue assignments (TVM program, PyTorch M id)
- none

## 3. Study-local cluster matching a catalogue rule
- none

## 4. Near-duplicate study-local clusters
- crash clusters with an identical message but different ids: **0**
- mechanism families split into several ids by an embedded shape/stride/arg name: **1**
  - `BackendCompilerFailed: backend='inductor' raised: AssertionError: Please convert all Tensors to FakeTensors fi` -> ['S068_BackendCompilerFailed_backend_induct', 'S069_BackendCompilerFailed_backend_induct']

