# Upstream MatCurvs Patch Registry

Every modification to the official checkout must be recorded here. Project-only
adapters remain under `matcurvs_patch/` and are not represented as upstream
changes.

## Baseline

```text
repository: https://github.com/yinliang420/matcurvs
commit: ee46694a364c769cc604b2dfaf0858319d91dee0
local checkout: /root/for_SICCAS/Mat-AI/matcurvs
```

## UP-001: checkpoint metrics-history normalization

Status: applied locally, verified.

File:

```text
training/foreground/train.py
```

Function:

```text
_validate_checkpoint_metrics_payload
```

Actual patch:

```text
matcurvs_patch/upstream/trainer_metrics_history.patch
```

### Defect

The validator called `_row_to_csv_strings(...)` without assigning its returned
normalized dictionary:

```python
normalized_row = dict(row)
_row_to_csv_strings(normalized_row)

current_row = dict(payload["current_row"])
_row_to_csv_strings(current_row)
```

`history` remained floats/NaN while `current_row` was also left raw. After
serialization and reload, arbitrary NaN identities and float/string
differences could make equality fail even when the rows were semantically
identical.

Observed error:

```text
Checkpoint current_row must match the final history row exactly
```

### Fix

```python
normalized_row = _row_to_csv_strings(dict(row))
current_row = _row_to_csv_strings(dict(payload["current_row"]))
```

### Why upstream behavior is wrong

The function name and subsequent comparisons show that CSV-string
normalization is intentional. Discarding the return value makes the contract
unenforceable for NaN-bearing metric rows.

### Verification

- patched `last.pt` loads;
- patched `best.pt` loads;
- both pass strict checkpoint schema and history validation;
- original warm-start run reproduces the failure;
- patched run completes without the history error.

The smoke model still has poor predictions (`pred_fg_ratio=0`) and is not a
usable checkpoint. That is a model-quality issue, separate from the fixed
checkpoint serialization contract.

## UP-002: AMP GradScaler and gradient clipping

Status: applied locally; verified.

File:

```text
training/foreground/engine.py
```

Function:

```text
train_one_epoch
```

Actual patch:

```text
matcurvs_patch/upstream/trainer_amp_stability.patch
```

### Defect

Training used CUDA fp16 autocast and directly called:

```python
loss.backward()
optimizer.step()
```

There was no GradScaler and no gradient clipping. Warm-starting from the local
checkpoint produced NaN losses, NaN objectness logits and NaN mask logits after
one epoch.

Observed:

```text
objectness_logits: [nan, nan, ..., nan]
mask_logits finite fraction: 0.0
```

### Fix

```python
scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
...
scaler.scale(loss).backward()
scaler.unscale_(optimizer)
torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
scaler.step(optimizer)
scaler.update()
```

This is an optimization/stability patch, not a claim that the original paper
recipe used exactly this implementation.

### Verification result

One-epoch warm-start after UP-002:

```text
train_loss: 0.436
real validation IoU: 0.434
real validation F1: 0.605
real pred_fg_ratio: 0.0577
real gt_fg_ratio: 0.0325
mask logits finite: 100%
objectness logits finite: 100%
```

Before UP-002, all objectness and mask logits became NaN.

Three-epoch warm-start:

```text
real foreground IoU: 0.5106
real foreground F1: 0.6761
real pred_fg_ratio: 0.0419
checkpoint history validation: passed
```

Official hybrid five-panel LR0.5 improved from 0% to 10%, but remains below
the active Plottracer-first alternative.

## Patch policy

For every future upstream code change:

1. create `matcurvs_patch/upstream/<short_name>.patch` from `git diff`;
2. record affected file/function;
3. record the observed failure and expected behavior;
4. record a deterministic test;
5. mark whether the patch is required for reproduction, safety or optimization.
