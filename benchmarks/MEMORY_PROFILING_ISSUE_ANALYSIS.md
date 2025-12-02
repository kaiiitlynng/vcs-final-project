# Memory Profiling Issue Analysis

## 🔍 Issue Summary

When running `benchmark_main.py`, the "Memory profiling" section (Step 3/4) appears to hang or skip silently, especially when running on CPU. No "batch size..." messages are printed, making it unclear if the section is running.

## 📊 Root Cause Analysis

### Issue 1: Missing Print Statement for Batch Size

**Location:** `benchmark_main.py:131-148`

**Problem:** The memory profiling loop does NOT print which batch size is being tested.

**Comparison with Throughput Section:**

```python
# Throughput section (GOOD) - Lines 107-125
for bs in batch_sizes:
    print(f"\n  Testing batch size: {bs}")  # ✓ Prints batch size
    dataloader = create_dataloader(...)
    throughput_result = benchmark_throughput(...)
    print(f"  ✓ Throughput: {throughput_result['throughput_samples_per_sec']:.2f} samples/sec")

# Memory profiling section (BAD) - Lines 131-148
for bs in batch_sizes:
    # ✗ NO print statement for batch size
    batch_data = {...}
    memory_result = measure_memory_footprint(...)

    if self.device == 'cuda':
        print(f"  Batch size {bs}: Peak {memory_result['peak_gb']:.2f} GB")
    # ✗ Nothing printed if device == 'cpu'
```

### Issue 2: Silent Execution on CPU

**Location:** `benchmark_main.py:147-148`

**Problem:** Print statement is ONLY executed when `device == 'cuda'`:

```python
if self.device == 'cuda':
    print(f"  Batch size {bs}: Peak {memory_result['peak_gb']:.2f} GB")
# When device == 'cpu', NOTHING is printed
```

**Result when running on CPU:**
- The section header prints: `"📊 [3/4] Running memory profiling..."`
- Then complete silence for all batch sizes
- User sees no feedback, assumes it's stuck or skipped
- But actually, the loop IS running and storing results

### Issue 3: Error Results on CPU

**Location:** `benchmark_utils.py:195-196`

**Problem:** When `device != 'cuda'`, the function returns an error instead of metrics:

```python
def measure_memory_footprint(..., device: str = 'cuda') -> Dict[str, Any]:
    if device != 'cuda':
        return {'error': 'Memory profiling only available for CUDA devices'}
```

**Impact:**
- Results are stored: `self.results['benchmarks']['memory'][str(bs)] = memory_result`
- But the value is `{'error': '...'}`  instead of actual metrics
- This error is never shown to the user during execution

## 🧪 Test Results

Created `test_memory_profiling.py` to isolate the issue.

**Output on CPU:**
```
======================================================================
MEMORY PROFILING
======================================================================

Testing batch size: 1
  Result: {'error': 'Memory profiling only available for CUDA devices'}
  ⚠ Batch size 1: Memory profiling only available for CUDA devices

Testing batch size: 4
  Result: {'error': 'Memory profiling only available for CUDA devices'}
  ⚠ Batch size 4: Memory profiling only available for CUDA devices

Testing batch size: 8
  Result: {'error': 'Memory profiling only available for CUDA devices'}
  ⚠ Batch size 8: Memory profiling only available for CUDA devices
```

**Note:** The test script DOES print batch sizes because I added explicit print statements.

## ✅ Recommended Fix

### Fix 1: Add Batch Size Print Statement (Minimal Fix)

Add a print statement before processing each batch size:

```python
# Line 131 in benchmark_main.py
for bs in batch_sizes:
    print(f"\n  Testing batch size: {bs}")  # ADD THIS LINE

    # Create batch
    batch_data = {...}
```

### Fix 2: Add CPU Feedback (Better UX)

Provide feedback for both CUDA and CPU:

```python
# Lines 147-148 in benchmark_main.py
if self.device == 'cuda':
    print(f"    ✓ Peak memory: {memory_result['peak_gb']:.2f} GB")
else:
    # Show that CPU memory profiling was skipped
    print(f"    ⚠ Skipped (CUDA only)")
```

### Fix 3: Complete Fix (Best Practice)

Combine both improvements for full visibility:

```python
# Memory profiling section - Lines 131-149
for bs in batch_sizes:
    print(f"\n  Testing batch size: {bs}")  # Show progress

    # Create batch
    batch_data = {
        'image': [test_data[i % len(test_data)]['image'] for i in range(bs)],
        'text': [test_data[i % len(test_data)]['text'] for i in range(bs)]
    }

    memory_result = measure_memory_footprint(
        self.model,
        self.processor,
        batch_data,
        device=self.device
    )

    self.results['benchmarks']['memory'][str(bs)] = memory_result

    # Provide feedback for both CUDA and CPU
    if self.device == 'cuda':
        print(f"    ✓ Peak memory: {memory_result['peak_gb']:.2f} GB")
    else:
        print(f"    ⚠ Skipped (CUDA only)")
```

## 📋 Summary

**What's Happening:**
1. ✓ Memory profiling IS running
2. ✓ Results ARE being recorded
3. ✗ No batch size messages are printed
4. ✗ No feedback on CPU (silent execution)

**Why It Appears Broken:**
- User sees no output, assumes the section is stuck
- Especially confusing on CPU where nothing prints at all

**Simple Fix:**
- Add `print(f"\n  Testing batch size: {bs}")` at line 132
- Add CPU feedback message in the else clause

**Files Affected:**
- `benchmark_main.py:131-148` (memory profiling section)

**Testing:**
- Test script created: `test_memory_profiling.py`
- Confirms issue exists in original code
- Shows fix works correctly
