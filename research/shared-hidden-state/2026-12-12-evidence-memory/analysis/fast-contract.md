# Exact two-edge contraction for training

[ustat_fast.py](../ustat_fast.py) specializes the [full operator](../ustat_state.py) to a measured start, a supervised cut at orders one and two, and a terminal root. The cut suffices for any one additional root query. For deeper paths, later second moments or truncation diagnostics, retain the full four-order state described in [the model design](core-rebuild.md). All tensors below are unnormalized.

## Calling convention

Let $B$ be the number of bags times the number of axes, flattened in one consistent order. An observed **State** has shapes $[B,4]$, $[B,4,4]$, $[B,4,4,4]$ and $[B,4,4,4,4]$. Each logits tensor has shape $[B,10,4]$ in lexicographic upper-triangular order. Match dtype and device throughout, using float32 or float64. The fixed binary weight **pair** defaults to 0.25 and lies in $[0,1]$.

| Call | Result |
| --- | --- |
| **pack(start)** | Tensor $[B,21,20]$, independent of both rule tables. Optional for every call. |
| **step1(start, first, pair=.25)** | **Cut(u1,u2)** with shapes $[B,4]$ and $[B,4,4]$. Accepts a State or its packed tensor. |
| **step2(state, second, pair=.25, detach=False)** | Root tensor $[B,4]$. Accepts a Cut, a State or its packed tensor. |
| **rollout(start, first, second, pair=.25, direct=False, detach=False)** | Returns the cut and terminal root. In the direct arm the second call reads the original input. |

For a delayed-action test, call **step1** exactly once before supplying any suffix. Evaluate **step2** on that same cut for every allowed suffix. No function mutates the input. The first moment may be a view of a larger workspace. Clone each cut tensor when compact independent storage is required. Keep the program order, feature schema, model identity and clock alongside the tensors. In the original RNA helper pass a normalized root tensor, such as **read(cut)** or the terminal tensor divided by its row sum. A Cut is a separate named tuple and cannot be passed directly as a full State to the RNA helper.

**detach=True** in rollout removes only the terminal gradient path into the predicted middle. Cut losses still train the first step. In the direct arm that path is already absent and the switch has no effect. Calling **step2** with the switch explicitly detaches the incoming features only. Shared model weights can still receive gradients via the second logits. A detached model with the same weights has identical forward predictions. This test concerns training gradients.

**direct=True** leaves the first prediction and cut losses available. The caller must supply independently predicted second logits using the allowed entire schedule for the reset baseline. Both modes use the same matrix contraction shapes. Match the observation budget, head capacity and training budget externally. A reset is quadratic in the original population composition, while two composed rules can be quartic. Retain the separate free Bernstein direct control and the exact compiled equality check from the full operator.

## Algebra

Flatten ordered input pairs in row-major order. Write $u=U_1$, $V=U_2$, $W=U_3$ reshaped to $16\times4$ and $T=U_4$ reshaped to $16\times16$. The row vector $v$ is the flattening of $V$. Let $A$ denote the four tied diagonal rows and $C$ the sixteen ordered pair rows gathered after softmax. For $\lambda=$ **pair**, form

$$
K=\begin{bmatrix}(1-\lambda)A\\ \lambda C\end{bmatrix},
\qquad
Z=\begin{bmatrix}u&v\\V&W^\top\\W&T\end{bmatrix}.
$$

The top row of $ZK$ is the first root. Multiply the remaining twenty rows of $ZK$ on the left by $K^\top$ to recover the second moment

$$
V'=(1-\lambda)^2 A^\top V A
+\lambda(1-\lambda)(A^\top W^\top C+C^\top W A)
+\lambda^2 C^\top T C .
$$

The second rule needs only $[u',\operatorname{vec}(V')] K_2$. This expansion reproduces each term of the reference calculation for arbitrary input entries, including perturbations away from the symmetric moment manifold. Thus the derivatives agree even when treating the four moment tensors as independent arguments. Reconstructing the lower orders by marginalizing $U_4$ would in general change those derivatives. At a valid measured start, each cut order and the terminal root carry unit mass up to floating-point roundoff.

## Cost and test protocol

The two-edge path uses three batched matrix products with $21\cdot20\cdot4+4\cdot20\cdot4+1\cdot20\cdot4=2080$ scalar multiply-accumulate operations per row. In the current full reference the first two orders require 1808 per edge, the extra third-order contractions require 1280 and the fourth requires 4096. Calling it twice uses 14,368. These counts exclude normalization, scalar weights, indexing, concatenation and backward work. The block form recomputes both mixed terms to keep the number of separate products small. It makes no claim of optimal arithmetic or measured speed.

A packed input stores 420 scalars per row versus 340 for all four original tensors. Keeping both costs 760 scalars. Cache it only for a fixed initial encoder, cell sampling, ordering and program map. For trainable or resampled inputs build it in each forward pass to preserve gradients and avoid stale graphs. Only fixed row indices and scalar weights are cached automatically.

Run from EM12 using a CPU or CUDA device string. Both functions return JSON-compatible dictionaries without writing files.

* **check(device='cpu')** compares raw and packed calculations to the full reference in both dtypes, using padded bags of four through ten cells, binary weights 0, 0.25, 0.61 and 1, and standard, reset and detached modes. It checks the two supervised cut tensors, terminal root, nonnegativity, unit mass, an asymmetric vector-Jacobian product for all four input tensors and both logits, terminal gradient routing and the compiled Bernstein prediction. For strict comparisons disable autocast and reduced-precision TF32 matrix multiplication. The tolerances are $10^{-11}$ and $5\times10^{-6}$ in float64 and float32 respectively.
* **benchmark(device='cpu', dtype=torch.float32, batch=512, repeats=20)** returns mean wall milliseconds for full, raw and packed routes, separately for rollout and direct reset. It measures the one-off pack cost separately. Each measurement has three warm-up calls and synchronizes CUDA before and after timing. The forward-plus-backward timing uses squared losses at the two cut moments and the root with gradients to both logits. It excludes encoder training, optimizer steps, data loading and model heads. Record the actual CPU thread setting and GPU precision mode. Repeat on the target batch sizes before choosing a cache policy.

The reference uses its existing rule lookup, including device transfers of the CPU pair index on CUDA. The fast path caches that index and the mixing weights. A measured timing difference therefore combines contraction work, lookup, transfers and eager framework overhead. It cannot be attributed to the multiply-accumulate count alone.
