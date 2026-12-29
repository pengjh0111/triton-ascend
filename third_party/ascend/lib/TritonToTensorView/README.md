# TTIR memory recognition

The Ascend backend runs `--recognize-tensor-view` before pointer
structuring. It matches individual operations. The source kernel needs
no new language primitives. Disable the pass with `enable_tensor_view=False`
for comparison. Pure SIMT, block batching and builds with the distributed
module loaded bypass it.

## Access contracts

| Input | Encoding and proof |
| --- | --- |
| Aligned range, grid-stride IV or sum of aligned origins | Partition. Keep the i32 block product, including wrap. A signed upper-only comparison admits negative offsets, so shift the descriptor origin where necessary. |
| Aligned loop-carried range | A signed unit-step loop must advance by exactly one tile. Reconstruct the scalar origin in i32, including zero iterations on exit. |
| Byte-backed bool mask | Require the i1 to i8 pointer cast in global memory and the true provenance marker. Preserve byte loads and the marker for nonzero comparisons and integer extensions. |
| Uniform load | Read one element and broadcast. For an aligned prefix, guard the read with the first lane and restore the original inactive values when provided. |
| Native i64 subtile | Retain the wide base product. Use a local extent clamped to the tile without forming an overflowing end. Combine independent scalar guards. Split an i32 displacement only with a signed no-wrap proof. |
| Bounded i64 row gather | With a sign-extended i32 pitch and row bound, keep the complete row predicate and substitute an invalid coordinate before lowering. Require a contiguous column axis. |
| Windows | Strided. Preserve physical element pitch separately from traversal. Overlap needs an explicit no-wrap proof or widened addition. |
| Broadcast rows and columns | Reconstruct logical axes across pointer broadcasts. Preserve dynamic pitch when multiplication was widened or declared signed-no-wrap. Check destination separation in either physical order. |
| Quotient times divisor plus remainder | Recover the dividend only for identical signed operands and the same divisor and pitch. A uniform extra guard selects an empty extent. |
| `make_tensor_ptr` and direct `advance` chains | Preserve logical shape/stride ordering. Sign-extend each advance before addition. Clip only checked dimensions, offset the base for unchecked dimensions, preserve zero or floating NaN padding. Reject writes without a disjoint layout proof. |
| Explicitly bounded index vectors | Gather on the existing coordinates. Preserve sparse row predicates without expanding the index across columns. Keep paired per-lane coordinates out of Cartesian views. |
| Mask-derived gather bounds | Follow conjunctions on the same SSA index, including reversed comparisons. A nonnegative clamp can prove the lower bound. An unsigned comparison needs a nonnegative upper bound in signed index space. Preserve unrelated mask terms. |
| Paired row and column indices | Keep the original flat i64 coordinate. Require independent lower and upper proofs on both coordinates, i32-derived bounds and a physical pitch identical to the column bound. A paired gather does not authorize a scatter. |
| Inclusive sum of bits minus one | Active lanes with their bit set have distinct in-range indices. Reuse the scan, fold uniform i64 block offsets into the base, and use the complete mask to invalidate inactive indices. |
| Binary search | Recognize `lo + (hi - lo) / 2` only for initially zero low, a uniform upper bound and guarded updates that preserve or narrow both bounds. Require the same active predicate on the read. |
| Unsigned remainder, bit mask, XOR or rotation | Bounded reads. Writes require a proved permutation, an injective constant vector or the active prefix-sum proof above. |

No runtime uniqueness test, index reduction or extra data read is introduced.
A residual predicate can require one select with a negative sentinel.
Only newly generated loop-invariant scalar and descriptor operations are
eligible for motion. Loads, stores and existing computations stay in place.

## Intentional exclusions

- A sum of two loaded offsets with no extent cannot be clipped safely.
  A row-varying address and a per-row column index also cannot be split
  into independent axes without a lane correspondence proof.
- An i32 pitch product may wrap before sign extension. Replacing it with
  an index-width stride would change addresses. For example, sparse KV
  rows need either wider arithmetic or a no-wrap proof.
- An arbitrary mask on dense writes, a loop-carried block pointer with
  unknown updates, or possible write collisions stay on the original path.
  Atomic reductions retain their original operations and attributes.
  Unmarked pointer reinterpretations never receive the bool-specific rewrite.

## Regression

From a configured Ascend build with the patched `triton-opt` on PATH:

```sh
for f in third_party/ascend/unittest/Conversion/TensorView/{recognize,coverage,bounded-gather}.mlir; do
  triton-opt "$f" --recognize-tensor-view --canonicalize --cse --verify-each | FileCheck "$f"
done
```

The tests include a mismatched pitch, an unguarded midpoint, an unproved
scatter, and an unchecked block dimension. The search fixture checks
that descriptor construction moves outside the loop.
