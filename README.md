# GPU Matrix Multiplication

Optimised CUDA matrix-multiplication kernel (course assignment, SPP - Systems Programming for Performance).

## Optimisations

- **Tiled computation** with `32 x 32` tiles in shared memory
- **Bank-conflict avoidance** - shared arrays padded by `+1` column
- **Double buffering** of shared-memory tiles with software prefetch of the next tile
- **Register blocking & unrolling** - 8 elements processed per iteration for instruction-level parallelism (ILP)
- **FMA accumulation** for fused multiply-add
- **Host-side batching** - rows of `A` are streamed in batches (`BATCH_SIZE=1024`)
- **Pinned memory** for faster host-device transfers
- **Two CUDA streams** to overlap computation with data transfer

## Build & Run

```bash
bash runner_script.sh   # or use the provided CMake build
```
