# Scheduler Contract

This document pins the public scheduling contract for `cvkit`. It is the source of truth for buffer placement, execution context, capability nodes, and explicit transfer. Implementation of `classicdet` as a graph node comes after this contract.

Related documents:

- `docs/ARCHITECTURE.md`
- `docs/STATUS.md`

## Ownership

| Concern | Owner |
|---|---|
| where a frame lives, and its pixel format | media |
| whether to copy H2D / D2H, which stream to use, when to wait | `cvkit` scheduler |
| resize / gray / morphology kernels | image operators |
| ViBe update, task preprocess / infer / postprocess | capability node |
| how multiple capabilities are combined | solution config |

Media declares location. The scheduler places buffers. A capability node only computes on already-placed buffers.

## Image Location

`cvkit::infer::ImageValue` is the placed image carrier.

- `host`: pixels live in `frame.data`. `external_data` is reserved for a host external view.
- `cuda` / `npu`: pixels live in `external_data`. `frame.data` stays empty. `storage_owner` keeps the buffer alive.
- `is_placed()` is true only when the declared location has a valid layout.
- `pixel_data()` returns the host or device pointer for that location.

`MaskValue` uses the same location fields. Current DL tasks still emit host masks. A CUDA foreground mask stores pixels in `external_data` and leaves `frame.data` empty.

`cvkit::core::MemoryDevice` is the scheduler-facing location enum. `cvkit::infer::MemoryDevice` remains the infer-facing mirror with the same values. `to_core_memory()` / `to_infer_memory()` convert between them.

## ExecContext

Public header: `include/cvkit/core/exec.h`

- host: `queue` must be null; the node finishes on the calling thread
- cuda: `queue` is a scheduler-owned `cudaStream_t` passed as `void*`
- a capability node must not create a stream, must not copy H2D / D2H, and must not synchronize for the scheduler

## Capability Node

Public headers:

- `include/cvkit/core/capability.h`
- `include/cvkit/infer/capability.h`

Traditional algorithms and DL tasks stay separate implementations. On the scheduler they share `ICapability`:

- `desc()` publishes name, kind, native memory, and IO ports
- `reset()` is optional and defaults to success
- `run()` consumes `TaskInput` and writes `TaskOutput`

Inputs and outputs must already sit on `desc().native_memory`. `ExecContext.memory` must match that native memory. The node fails when a buffer is not placed; it does not copy to recover.

## Explicit Transfer

Public header: `include/cvkit/core/transfer.h`

`required_transfer(from, to)` returns:

- `none` when locations already match
- `host_to_cuda` or `cuda_to_host` for the supported pair
- `unsupported` for any other pair, including `npu` until that path exists

The scheduler inserts a transfer only when this function says one is required. Downstream host readers cause an explicit D2H after the scheduler wait. Implicit copies inside a capability node, task pipeline, or backend session are outside this contract and will be removed in later steps.

## classicdet Alignment

`classicdet` already follows the algorithm side of this contract:

- `ImageView` carries pointer, size, format, and host / cuda location
- `ExecContext` carries memory and queue
- CUDA work is submitted on the caller stream
- the library does not upload, download, or synchronize

The mapping into `cvkit` is:

| classicdet | cvkit |
|---|---|
| `ImageView` | placed `ImageValue` or `MaskValue` |
| `ExecContext` | `cvkit::core::ExecContext` |
| `BackgroundModel::NativeMemory()` | `CapabilityDesc::native_memory` |
| `Reset` / `Update` | `ICapability::reset` / `run` |
| `Foreground()` | `mask` output |

`cvkit` will own the adapter, stream, wait, and any H2D / D2H. `classicdet` keeps its own public types.

## Current Implementation Gap

This contract is now public. The running infer path still has known gaps, which later steps will close:

- `classicdet` is not yet an `ICapability` graph node
- TensorRT sessions still create their own stream
- some CUDA preprocess fallbacks still copy D2H inside the task
- `cvkit::image::resize` still uses OpenCV
