# Architecture

`cvkit` is the vision/media domain layer above `basekit`.

```text
app
  -> cvkit
    -> basekit
      -> third-party dependencies
```

This document describes the current internal architecture of `cvkit`, with emphasis on:

- `cvkit::infer`
- task graph execution
- backend session design
- task-oriented preprocess/postprocess layering
- the current host-first, device-aware data contract

Related style guidance:

- `docs/CODING_STYLE.md`

It reflects the repository's current implementation state. Planned directions are called out explicitly and should not be read as already implemented behavior.

The public scheduler contract lives in `docs/CONTRACT.md`. `classicdet` is available as a `background_model` capability session. DL `Model` owns stream, wait, and explicit H2D / D2H; task pipelines and TensorRT sessions compute on already-placed buffers.

## Goals

The current architecture is designed to support:

- multiple inference backends
- multiple task families
- graph-aware execution and tracing
- gradual migration toward device-aware data flow
- strict separation between:
  - task semantics
  - backend execution
  - example-only glue

The design explicitly avoids baking third-party runtime types such as ONNX Runtime, TensorRT, or OpenVINO objects into public headers.

## High-Level Layout

Current major components:

- `cvkit::core`
  - vision-side base types such as `Frame`, `ImageDesc`, `Detection`, and `BBox`
  - scheduler contract types: `ExecContext`, `CapabilityDesc`, and explicit `TransferKind`
- `cvkit::media`
  - frame input and media backend selection
- `cvkit::image`
  - image operations shared by inference paths; linear `resize` uses vendored `imgkit` from `depends/imgkit` when `CVKIT_ENABLE_IMGKIT=ON`, otherwise OpenCV
  - infer host uint8 linear resize calls this operator; class-mask `INTER_NEAREST` and float32 logits resize still use OpenCV
- `cvkit::infer`
  - backend sessions, task graph, task pipelines, async execution, and debug/export helpers

Inside `cvkit::infer`, the layering is:

```text
Model
  -> TaskGraph
    -> Graph Nodes
      -> Task Pipelines / Task Helpers
        -> Backend Sessions
```

More concretely:

- `Model`
  - public entrypoint used by examples, tests, and consumers
  - owns the DL scheduler runtime: placement, CUDA stream, wait, and explicit H2D / D2H
- `TaskGraph`
  - internal execution graph with node metadata, explicit/data-driven dependencies, and trace collection
- graph nodes
  - bridge `TaskInput`/`Packet` data into concrete task execution steps
- task pipelines and helpers
  - perform preprocess, task-level orchestration, and postprocess
- backend sessions
  - execute tensor workloads through ONNX Runtime, TensorRT, or OpenVINO

## Public API Surface

Key public headers:

- `include/cvkit/infer/model.h`
- `include/cvkit/infer/task_io.h`
- `include/cvkit/infer/task_schema.h`
- `include/cvkit/infer/session.h`
- `include/cvkit/infer/tensor_io.h`
- `include/cvkit/infer/debug.h`

The central public object is `cvkit::infer::Model`.

Current public responsibilities of `Model`:

- load a task/backend configuration via `ModelSpec`
- expose backend/session metadata via `session_info()`
- run synchronously via `run_sync(...)`
- run asynchronously via `submit(...)`
- optionally apply model-level tiled inference via `set_tile_options(...)`
- expose graph/debug info for tracing and JSON export

`Model` is intentionally an orchestration layer. It should not grow backend-specific logic or task-specific tensor packing.

### Model-Level Tiled Inference

Tiled inference is a `Model`-level execution strategy, not a special case inside `face_detection`.

The implementation lives in:

- `src/infer/tile_runner.h`
- `src/infer/tile_runner.cpp`

The public switch is:

- `TileOptions`
- `Model::set_tile_options(...)`
- `Model::tile_options()`

Current behavior:

- tiling is enabled only when `TileOptions::enabled` is true and both tile dimensions are positive
- the current source must be a host-accessible, packed `image`
- the source image is cropped into overlapping host tiles
- each tile reuses the same loaded task pipeline and backend session
- tile outputs are merged back into source-image coordinates
- `last_graph_trace()` records one aggregate `tiled_inference` entry plus one `tile_N` entry per tile for both `run_sync(...)` and `submit(...)`
- graph JSON version `6` includes structured top-level `tiling` metadata and per-trace `tile_info`, while keeping the readable trace message

Current merge support:

- `detection` and `face_detection`
  - translate boxes and optional keypoints
  - run global NMS after all tiles are collected
- `segmentation`
  - paste tile masks back to a full-size mask canvas
- `classification`
  - average tile scores and rebuild top-1 classification
- `pose`
  - translate and append keypoints
- `facemesh`
  - translate and append landmarks

Current limitations:

- tiling is host-only today; CUDA/NPU tiled source views are planned, not implemented
- promptable segmentation is intentionally not tiled yet because prompts, embeddings, and mask merging need task-aware coordinate handling
- tiled trace is aggregate/per-tile oriented; it does not yet expose full internal task-graph node traces for each tile
- overlap mask merging is simple paste behavior, not weighted blending

The design goal is to let every task opt into the same tiling mechanism where the output semantics are mergeable, while keeping model-family details in task pipelines.

## ModelSpec

`ModelSpec` is the main configuration contract for loading a model.

Current important fields include:

- `model_path`
- `aux_model_path`
  - used by split-model flows such as EfficientSAM encoder/decoder
- `backend`
- `task`
- `family`
- `cache_policy`
- `cache_dir`
- `tensorrt_profiles`
- `tensorrt_prefer_device_outputs`

Usage pattern:

- detection / YOLO11
  - `model_path` points to the detector model
- promptable segmentation / EfficientSAM combined
  - `model_path` points to the encoder
  - `aux_model_path` points to the decoder
- promptable segmentation encoder-only
  - `family = efficient_sam_encoder`
- promptable segmentation decoder-only
  - `family = efficient_sam_decoder`

## Task Families

Current first-stage implemented tasks:

- `detection`
- `face_detection`
- `classification`
- `segmentation`
- `pose`
- `facemesh`
- `promptable_segmentation`

The current architecture is intentionally set up so that adding a new task family should primarily involve:

- task schema definition
- preprocess/postprocess logic
- graph node wiring

and should not require redesigning backend sessions.

## Backends

Current implemented backends:

- `onnxruntime`
- `tensorrt`
- `openvino`

Reserved but not implemented:

- `ffmpeg` for media, not inference

### Backend Responsibilities

Backend sessions are responsible for:

- loading backend-native model/runtime state
- exposing input/output tensor metadata
- running backend tensor execution
- optionally supporting backend-aware async execution

Backend sessions are not responsible for:

- task-level image preprocessing semantics
- detection postprocess
- promptable segmentation prompt-building semantics
- example formatting or file export

## Media Runtime

`cvkit::media` is currently a lightweight frame I/O layer, not a generalized streaming graph runtime.

Current public media API:

- `cvkit::media::Source`
- `cvkit::media::SourceOptions`
- `cvkit::media::ReaderBackend`
- `cvkit::media::Writer`
- `cvkit::media::WriterOptions`
- `cvkit::media::WriterBackend`

Current implemented reader behavior:

- `Source` supports host `cvkit::core::Frame` output
- `Source` supports CUDA `cvkit::core::DeviceFrame` output for GStreamer/NVDEC H.264 sources when `SourceOptions::output_memory=SourceMemory::cuda`
- `ReaderBackend::opencv` supports image files and video streams through OpenCV
- GStreamer reader support is implemented when `CVKIT_ENABLE_GSTREAMER=ON`
- `ReaderBackend::ffmpeg` is reserved, not implemented yet
- frame output is currently host-owned packed image data
- device-frame output carries an opaque owner to keep the backend buffer/map alive while downstream code consumes the pointer
- `Source::is_open()`, `Source::status()`, `Source::status_message()`, and `Source::info()` expose source state, requested output memory, CUDA device index, and basic video metadata such as fps, frame count, and frame index
- `cvkit::media::runtime_capabilities(cuda_device_index)` reports available GStreamer decode/write/CUDA elements without requiring the caller to shell out to `gst-inspect-1.0`

Current implemented writer behavior:

- `Writer` supports host `cvkit::core::Frame` input through OpenCV and GStreamer pipeline backends
- the first writer path requires packed BGR8 frame data with fixed width/height/fps from `WriterOptions`
- `Writer::write(DeviceFrame&)` rejects device frames explicitly; GPU encode is not implemented yet
- GStreamer host writer supports `jpegavi`, `x264mp4`, and `nvh264` when the required local elements exist
- automated writer tests cover `jpegavi` and `x264mp4`; `nvh264` is covered by an opt-in smoke test via `CVKIT_RUN_GSTREAMER_NVENC_SMOKE=1`
- FFmpeg writer backend is reserved in the public options but currently rejected by `Writer`
- `Writer::status()`, `Writer::status_message()`, and `Writer::info()` expose open/error/limit state plus backend, codec, dimensions, fps, and written frame count
- the pipeline example uses `cvkit::media::Source` for host video input and `cvkit::media::Writer` for host annotated video output

Media is intentionally not modeled as "create one graph node per frame". The preferred direction is:

- keep source lifetime outside the infer task graph
- read frames from a long-lived `Source` / future stream abstraction
- submit each frame or batch into infer models/tasks
- add queueing, backpressure, timestamps, and device memory handling in the media/runtime layer where needed

Near-term media work should focus on:

- deterministic EOF/error reporting instead of only `bool`
- basic writer API symmetry with reader options beyond the current host-writer paths
- video-file EOF, timestamp, fps, and frame-index coverage
- optional GStreamer/CUDA decode path design without forcing it into the infer graph
- keep `DeviceFrame` NV12 output wired through YOLO and promptable encoder CUDA preprocess coverage
- keep avoiding implicit `cudadownload`; host fallback must remain explicit
- current CUDA media-to-infer bridge supports NV12 `DeviceFrame` input through YOLO CUDA preprocess and promptable encoder CUDA preprocess; TensorRT YOLO smoke remains the model-level GPU validation path
- GPU smoke scripts select the physical GPU through `CUDA_VISIBLE_DEVICES`; process-local device indices should normally remain `0`
- annotated image export for the GPU video example is an explicit debug/export path that downloads one selected NV12 frame

### Backend Session Contract

Internal backend contract lives in:

- `src/infer/backends/backend_session.h`

Current key pieces:

- `IBackendSession`
- `RawTensor`
- `RawTensorMap`
- `BackendFuture`

`RawTensor` currently aliases the public `TensorValue`, and `RawTensorMap` aliases the public `TensorMap`.

This is deliberate: the codebase is converging toward a single tensor contract instead of maintaining parallel public and internal tensor types.

### Current Backend Execution Constraints

The current execution contract is intentionally narrow:

- backend input tensors must be:
  - `float32`
  - layout-valid
- `Model` places backend inputs onto `native_input_memory()` before `run()`
- ONNX Runtime host sessions consume host tensors; CUDA execution-provider sessions consume CUDA tensors
- OpenVINO sessions consume host tensors on the CPU device and produce host tensors
- TensorRT sessions consume CUDA tensors, enqueue on the scheduler stream, and produce CUDA tensors
- `ScheduledBackendSession` waits and copies CUDA outputs to host for the current host postprocess path
- `tensorrt_prefer_device_outputs` still advertises CUDA output metadata; public task outputs remain host after the scheduler D2H
- backend output export currently supports:
  - `float32` only

This is stricter than the metadata contract:

- session metadata may describe richer dtypes
- runtime execution/export still only supports the subset actually implemented

This split is intentional and keeps metadata evolution ahead of execution support without lying about runtime capability.

## Task Graph

The internal graph implementation lives in:

- `src/infer/graph/graph.h`
- `src/infer/graph/graph.cpp`
- `src/infer/graph/packet.h`

The graph is not rebuilt per internal step of a task. Instead:

- a graph structure is created per model/task configuration
- a `Packet` flows through that graph
- nodes perform task steps

### Graph Responsibilities

The current graph supports:

- named nodes
- explicit dependencies
- inferred data dependencies from `produces()` / `consumes()`
- graph boundary derivation
- synchronous packet execution
- async packet submission
- per-node trace and timing

### Packet

`Packet` is the internal carrier for:

- `TaskInput`
- `TaskOutput`
- task-local scratch values
- trace metadata

`Packet` should be treated as graph-internal transport, not as a public consumer API.

### Graph Boundaries

Current graph metadata exposes:

- nodes
- dependencies
- consumed keys
- produced keys
- boundary inputs
- boundary outputs

This is used by:

- `--print-graph`
- `--dump-graph-json`
- debug helpers in `cvkit::infer::debug`
- graph JSON export currently uses schema version `5`

### Graph Async Model

The current graph has a minimal node-level async contract:

- `INode::supports_async()`
- `INode::submit(Packet)`

Today this is used by:

- detection infer node
- promptable segmentation infer node

This is enough to support graph-aware async without committing yet to a full streaming runtime or graph-wide scheduler.

## Task Pipelines

Task-specific code lives under:

- `src/infer/tasks/detection/...`
- `src/infer/tasks/promptable_segmentation/...`

The intended split is:

- task family code owns task semantics
- backend sessions own tensor execution

### Detection

Current detection implementation is YOLO11-oriented.

Key pieces:

- YOLO preprocess on CPU
- backend tensor execution
- YOLO postprocess
- graph nodes:
  - infer
  - postprocess

Detection async behavior currently benefits from:

- graph-aware async
- TensorRT backend-aware async when available

Detection preprocess is now device-aware at the dispatch layer:

- host-backed `ImageValue`
  - uses the existing CPU preprocess path
- CUDA-backed `ImageValue`
  - is recognized as a distinct preprocess source
  - runs the device-side kernel on the scheduler stream and emits a CUDA-resident float32 tensor
  - when the CUDA kernel is unavailable, `Model` places the image on host and the CPU preprocess path runs
  - TensorRT consumes that CUDA tensor directly; host ORT and OpenVINO receive it after the scheduler D2H

### Promptable Segmentation

Current promptable segmentation implementation is EfficientSAM-oriented.

Supported model families:

- `efficient_sam`
- `efficient_sam_encoder`
- `efficient_sam_decoder`

Supported modes:

- combined
- encoder-only
- decoder-only

Current outputs include:

- `mask`
- `scores`
- `low_res_masks`
- `logits`
- `image_embeddings`

### Classification

Current classification support is intentionally minimal and host-first.

Current behavior:

- input:
  - `image`
- preprocess:
  - `Model` places the image on host when needed; the pipeline requires a host layout
  - resize
  - RGB conversion
  - `[0, 1]` normalization
  - NCHW `float32` tensor packing
- outputs:
  - `classification`
  - `scores`

Current intent:

- validate that the existing:
  - task schema
  - pipeline
  - backend session
  - task I/O value model
  can support a third task family without structural redesign

Current limitation:

- there is now a classification example entrypoint, but there is still no bundled classification model asset comparable to the YOLO11 and EfficientSAM flows
- repository coverage currently comes from focused unit tests and stub backend sessions

### Face Detection

Face detection is separate from generic object detection and dense facemesh.

This matters for models such as SCRFD, where one result row naturally represents:

- face bounding box
- face confidence score
- sparse face landmarks, commonly five points

Current behavior:

- input:
  - `image`
- preprocess:
  - `Model` places the image on host when needed; the pipeline requires a host layout
  - default SCRFD family uses resize, RGB conversion, `[0, 1]` normalization, and NCHW `float32` tensor packing
  - `scrfd_raw_bgr` preserves the production SCRFD preprocessing contract:
    - direct resize to model input
    - BGR planar channel order
    - raw `float32` values in `[0, 255]`
    - no RGB swap and no mean/std normalization
- backend output interpretation:
  - SCRFD 9-output ONNX exports are decoded by stride:
    - `score_8`, `score_16`, `score_32`
    - `bbox_8`, `bbox_16`, `bbox_32`
    - `kps_8`, `kps_16`, `kps_32`
  - decoded/export-simplified row tensors are still accepted as a fallback
  - supported fallback bbox forms are `x1, y1, x2, y2` and `cx, cy, w, h`
  - normalized fallback coordinates are scaled back to image pixels
- outputs:
  - `detections`
  - each `Detection` can carry optional `keypoints`

Current limitation:

- `assets/models/scrfd_10g.pth` is a PyTorch/MMDetection checkpoint and must be exported to ONNX before use
- `assets/models/scrfd_10g_ac133ba7.onnx` is the current validated SCRFD ONNX asset used by the face detection smoke path
- repository coverage comes from focused unit tests, stub backend sessions, and the SCRFD ONNX smoke test when the asset/backend are available

### Segmentation

Current segmentation support is intentionally minimal and host-first.

Current behavior:

- input:
  - `image`
- preprocess:
  - `Model` places the image on host when needed; the pipeline requires a host layout
  - resize
  - RGB conversion
  - `[0, 1]` normalization
  - NCHW `float32` tensor packing
- backend output interpretation:
  - first output tensor is treated as `NCHW` class logits
  - output mask is built by per-pixel channel argmax
- outputs:
  - `mask`
  - `logits`

Current limitation:

- there is no bundled segmentation model asset yet
- repository coverage currently comes from focused unit tests and stub backend sessions

### Pose And FaceMesh

Current pose and facemesh support is intentionally minimal and host-first.

Current behavior:

- input:
  - `image`
- preprocess:
  - `Model` places the image on host when needed; the pipeline requires a host layout
  - resize
  - RGB conversion
  - `[0, 1]` normalization
  - NCHW `float32` tensor packing
- backend output interpretation:
  - first output tensor is treated as packed point coordinates
  - last dimension `2` means `x, y`
  - last dimension `3` means `x, y, score`
  - facemesh also accepts last dimension `4`, interpreted as `x, y, z, score`
- outputs:
  - pose returns `keypoints`
  - facemesh returns `landmarks`
  - `scores`
  - `raw`

Current limitation:

- there is no bundled pose model asset yet
- there is no bundled facemesh model asset yet
- repository coverage currently comes from focused unit tests and stub backend sessions
- concrete model-family adapters such as YOLO-pose or HRNet are still future work
- concrete model-family adapters for facemesh-style models are still future work

Promptable segmentation is already graph-integrated and supports the same graph-aware async model as detection, but its implementation remains first-stage and task-specific.

## Data Contract

The current data contract centers around:

- `TaskInput`
- `TaskOutput`
- `Value`

Key value types currently include:

- `ImageValue`
- `MaskValue`
- `BoxListValue`
- `KeypointsValue`
- `TensorValue`
- detection lists
- point lists
- strings
- float lists

### ImageValue

`ImageValue` is the current device-aware image carrier. It is also the placed-image type in the scheduler contract: host pixels live in `frame.data`, device pixels live in `external_data`, and a capability node must not change that location.

It currently holds:

- `frame`
- `memory_device`
- `device`
- `storage`
- `row_stride_bytes`
- `external_data`
- `storage_bytes`

Current helper semantics:

- `is_host_accessible()`
- `bytes_per_pixel()`
- `packed_row_stride_bytes()`
- `effective_row_stride_bytes()`
- `is_packed()`
- `has_valid_host_layout()`
- `required_byte_size()`
- `has_valid_device_view()`
- `is_placed()`
- `pixel_data()`

Layout contract:

- packed BGR/RGB images use `width * channels` bytes per row unless `row_stride_bytes` is set
- NV12 images use one byte per pixel for row stride and require `stride * height * 3 / 2` bytes for the combined Y and UV storage
- CUDA `DeviceFrame` inputs are converted to external-view `ImageValue` objects without copying and keep the device-frame owner alive
- promptable-segmentation CUDA encoder preprocess accepts CUDA BGR8/RGB8 and NV12 inputs; NV12 is converted to RGB in the resize/normalize kernel before producing encoder NCHW float input

Current implementation status:

- examples and task pipelines use host-owned image values
- `StorageKind::external_view` now has a real first-stage use:
  - detection can consume external CUDA image views through `external_data`
- current detection CUDA path:
  - device-side YOLO preprocess kernel when CUDA language is enabled
  - scheduler-owned D2H plus CPU preprocess when the CUDA kernel is unavailable
- true zero-copy end-to-end image handling is still not implemented

### TensorValue

`TensorValue` is the current public tensor carrier.

It currently holds:

- `name`
- `shape`
- `data`
- `data_type`
- `memory_device`
- `storage`

Current helper semantics:

- `is_host_accessible()`
- `element_count()`
- `packed_byte_size()`
- `byte_size()`
- `is_packed()`
- `has_valid_host_layout()`
- `owns_storage()`

Current implementation status:

- tensor storage is still host-side `std::vector<float>`
- non-float32 metadata is supported
- non-float32 execution is not yet supported
- `external_view` remains a forward-looking contract for tensors
- promptable segmentation accepts CUDA-resident decoder embeddings; the scheduler places them onto the decoder backend native memory
- promptable segmentation encoder and combined paths accept CUDA-resident `ImageValue` inputs; CUDA encoder preprocess launches on the scheduler stream when the ONNX Runtime session is loaded for CUDA execution
- host ONNX Runtime encoder sessions receive a scheduler D2H of that CUDA image before CPU preprocess

### StorageKind

`StorageKind` currently distinguishes:

- `owned`
- `external_view`

Today:

- current examples and runtime-produced tensors/images are `owned`
- `external_view` exists so the public contract can evolve toward:
  - zero-copy host views
  - external GPU-backed buffers
  - borrowed memory contracts

without breaking type structure later

## Session Metadata

Public session metadata lives in:

- `include/cvkit/infer/session.h`

Key pieces:

- `TensorInfo`
- `SessionInfo`

Current metadata includes:

- tensor name
- shape
- data type
- memory device

The metadata contract is already richer than the execution contract and is exposed through:

- `Model::session_info()`
- debug print output
- graph JSON export

## Tensor File I/O

Tensor file helpers live in:

- `include/cvkit/infer/tensor_io.h`
- `src/infer/utils/tensor_io.cpp`

Current file format behavior:

- writer emits:
  - `CVKTEMB3`
- reader accepts:
  - `CVKTEMB3`
  - `CVKTEMB2`
  - `CVKTEMB1`

Current stored metadata includes:

- tensor name
- shape
- data type
- memory device
- storage kind

This is currently used by the EfficientSAM example flow for encoder/decoder tensor exchange.

## Debug and Observability

Public debug helpers live in:

- `include/cvkit/infer/debug.h`
- `src/infer/utils/debug.cpp`

Current observability features:

- graph node listing
- graph boundary listing
- per-node trace printing
- session tensor metadata printing
- graph JSON export

Current graph JSON includes:

- task
- backend
- family
- model path
- labels path
- cache policy
- cache dir
- async flag
- graph node metadata
- graph boundary
- trace
- session tensor metadata

Environment/runtime controls:

- `CVKIT_EXECUTOR_THREADS`
- `CVKIT_TRACE_GRAPH=1`

## Examples vs Library Internals

The repository deliberately separates:

- reusable library internals
- example-only helpers

Example-only helpers live under:

- `examples/*_support.cpp`
- `examples/example_*.cpp`

These are allowed to contain:

- CLI-specific orchestration
- output file naming
- example JSON decorations
- visualization helpers

They should not become the dumping ground for reusable inference/runtime logic.

When helper logic becomes genuinely reusable across tasks or examples, it should move into:

- `src/infer/utils/...`
- or a public header if it becomes consumer-facing API

## Current Constraints

This is the most important "do not assume more than this" section.

Current repository state is strongest in:

- YOLO11 detection
- first-stage classification pipeline structure
- first-stage segmentation pipeline structure
- first-stage pose pipeline structure
- first-stage facemesh pipeline structure
- EfficientSAM promptable segmentation
- ONNX Runtime + TensorRT + OpenVINO backend coverage
- graph execution and observability

Current important constraints:

- host execution remains the dominant real path for most task families
- backend tensor execution still only accepts/export `float32` in practice
- no production-grade zero-copy or external-view memory contract exists yet
- GPU preprocess currently covers detection and promptable encoder; kernels launch on the scheduler stream
- DL tasks currently run through `Model` / `TaskGraph`; public `ICapability` wrapping can follow once this placement path stays stable
- class-mask `INTER_NEAREST` and float32 logits resize still use OpenCV
- no generalized streaming media graph runtime exists yet

## Planned Evolution

Planned near-term directions:

- split `cvkit::media` and replace remaining `cvkit::image` operators with `imgkit`
- wrap DL tasks as public capability nodes after the current placement path stays stable
- continue tightening backend tensor-engine contracts
- add concrete model-family adapters for pose and facemesh once model assets are selected

Planned later directions:

- real external-view / zero-copy contracts
- broader non-host tensor execution support
- broader non-float32 runtime support
- stronger streaming/runtime orchestration where it becomes justified by real media throughput needs

Important note:

- these are architectural directions, not guarantees of current production readiness
