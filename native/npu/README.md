# OpenVINO NPU backend

The NPU backend registers with the shared device registry but does not change the
default CPU device. It runs OpenVINO IR (`.xml`) or ONNX model files as graphs;
it does not implement Tensor element-wise kernels or NPU tensor storage.

OpenVINO C headers must be installed when building torch. The runtime is loaded
only when an NPU is requested. Without the headers at build time or the runtime
at execution time, CPU builds and execution still work, but the NPU is unavailable.
Rebuild after installing the headers. The Intel NPU driver and OpenVINO NPU
plugin are also required.

Native callers use `device_make(DEVICE_NPU, index)` and check `device.backend`.
Its `exec_ops` compiles a model file, runs it synchronously, and releases the
graph. A zero return from compile or run indicates an error, described in the
supplied error buffer. Inputs and outputs are contiguous host buffers in model
port order; each buffer must match the model tensor's type, layout and exact byte
size. The caller retains the buffers, and must free each compiled graph with
`graph_free`. Dynamic input shapes are not supported by this interface.

Tensor Storage uses a GC-managed owner and device-allocated data. Future
asynchronous tensor backends must record each stream use for every input and
output storage with `storage_record_stream`; the backend must supply event
record, query, sync and destroy operations. Pending operations keep the storage
alive through collection, and shutdown waits for them. The current synchronous
OpenVINO graph interface does not use this mechanism.

To run the native integration test from the torch package directory:

```sh
cc -I native -I "$HOME/.local/lib/koala/include/koala/common" \
  -I "$HOME/.local/lib/koala/include/koala/runtime" \
  test/test_npu_backend.c native/device.c native/npu/npu_backend.c \
  -o /tmp/test-npu-backend -ldl -pthread
/tmp/test-npu-backend "$PWD/test/npu_add.xml"
```

The test needs an accessible Intel NPU and returns an error when one is absent.
