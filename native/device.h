/*
 * This file is part of the koala project with MIT License.
 * Copyright (c) zhuguangxiang <zhuguangxiang@gmail.com>.
 */

#ifndef _KOALA_DEVICE_H_
#define _KOALA_DEVICE_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* device kinds supported by registered backends */
typedef enum _DeviceKind {
    DEVICE_CPU = 0,
    DEVICE_CUDA,
    DEVICE_ROCM,
    DEVICE_NPU,
    DEVICE_METAL,
    DEVICE_VULKAN,
    DEVICE_NUM_KINDS,
} DeviceKind;

/* tensor kernels are defined by tensor_dispatch.h */
struct _TensorKernels;

/* one backend descriptor contains runtime ops and tensor kernels */
typedef struct _DeviceBackend DeviceBackend;

/* {kind, index} plus the backend serving it; two devices are equal when kind and index
   are, the backend is derived from them */
typedef struct _Device {
    DeviceKind kind;
    int32_t index;
    /* NULL when the backend is not registered or the index is invalid */
    const DeviceBackend *backend;
} Device;

/* opaque handles of the backend */
typedef void *DeviceStream;
typedef void *DeviceEvent;

/* direction of DeviceBackend.copy */
typedef enum _DeviceCopyKind {
    DEVICE_COPY_H2D = 0,
    DEVICE_COPY_D2H,
    DEVICE_COPY_D2D,
    DEVICE_COPY_H2H,
} DeviceCopyKind;

/* For graph-only devices a zero dtype mask means that support is model-dependent. */
typedef struct _DeviceCaps {
    uint32_t dtypes;
    size_t align;
    int unified_memory;
    int graph_only;
} DeviceCaps;

/* memory stats reported by a device backend */
typedef struct _DeviceMemStats {
    size_t allocated;
    size_t reserved;
    size_t peak;
    size_t num_alloc;
} DeviceMemStats;

/*
 * The ops tables of a device, frozen in V1. They are split by who holds them, the way
 * the kernel splits super_operations / inode_operations / address_space_operations.
 * A backend leaves the tables it does not support NULL.
 */

/* device discovery and descriptive information */
typedef struct _DeviceInfoOps {
    int (*count)(void);
    const char *(*name)(int index);
    DeviceCaps (*caps)(int index);
    void (*format)(int index, char *buf, size_t cap);
} DeviceInfoOps;

/* the data area of a storage */
typedef struct _DeviceMemOps {
    void *(*alloc)(size_t nbytes, size_t align, DeviceStream stream);
    void (*free)(void *ptr, DeviceStream stream);
    void (*empty_cache)(void);
    DeviceMemStats (*stats)(void);
} DeviceMemOps;

/* moving bytes between two memories */
typedef struct _DeviceCopyOps {
    void (*copy)(void *dst, const void *src, size_t nbytes, DeviceCopyKind kind,
                 DeviceStream stream);
} DeviceCopyOps;

/* streams and events: when work is done */
typedef struct _DeviceSyncOps {
    DeviceStream (*stream_create)(void);
    void (*stream_sync)(DeviceStream stream);
    DeviceStream (*default_stream)(void);
    DeviceEvent (*event_record)(DeviceStream stream);
    /* query: 1 complete, 0 pending, negative on error */
    int (*event_query)(DeviceEvent event);
    /* sync and destroy: 1 on success, 0 on error */
    int (*event_sync)(DeviceEvent event);
    int (*event_destroy)(DeviceEvent event);
} DeviceSyncOps;

typedef struct _DeviceGraph DeviceGraph;

typedef struct _DeviceGraphBuffer {
    void *data;
    size_t nbytes;
} DeviceGraphBuffer;

/* Graphs own their compiled resources. Buffers contain model-typed, contiguous host data.
 * Errors return 0 and are described in the caller's error buffer. */
typedef struct _DeviceExecOps {
    int (*graph_compile)(Device device, const char *path, DeviceGraph **graph, char *error,
                         size_t error_cap);
    int (*graph_run)(DeviceGraph *graph, const DeviceGraphBuffer *inputs, size_t ninputs,
                     DeviceGraphBuffer *outputs, size_t noutputs, char *error, size_t error_cap);
    void (*graph_free)(DeviceGraph *graph);
} DeviceExecOps;

/* one per device kind, unifying runtime ops and tensor kernels */
struct _DeviceBackend {
    const DeviceInfoOps *info_ops;
    const DeviceMemOps *mem_ops;
    const DeviceCopyOps *copy_ops;
    const DeviceSyncOps *sync_ops;
    const DeviceExecOps *exec_ops;
    const struct _TensorKernels *kernels;
    int is_default;
};

/* register a backend of `kind`; the descriptor must outlive the process (a static) */
void device_register_backend(DeviceKind kind, const DeviceBackend *backend);

/* a device of `kind` and `index`; its backend is NULL when unregistered or out of range */
Device device_make(DeviceKind kind, int32_t index);

/* the default device selected by its registered backend */
Device device_default(void);

/* same kind and index; the backend follows from them */
static inline int device_equal(Device a, Device b)
{
    return a.kind == b.kind && a.index == b.index;
}

/* "cpu", "cuda:0", ... for messages */
void device_str(Device dev, char *buf, size_t cap);

#ifdef __cplusplus
}
#endif

#endif /* _KOALA_DEVICE_H_ */