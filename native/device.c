/*
 * This file is part of the koala project with MIT License.
 * Copyright (c) zhuguangxiang <zhuguangxiang@gmail.com>.
 */

/* The backend registry: device kind -> backend descriptor. Each backend registers
 * itself from its package initializer. */

#include "device.h"
#include <stdio.h>
#include "common.h"

#ifdef __cplusplus
extern "C" {
#endif

static const DeviceBackend *backends[DEVICE_NUM_KINDS];
static DeviceKind default_kind = DEVICE_NUM_KINDS;

static const char *device_kind_names[DEVICE_NUM_KINDS] = {
    "cpu", "cuda", "rocm", "npu", "metal", "vulkan",
};

void device_register_backend(DeviceKind kind, const DeviceBackend *backend)
{
    ASSERT(kind >= 0 && kind < DEVICE_NUM_KINDS);
    ASSERT(backend);

    if (backend->is_default) {
        ASSERT(default_kind == DEVICE_NUM_KINDS);
        default_kind = kind;
    }

    backends[kind] = backend;
}

Device device_make(DeviceKind kind, int32_t index)
{
    Device dev;
    dev.kind = kind;
    dev.index = index;
    dev.backend = NULL;

    if (kind < 0 || kind >= DEVICE_NUM_KINDS) return dev;
    const DeviceBackend *backend = backends[kind];
    if (!backend || !backend->info_ops) return dev;
    if (index < 0 || index >= backend->info_ops->count()) return dev;

    dev.backend = backend;
    return dev;
}

Device device_default(void) { return device_make(default_kind, 0); }

void device_str(Device dev, char *buf, size_t cap)
{
    if (dev.backend && dev.backend->info_ops && dev.backend->info_ops->format) {
        dev.backend->info_ops->format(dev.index, buf, cap);
        return;
    }

    const char *name = "unknown";
    if (dev.kind < DEVICE_NUM_KINDS) name = device_kind_names[dev.kind];
    snprintf(buf, cap, "%s:%d", name, (int)dev.index);
}

#ifdef __cplusplus
}
#endif
