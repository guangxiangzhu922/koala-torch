/*
 * This file is part of the koala project with MIT License.
 * Copyright (c) zhuguangxiang <zhuguangxiang@gmail.com>.
 */

#include "device.h"

#ifdef __cplusplus
extern "C" {
#endif

extern const DeviceBackend cpu_backend;

void cpu_backend_init(void) { device_register_backend(DEVICE_CPU, &cpu_backend); }

#ifdef __cplusplus
}
#endif
