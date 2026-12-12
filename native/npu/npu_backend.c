/*
 * This file is part of the koala project with MIT License.
 * Copyright (c) zhuguangxiang <zhuguangxiang@gmail.com>.
 */

#include "npu_backend.h"
#include <stdio.h>
#include "device.h"

#if defined(__has_include)
#if __has_include(<openvino/c/openvino.h>)
#define KOALA_HAS_OPENVINO 1
#endif
#endif

#if KOALA_HAS_OPENVINO
#include <dlfcn.h>
#include <openvino/c/openvino.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    __typeof__(&ov_core_create) core_create;
    __typeof__(&ov_core_free) core_free;
    __typeof__(&ov_core_get_available_devices) core_get_available_devices;
    __typeof__(&ov_available_devices_free) available_devices_free;
    __typeof__(&ov_core_compile_model_from_file) core_compile_model_from_file;
    __typeof__(&ov_compiled_model_inputs_size) compiled_model_inputs_size;
    __typeof__(&ov_compiled_model_outputs_size) compiled_model_outputs_size;
    __typeof__(&ov_compiled_model_create_infer_request) compiled_model_create_infer_request;
    __typeof__(&ov_compiled_model_free) compiled_model_free;
    __typeof__(&ov_infer_request_get_input_tensor_by_index) get_input_tensor;
    __typeof__(&ov_infer_request_get_output_tensor_by_index) get_output_tensor;
    __typeof__(&ov_infer_request_infer) infer;
    __typeof__(&ov_infer_request_free) infer_request_free;
    __typeof__(&ov_tensor_get_byte_size) tensor_get_byte_size;
    __typeof__(&ov_tensor_data) tensor_data;
    __typeof__(&ov_tensor_free) tensor_free;
    __typeof__(&ov_get_error_info) get_error_info;
} OpenVinoApi;

struct _DeviceGraph {
    ov_core_t *core;
    ov_compiled_model_t *model;
    size_t ninputs;
    size_t noutputs;
};

static OpenVinoApi api;
static pthread_once_t npu_once = PTHREAD_ONCE_INIT;
static char **npu_names;
static int npu_count_value;
static const DeviceBackend npu_backend;

static void npu_discover(void)
{
    void *lib = dlopen("libopenvino_c.so", RTLD_NOW | RTLD_LOCAL);
    if (!lib) {
        fprintf(stderr, "npu: OpenVINO C runtime unavailable: %s\n", dlerror());
        return;
    }

    api.core_create = (__typeof__(api.core_create))dlsym(lib, "ov_core_create");
    api.core_free = (__typeof__(api.core_free))dlsym(lib, "ov_core_free");
    api.core_get_available_devices =
        (__typeof__(api.core_get_available_devices))dlsym(lib, "ov_core_get_available_devices");
    api.available_devices_free =
        (__typeof__(api.available_devices_free))dlsym(lib, "ov_available_devices_free");
    api.core_compile_model_from_file =
        (__typeof__(api.core_compile_model_from_file))dlsym(lib, "ov_core_compile_model_from_file");
    api.compiled_model_inputs_size =
        (__typeof__(api.compiled_model_inputs_size))dlsym(lib, "ov_compiled_model_inputs_size");
    api.compiled_model_outputs_size =
        (__typeof__(api.compiled_model_outputs_size))dlsym(lib, "ov_compiled_model_outputs_size");
    api.compiled_model_create_infer_request =
        (__typeof__(api.compiled_model_create_infer_request))dlsym(
            lib, "ov_compiled_model_create_infer_request");
    api.compiled_model_free =
        (__typeof__(api.compiled_model_free))dlsym(lib, "ov_compiled_model_free");
    api.get_input_tensor =
        (__typeof__(api.get_input_tensor))dlsym(lib, "ov_infer_request_get_input_tensor_by_index");
    api.get_output_tensor = (__typeof__(api.get_output_tensor))dlsym(
        lib, "ov_infer_request_get_output_tensor_by_index");
    api.infer = (__typeof__(api.infer))dlsym(lib, "ov_infer_request_infer");
    api.infer_request_free =
        (__typeof__(api.infer_request_free))dlsym(lib, "ov_infer_request_free");
    api.tensor_get_byte_size =
        (__typeof__(api.tensor_get_byte_size))dlsym(lib, "ov_tensor_get_byte_size");
    api.tensor_data = (__typeof__(api.tensor_data))dlsym(lib, "ov_tensor_data");
    api.tensor_free = (__typeof__(api.tensor_free))dlsym(lib, "ov_tensor_free");
    api.get_error_info = (__typeof__(api.get_error_info))dlsym(lib, "ov_get_error_info");
    if (!api.core_create || !api.core_free || !api.core_get_available_devices ||
        !api.available_devices_free || !api.core_compile_model_from_file ||
        !api.compiled_model_inputs_size || !api.compiled_model_outputs_size ||
        !api.compiled_model_create_infer_request || !api.compiled_model_free ||
        !api.get_input_tensor || !api.get_output_tensor || !api.infer || !api.infer_request_free ||
        !api.tensor_get_byte_size || !api.tensor_data || !api.tensor_free || !api.get_error_info) {
        fprintf(stderr, "npu: OpenVINO C runtime is missing required symbols\n");
        dlclose(lib);
        return;
    }

    ov_core_t *core = NULL;
    ov_status_e status = api.core_create(&core);
    if (status != OK) {
        fprintf(stderr, "npu: OpenVINO core initialization failed: %s\n",
                api.get_error_info(status));
        return;
    }
    ov_available_devices_t devices = { 0 };
    status = api.core_get_available_devices(core, &devices);
    if (status != OK) {
        fprintf(stderr, "npu: device discovery failed: %s\n", api.get_error_info(status));
        api.core_free(core);
        return;
    }
    npu_names = calloc(devices.size, sizeof(*npu_names));
    if (devices.size && !npu_names) {
        fprintf(stderr, "npu: unable to allocate device list\n");
    } else {
        for (size_t i = 0; i < devices.size; ++i) {
            const char *name = devices.devices[i];
            if (strcmp(name, "NPU") != 0 && strncmp(name, "NPU.", 4) != 0) continue;
            char *copy = strdup(name);
            if (!copy) {
                fprintf(stderr, "npu: unable to allocate device name\n");
                for (int j = 0; j < npu_count_value; ++j) free(npu_names[j]);
                free(npu_names);
                npu_names = NULL;
                npu_count_value = 0;
                break;
            }
            npu_names[npu_count_value++] = copy;
        }
    }
    api.available_devices_free(&devices);
    api.core_free(core);
}

static int npu_count(void)
{
    pthread_once(&npu_once, npu_discover);
    return npu_count_value;
}

static const char *npu_name(int index) { return npu_names[index]; }

static DeviceCaps npu_caps(int index)
{
    (void)index;
    DeviceCaps caps = { 0, 0, 0, 1 };
    return caps;
}

static void npu_format(int index, char *buf, size_t cap) { snprintf(buf, cap, "npu:%d", index); }

static int npu_error(char *error, size_t cap, const char *operation, ov_status_e status)
{
    if (error && cap) snprintf(error, cap, "%s: %s", operation, api.get_error_info(status));
    return 0;
}

static int npu_graph_compile(Device device, const char *path, DeviceGraph **out, char *error,
                             size_t cap)
{
    if (error && cap) error[0] = '\0';
    if (out) *out = NULL;
    if (!out || !path || device.kind != DEVICE_NPU || device.backend != &npu_backend ||
        device.index < 0 || device.index >= npu_count()) {
        if (error && cap) snprintf(error, cap, "npu: invalid device, model path or output");
        return 0;
    }
    DeviceGraph *graph = calloc(1, sizeof(*graph));
    if (!graph) {
        if (error && cap) snprintf(error, cap, "npu: graph allocation failed");
        return 0;
    }
    ov_status_e status = api.core_create(&graph->core);
    if (status != OK) {
        npu_error(error, cap, "npu: core initialization", status);
        free(graph);
        return 0;
    }
    status = api.core_compile_model_from_file(graph->core, path, npu_names[device.index], 0,
                                              &graph->model);
    if (status == OK) status = api.compiled_model_inputs_size(graph->model, &graph->ninputs);
    if (status == OK) status = api.compiled_model_outputs_size(graph->model, &graph->noutputs);
    if (status != OK) {
        npu_error(error, cap, "npu: model compilation", status);
        if (graph->model) api.compiled_model_free(graph->model);
        api.core_free(graph->core);
        free(graph);
        return 0;
    }
    *out = graph;
    return 1;
}

static int npu_copy_tensor(ov_tensor_t *tensor, const DeviceGraphBuffer *buffer, int output,
                           char *error, size_t cap)
{
    size_t bytes = 0;
    void *data = NULL;
    ov_status_e status = api.tensor_get_byte_size(tensor, &bytes);
    if (status == OK) status = api.tensor_data(tensor, &data);
    if (status != OK) return npu_error(error, cap, "npu: tensor access", status);
    if (bytes != buffer->nbytes || (bytes && (!buffer->data || !data))) {
        if (error && cap)
            snprintf(error, cap, "npu: tensor buffer size mismatch (expected %zu)", bytes);
        return 0;
    }
    if (bytes) {
        if (output)
            memcpy(buffer->data, data, bytes);
        else
            memcpy(data, buffer->data, bytes);
    }
    return 1;
}

static int npu_graph_run(DeviceGraph *graph, const DeviceGraphBuffer *inputs, size_t ninputs,
                         DeviceGraphBuffer *outputs, size_t noutputs, char *error, size_t cap)
{
    if (error && cap) error[0] = '\0';
    if (!graph || ninputs != graph->ninputs || noutputs != graph->noutputs ||
        (ninputs && !inputs) || (noutputs && !outputs)) {
        if (error && cap) snprintf(error, cap, "npu: invalid graph or input/output count");
        return 0;
    }
    ov_infer_request_t *request = NULL;
    ov_status_e status = api.compiled_model_create_infer_request(graph->model, &request);
    if (status != OK) return npu_error(error, cap, "npu: creating inference request", status);
    int ok = 1;
    for (size_t i = 0; i < ninputs && ok; ++i) {
        ov_tensor_t *tensor = NULL;
        status = api.get_input_tensor(request, i, &tensor);
        if (status != OK)
            ok = npu_error(error, cap, "npu: reading input", status);
        else {
            ok = npu_copy_tensor(tensor, &inputs[i], 0, error, cap);
            api.tensor_free(tensor);
        }
    }
    if (ok) {
        status = api.infer(request);
        if (status != OK) ok = npu_error(error, cap, "npu: inference", status);
    }
    for (size_t i = 0; i < noutputs && ok; ++i) {
        ov_tensor_t *tensor = NULL;
        status = api.get_output_tensor(request, i, &tensor);
        if (status != OK)
            ok = npu_error(error, cap, "npu: reading output", status);
        else {
            ok = npu_copy_tensor(tensor, &outputs[i], 1, error, cap);
            api.tensor_free(tensor);
        }
    }
    api.infer_request_free(request);
    return ok;
}

static void npu_graph_free(DeviceGraph *graph)
{
    if (!graph) return;
    api.compiled_model_free(graph->model);
    api.core_free(graph->core);
    free(graph);
}

static const DeviceInfoOps npu_info_ops = {
    .count = npu_count,
    .name = npu_name,
    .caps = npu_caps,
    .format = npu_format,
};

static const DeviceExecOps npu_exec_ops = {
    .graph_compile = npu_graph_compile,
    .graph_run = npu_graph_run,
    .graph_free = npu_graph_free,
};

static const DeviceBackend npu_backend = {
    .info_ops = &npu_info_ops,
    .exec_ops = &npu_exec_ops,
};

void npu_backend_init(void) { device_register_backend(DEVICE_NPU, &npu_backend); }

#else
void npu_backend_init(void) {}
#endif
