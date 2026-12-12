/*
 * This file is part of the koala project with MIT License.
 * Copyright (c) zhuguangxiang <zhuguangxiang@gmail.com>.
 */

#include <stdio.h>
#include "device.h"
#include "npu/npu_backend.h"

int main(int argc, char **argv)
{
    if (argc != 2) {
        fprintf(stderr, "usage: test_npu_backend model.xml\n");
        return 1;
    }
    npu_backend_init();
    Device device = device_make(DEVICE_NPU, 0);
    if (!device.backend || !device.backend->exec_ops) {
        fprintf(stderr, "NPU backend unavailable\n");
        return 1;
    }

    const DeviceExecOps *ops = device.backend->exec_ops;
    char error[512] = { 0 };
    DeviceGraph *graph = NULL;
    if (ops->graph_compile(device, "/nonexistent/npu-test.xml", &graph, error, sizeof(error)) ||
        !error[0]) {
        fprintf(stderr, "missing model was not rejected\n");
        return 1;
    }
    if (!ops->graph_compile(device, argv[1], &graph, error, sizeof(error))) {
        fprintf(stderr, "compilation failed: %s\n", error);
        return 1;
    }

    float a[] = { 2, 3, 4, 5 };
    float b[] = { 1, 2, 3, 4 };
    float result[4] = { 0 };
    DeviceGraphBuffer inputs[] = { { a, sizeof(a) }, { b, sizeof(b) } };
    DeviceGraphBuffer output = { result, sizeof(result) };
    int ok = !ops->graph_run(graph, inputs, 1, &output, 1, error, sizeof(error));
    inputs[0].nbytes--;
    ok = ok && !ops->graph_run(graph, inputs, 2, &output, 1, error, sizeof(error));
    inputs[0].nbytes++;
    output.nbytes--;
    ok = ok && !ops->graph_run(graph, inputs, 2, &output, 1, error, sizeof(error));
    output.nbytes++;
    ok = ok && ops->graph_run(graph, inputs, 2, &output, 1, error, sizeof(error));
    ok = ok && result[0] == 3 && result[1] == 5 && result[2] == 7 && result[3] == 9;
    a[0] = 9;
    ok = ok && ops->graph_run(graph, inputs, 2, &output, 1, error, sizeof(error));
    ok = ok && result[0] == 10;
    ops->graph_free(graph);
    if (!ok) {
        fprintf(stderr, "NPU graph test failed: %s\n", error);
        return 1;
    }
    puts("NPU graph test passed");
    return 0;
}
