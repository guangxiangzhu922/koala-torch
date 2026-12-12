/*
 * This file is part of the koala project with MIT License.
 * Copyright (c) zhuguangxiang <zhuguangxiang@gmail.com>.
 */

#ifndef _KOALA_TENSOR_DISPATCH_H_
#define _KOALA_TENSOR_DISPATCH_H_

#include "tensor_iter.h"

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Tensor kernels are part of the backend descriptor. Dtype specialization is handled
 * inside each backend; a NULL entry means "not supported".
 * Kernels never raise: they return a TensorStatus and the front turns it into a panic,
 * because an asynchronous device cannot raise from inside a kernel.
 */

typedef enum _TensorStatus {
    TENSOR_OK = 0,
    TENSOR_ERR_DIV_ZERO,
} TensorStatus;

typedef enum _TensorBinaryOp {
    TENSOR_BIN_ADD = 0,
    TENSOR_BIN_SUB,
    TENSOR_BIN_MUL,
    TENSOR_BIN_DIV,
    TENSOR_NUM_BIN_OPS,
} TensorBinaryOp;

typedef enum _TensorUnaryOp {
    TENSOR_UN_NEG = 0,
    TENSOR_UN_EXP,
    TENSOR_UN_LOG,
    TENSOR_UN_SQRT,
    TENSOR_UN_ABS,
    TENSOR_UN_RELU,
    TENSOR_UN_SIGMOID,
    TENSOR_UN_TANH,
    TENSOR_NUM_UN_OPS,
} TensorUnaryOp;

/* out = in[0] op (in[1] or the scalar) */
typedef TensorStatus (*TensorBinaryKernel)(TensorIter *it, TensorBinaryOp op);

/* out = op(in[0]) */
typedef TensorStatus (*TensorUnaryKernel)(TensorIter *it, TensorUnaryOp op);

/* out = the scalar, an iter with no input */
typedef TensorStatus (*TensorFillKernel)(TensorIter *it);

typedef struct _TensorKernels {
    TensorBinaryKernel binary;
    TensorUnaryKernel unary;
    TensorFillKernel fill;
} TensorKernels;

/* the table of the device of `dev`, NULL when no backend registered one */
static inline const TensorKernels *tensor_find_kernels(Device dev)
{
    return dev.backend ? dev.backend->kernels : NULL;
}

#ifdef __cplusplus
}
#endif

#endif /* _KOALA_TENSOR_DISPATCH_H_ */
