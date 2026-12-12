/*
 * This file is part of the koala project with MIT License.
 * Copyright (c) zhuguangxiang <zhuguangxiang@gmail.com>.
 */

#ifndef _KOALA_TENSOR_ITER_H_
#define _KOALA_TENSOR_ITER_H_

#include "tensorobj.h"

#ifdef __cplusplus
extern "C" {
#endif

/*
 * The device-independent front of an element-wise op, after ATen's TensorIterator.
 *
 * It checks that the inputs agree on dtype and device, computes the broadcast shape and
 * the stride of every operand along it (0 where an operand is broadcast), and carries
 * the output once the caller allocated it on `device`. A kernel of any backend reads
 * only this struct: it never sees a TensorObject, a TValue or the koala runtime.
 */

enum { TENSOR_ITER_MAX_INPUTS = 2 };

/* A scalar operand, passed by value: a device kernel must not read host memory.
 * koala passes scalars as float64; the kernel narrows it to the element type. */
typedef struct _TensorScalar {
    double f;
} TensorScalar;

typedef struct _TensorIterOperand {
    /* the first element, the storage offset applied */
    char *data;
    /* along the broadcast shape, in elements; 0 where the operand is broadcast */
    int64_t strides[TENSOR_MAX_NDIM];
} TensorIterOperand;

typedef struct _TensorIter {
    int ndim;
    int64_t shape[TENSOR_MAX_NDIM];
    int64_t numel;
    /* common dtype and device of the operands */
    TensorDType dtype;
    Device device;
    int ninputs;
    TensorObject *src[TENSOR_ITER_MAX_INPUTS];
    TensorIterOperand in[TENSOR_ITER_MAX_INPUTS];
    TensorIterOperand out;
    int has_scalar;
    TensorScalar scalar;
} TensorIter;

void tensor_iter_init(TensorIter *it);

/* inputs in order; at most TENSOR_ITER_MAX_INPUTS tensors and one scalar */
void tensor_iter_add_input(TensorIter *it, TensorObject *t);
void tensor_iter_add_scalar(TensorIter *it, double v);

/* Broadcast the inputs. Raises and returns 0 on a dtype or device mismatch, or on
 * shapes that do not broadcast: "<who>: shapes [2, 3] and [4] are not broadcastable". */
int tensor_iter_build(TensorIter *it, const char *who);

/* An iter with no input whose shape, dtype and device are those of `out` (fill_). */
void tensor_iter_init_output(TensorIter *it, TensorObject *out);

/* Attach the output, whose shape must be the broadcast shape. */
void tensor_iter_set_output(TensorIter *it, TensorObject *out);

/* "[2, 3]" for error messages; `cap` of TENSOR_SHAPE_STR_CAP covers 64 dims */
enum { TENSOR_SHAPE_STR_CAP = 1600 };
void tensor_shape_str(const int64_t *shape, int ndim, char *buf, int cap);

#ifdef __cplusplus
}
#endif

#endif /* _KOALA_TENSOR_ITER_H_ */
