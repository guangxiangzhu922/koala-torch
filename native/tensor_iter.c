/*
 * This file is part of the koala project with MIT License.
 * Copyright (c) zhuguangxiang <zhuguangxiang@gmail.com>.
 */

#include "tensor_iter.h"
#include <stdio.h>
#include <string.h>
#include "excobj.h"
#include "tensor_dtype.h"

#ifdef __cplusplus
extern "C" {
#endif

void tensor_shape_str(const int64_t *shape, int ndim, char *buf, int cap)
{
    int off = 0;
    buf[off++] = '[';
    for (int i = 0; i < ndim; ++i) {
        if (i > 0) {
            buf[off++] = ',';
            buf[off++] = ' ';
        }
        off += snprintf(buf + off, cap - off, "%ld", (long)shape[i]);
    }
    buf[off++] = ']';
    buf[off] = '\0';
}

void tensor_iter_init(TensorIter *it) { memset(it, 0, sizeof(*it)); }

void tensor_iter_add_input(TensorIter *it, TensorObject *t)
{
    ASSERT(it->ninputs < TENSOR_ITER_MAX_INPUTS);
    it->src[it->ninputs++] = t;
}

void tensor_iter_add_scalar(TensorIter *it, double v)
{
    ASSERT(!it->has_scalar);
    it->has_scalar = 1;
    it->scalar.f = v;
}

/* Right-aligned NumPy broadcast of the shape so far with `t`. Raises on a mismatch. */
static int iter_broadcast(TensorIter *it, TensorObject *t, const char *who)
{
    int ndim = it->ndim;
    if (t->ndim > ndim) ndim = t->ndim;

    int64_t shape[TENSOR_MAX_NDIM];
    for (int i = 0; i < ndim; ++i) {
        int ia = i - (ndim - it->ndim);
        int ib = i - (ndim - t->ndim);
        int64_t da = 1;
        int64_t db = 1;
        if (ia >= 0) da = it->shape[ia];
        if (ib >= 0) db = t->shape[ib];

        if (da == db || db == 1) {
            shape[i] = da;
        } else if (da == 1) {
            shape[i] = db;
        } else {
            char abuf[TENSOR_SHAPE_STR_CAP];
            char bbuf[TENSOR_SHAPE_STR_CAP];
            tensor_shape_str(it->shape, it->ndim, abuf, sizeof(abuf));
            tensor_shape_str(t->shape, t->ndim, bbuf, sizeof(bbuf));
            raise_exc_fmt("%s: shapes %s and %s are not broadcastable", who, abuf, bbuf);
            return 0;
        }
    }

    memcpy(it->shape, shape, (size_t)ndim * sizeof(int64_t));
    it->ndim = ndim;
    return 1;
}

/* the strides of `t` along the broadcast shape */
static void iter_operand(TensorIter *it, TensorObject *t, TensorIterOperand *op)
{
    op->data = (char *)t->storage->data + t->offset * tensor_dtypes[t->dtype].size;
    for (int i = 0; i < it->ndim; ++i) {
        int j = i - (it->ndim - t->ndim);
        if (j < 0 || t->shape[j] == 1) {
            op->strides[i] = 0;
        } else {
            op->strides[i] = t->strides[j];
        }
    }
}

static void iter_set_numel(TensorIter *it)
{
    int64_t n = 1;
    for (int i = 0; i < it->ndim; ++i) n *= it->shape[i];
    it->numel = n;
}

int tensor_iter_build(TensorIter *it, const char *who)
{
    ASSERT(it->ninputs >= 1);

    TensorObject *first = it->src[0];
    it->dtype = first->dtype;
    it->device = first->storage->device;
    it->ndim = first->ndim;
    memcpy(it->shape, first->shape, (size_t)first->ndim * sizeof(int64_t));

    for (int k = 1; k < it->ninputs; ++k) {
        TensorObject *t = it->src[k];
        if (t->dtype != it->dtype) {
            raise_exc_fmt("%s: dtype mismatch %s and %s", who, tensor_dtypes[it->dtype].name,
                          tensor_dtypes[t->dtype].name);
            return 0;
        }
        if (!device_equal(t->storage->device, it->device)) {
            char abuf[32];
            char bbuf[32];
            device_str(it->device, abuf, sizeof(abuf));
            device_str(t->storage->device, bbuf, sizeof(bbuf));
            raise_exc_fmt("%s: tensors on %s and %s", who, abuf, bbuf);
            return 0;
        }
        if (!iter_broadcast(it, t, who)) return 0;
    }

    for (int k = 0; k < it->ninputs; ++k) iter_operand(it, it->src[k], it->in + k);
    iter_set_numel(it);
    return 1;
}

void tensor_iter_init_output(TensorIter *it, TensorObject *out)
{
    tensor_iter_init(it);
    it->dtype = out->dtype;
    it->device = out->storage->device;
    it->ndim = out->ndim;
    memcpy(it->shape, out->shape, (size_t)out->ndim * sizeof(int64_t));
    iter_set_numel(it);
    tensor_iter_set_output(it, out);
}

void tensor_iter_set_output(TensorIter *it, TensorObject *out)
{
    ASSERT(out->ndim == it->ndim);
    ASSERT(out->dtype == it->dtype);
    for (int i = 0; i < it->ndim; ++i) ASSERT(out->shape[i] == it->shape[i]);

    it->out.data = (char *)out->storage->data + out->offset * tensor_dtypes[out->dtype].size;
    memcpy(it->out.strides, out->strides, (size_t)it->ndim * sizeof(int64_t));
}

#ifdef __cplusplus
}
#endif
