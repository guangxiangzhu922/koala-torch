/*
 * This file is part of the koala project with MIT License.
 * Copyright (c) zhuguangxiang <zhuguangxiang@gmail.com>.
 */

/* The front of the element-wise ops, independent of the device: check the arguments,
 * build a TensorIter, allocate the output on the device of the inputs, dispatch to the
 * kernels registered for that device, and turn a TensorStatus into a panic. */

#include "tensor_ops.h"
#include "excobj.h"
#include "tensor_create.h"
#include "tensor_dispatch.h"
#include "tensor_dtype.h"

#ifdef __cplusplus
extern "C" {
#endif

/* the kernels of `dev`; raises when no backend registered any */
static const TensorKernels *ops_kernels(Device dev, const char *who)
{
    const TensorKernels *k = tensor_find_kernels(dev);
    if (!k) {
        char buf[32];
        device_str(dev, buf, sizeof(buf));
        raise_exc_fmt("%s: no kernels for device %s", who, buf);
    }
    return k;
}

static int ops_status(TensorStatus st, const char *who)
{
    switch (st) {
        case TENSOR_OK:
            return 1;
        case TENSOR_ERR_DIV_ZERO:
            raise_exc_fmt("%s: division by zero", who);
            return 0;
    }

    raise_exc_fmt("%s: kernel failed (%d)", who, (int)st);
    return 0;
}

/* A stride-0 dimension of extent > 1 aliases one element; writing through it would be
 * order-dependent. No op produces such a view yet, expand() will (M3). */
static int ops_writable(TensorObject *t, const char *who)
{
    for (int i = 0; i < t->ndim; ++i) {
        if (t->shape[i] > 1 && t->strides[i] == 0) {
            raise_exc_fmt("%s: writing into an expanded view is not allowed", who);
            return 0;
        }
    }
    return 1;
}

/* the broadcast shape of an in-place op must be exactly the shape of self */
static int ops_same_shape(TensorIter *it, TensorObject *t, const char *who)
{
    int same = (it->ndim == t->ndim);
    for (int i = 0; same && i < it->ndim; ++i) {
        if (it->shape[i] != t->shape[i]) same = 0;
    }
    if (same) return 1;

    char bbuf[TENSOR_SHAPE_STR_CAP];
    char tbuf[TENSOR_SHAPE_STR_CAP];
    tensor_shape_str(it->shape, it->ndim, bbuf, sizeof(bbuf));
    tensor_shape_str(t->shape, t->ndim, tbuf, sizeof(tbuf));
    raise_exc_fmt("%s: cannot broadcast shape %s to %s", who, bbuf, tbuf);
    return 0;
}

/* __add__/__sub__/__mul__/__div__ and the in-place forms; `who` names the panics */
TValue tensor_ops_binary(TValue *self, TValue *args, int nargs, TensorBinaryOp op, int inplace,
                         const char *who)
{
    TensorObject *t = SELF_AS(tensor_type);
    ASSERT(nargs == 1);
    if (!tensor_check(t, who)) return error_value;

    if (t->dtype == TENSOR_BOOL) {
        raise_exc_fmt("%s: not supported for bool tensors", who);
        return error_value;
    }
    if (inplace && !ops_writable(t, who)) return error_value;

    TensorIter it;
    tensor_iter_init(&it);
    tensor_iter_add_input(&it, t);
    if (is_ref(args + 0)) {
        TensorObject *b = kl_arg_obj_as(0, tensor_type);
        if (!tensor_check(b, who)) return error_value;
        tensor_iter_add_input(&it, b);
    } else {
        /* a weak scalar, passed by value; the kernel narrows it to the dtype */
        tensor_iter_add_scalar(&it, to_float64(args + 0));
    }
    if (!tensor_iter_build(&it, who)) return error_value;

    const TensorKernels *k = ops_kernels(it.device, who);
    if (!k) return error_value;

    TensorObject *out = t;
    if (inplace) {
        if (!ops_same_shape(&it, t, who)) return error_value;
    } else {
        out = tensor_alloc_on(it.ndim, it.shape, it.dtype, it.device, who);
        if (!out) return error_value;
    }
    tensor_iter_set_output(&it, out);

    if (!ops_status(k->binary(&it, op), who)) return error_value;
    return obj_value(out);
}

/* which ufuncs require a floating-point dtype (neg/abs/relu do not) */
static const int unary_float_only[TENSOR_NUM_UN_OPS] = { 0, 1, 1, 1, 0, 0, 1, 1 };

/* neg() and the ufuncs: a fresh contiguous tensor on the same device */
TValue tensor_ops_unary(TValue *self, TensorUnaryOp op, const char *who)
{
    TensorObject *t = SELF_AS(tensor_type);
    if (!tensor_check(t, who)) return error_value;

    int kind = tensor_dtypes[t->dtype].kind;
    if (op == TENSOR_UN_NEG && kind == TENSOR_KIND_BOOL) {
        raise_exc_fmt("%s: not supported for bool tensors", who);
        return error_value;
    }
    if (unary_float_only[op] && kind != TENSOR_KIND_FLOAT) {
        raise_exc_fmt("%s: only floating-point dtypes are supported, got %s", who,
                      tensor_dtypes[t->dtype].name);
        return error_value;
    }

    TensorIter it;
    tensor_iter_init(&it);
    tensor_iter_add_input(&it, t);
    if (!tensor_iter_build(&it, who)) return error_value;

    const TensorKernels *k = ops_kernels(it.device, who);
    if (!k) return error_value;

    TensorObject *out = tensor_alloc_on(it.ndim, it.shape, it.dtype, it.device, who);
    if (!out) return error_value;
    tensor_iter_set_output(&it, out);

    if (!ops_status(k->unary(&it, op), who)) return error_value;
    return obj_value(out);
}

/* fill_/zero_: every element of self becomes `v` */
TValue tensor_ops_fill(TValue *self, double v, const char *who)
{
    TensorObject *t = SELF_AS(tensor_type);
    if (!tensor_check(t, who)) return error_value;
    if (!ops_writable(t, who)) return error_value;

    TensorIter it;
    tensor_iter_init_output(&it, t);
    tensor_iter_add_scalar(&it, v);

    const TensorKernels *k = ops_kernels(it.device, who);
    if (!k) return error_value;

    if (!ops_status(k->fill(&it), who)) return error_value;
    return obj_value(t);
}

#ifdef __cplusplus
}
#endif
