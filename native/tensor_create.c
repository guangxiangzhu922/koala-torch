/*
 * This file is part of the koala project with MIT License.
 * Copyright (c) zhuguangxiang <zhuguangxiang@gmail.com>.
 */

#include "tensor_create.h"
#include "excobj.h"
#include "gc.h"
#include "tensor_dtype.h"
#include "tupleobj.h"

#ifdef __cplusplus
extern "C" {
#endif

static void tensor_set_row_major(TensorObject *t)
{
    int64_t acc = 1;
    for (int i = t->ndim - 1; i >= 0; --i) {
        t->strides[i] = acc;
        acc *= t->shape[i];
    }
}

int tensor_shape_numel(int ndim, const int64_t *shape, TensorDType dtype, int64_t *numel,
                       const char *who)
{
    if (ndim < 0 || ndim > TENSOR_MAX_NDIM) {
        raise_exc_fmt("%s: ndim %d is out of range [0, %d]", who, ndim, TENSOR_MAX_NDIM);
        return 0;
    }

    int64_t n = 1;
    for (int i = 0; i < ndim; ++i) {
        if (shape[i] < 0) {
            raise_exc_fmt("%s: dim %d is negative (%ld)", who, i, (long)shape[i]);
            return 0;
        }
        if (shape[i] != 0 && n > INT64_MAX / shape[i]) {
            raise_exc_fmt("%s: the shape holds too many elements", who);
            return 0;
        }
        n *= shape[i];
    }

    if (n > INT64_MAX / tensor_dtypes[dtype].size) {
        raise_exc_fmt("%s: the tensor is too large", who);
        return 0;
    }

    *numel = n;
    return 1;
}

TensorObject *tensor_alloc(int ndim, const int64_t *shape, TensorDType dtype, const char *who)
{
    return tensor_alloc_on(ndim, shape, dtype, device_default(), who);
}

TensorObject *tensor_alloc_on(int ndim, const int64_t *shape, TensorDType dtype, Device dev,
                              const char *who)
{
    int64_t numel;
    if (!tensor_shape_numel(ndim, shape, dtype, &numel, who)) return NULL;

    Storage *s = storage_new((size_t)(numel * tensor_dtypes[dtype].size), TENSOR_ALIGN, dev);

    TensorObject *t = gc_alloc_obj(t);
    INIT_OBJECT_HEAD(t, &tensor_type, 0);
    t->storage = s;
    t->offset = 0;
    t->numel = numel;
    t->ndim = ndim;
    t->dtype = dtype;
    t->ext_dims = NULL;

    if (ndim <= TENSOR_INLINE_DIMS) {
        t->shape = t->dims;
        t->strides = t->dims + TENSOR_INLINE_DIMS;
    } else {
        t->ext_dims = gc_alloc_bytes((int)(2 * ndim * sizeof(int64_t)));
        t->shape = t->ext_dims;
        t->strides = t->ext_dims + ndim;
    }

    for (int i = 0; i < ndim; ++i) t->shape[i] = shape[i];
    tensor_set_row_major(t);
    return t;
}

int tensor_shape_arg(TValue *args, int nargs, int index, int64_t *shape, int *ndim, const char *who)
{
    Object *ob = kl_arg_tuple(index);
    TValue *items = TUPLE_ITEMS(ob);
    int n = TUPLE_SIZE(ob);

    if (n > TENSOR_MAX_NDIM) {
        raise_exc_fmt("%s: ndim %d is out of range [0, %d]", who, n, TENSOR_MAX_NDIM);
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        int64_t d = to_int64(items + i);
        if (d < 0) {
            raise_exc_fmt("%s: dim %d is negative (%ld)", who, i, (long)d);
            return 0;
        }
        shape[i] = d;
    }

    *ndim = n;
    return 1;
}

static void *tensor_elem(TensorObject *t, int64_t pos)
{
    return (char *)t->storage->data + (t->offset + pos) * tensor_dtypes[t->dtype].size;
}

void tensor_put_f64(void *p, TensorDType dtype, double v)
{
    if (dtype == TENSOR_BOOL) {
        *(uint8_t *)p = (v != 0.0);
        return;
    }

    switch (dtype) {
        case TENSOR_F32:
            *(float *)p = (float)v;
            break;
        case TENSOR_F64:
            *(double *)p = (double)v;
            break;
        case TENSOR_F16:
            *(_Float16 *)p = (_Float16)v;
            break;
        case TENSOR_BF16:
            *(__bf16 *)p = (__bf16)v;
            break;
        case TENSOR_INT8:
            *(int8_t *)p = (int8_t)v;
            break;
        case TENSOR_INT16:
            *(int16_t *)p = (int16_t)v;
            break;
        case TENSOR_INT32:
            *(int32_t *)p = (int32_t)v;
            break;
        case TENSOR_INT64:
            *(int64_t *)p = (int64_t)v;
            break;
        case TENSOR_UINT8:
            *(uint8_t *)p = (uint8_t)v;
            break;
        case TENSOR_UINT16:
            *(uint16_t *)p = (uint16_t)v;
            break;
        case TENSOR_UINT32:
            *(uint32_t *)p = (uint32_t)v;
            break;
        case TENSOR_UINT64:
            *(uint64_t *)p = (uint64_t)v;
            break;
    }
}

void tensor_set_f64(TensorObject *t, int64_t pos, double v)
{
    tensor_put_f64(tensor_elem(t, pos), t->dtype, v);
}

#ifdef __cplusplus
}
#endif
