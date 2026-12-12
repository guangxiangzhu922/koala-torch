/*
 * This file is part of the koala project with MIT License.
 * Copyright (c) zhuguangxiang <zhuguangxiang@gmail.com>.
 */

/* The torch creation factories (zeros, ones, full, arange, linspace, from_list,
 * scalar). Each factory has one dtype-parameterized implementation and explicit
 * per-dtype native entry points. The generic shells in __torch__.kl are
 * '@specialized(...) @native': a clone binds here by its mangled name
 * '<factory>_<koala type name>'. Scalar inputs arrive as float64 and narrow to the
 * element type (a weak scalar). */

#include <math.h>
#include "excobj.h"
#include "listobj.h"
#include "tensor_create.h"
#include "tensorobj.h"

#ifdef __cplusplus
extern "C" {
#endif

/* pub func zeros[U](shape ...int) Tensor[U] */
static TValue tensor_zeros_impl(TValue *args, int nargs, TensorDType dtype)
{
    ASSERT(nargs == 1);

    int64_t shape[TENSOR_MAX_NDIM];
    int ndim;
    if (!tensor_shape_arg(args, nargs, 0, shape, &ndim, "torch.zeros")) return error_value;

    /* the storage comes zeroed */
    TensorObject *t = tensor_alloc(ndim, shape, dtype, "torch.zeros");
    if (!t) return error_value;
    return obj_value(t);
}

/* pub func ones[U](shape ...int) Tensor[U] */
static TValue tensor_ones_impl(TValue *args, int nargs, TensorDType dtype)
{
    ASSERT(nargs == 1);

    int64_t shape[TENSOR_MAX_NDIM];
    int ndim;
    if (!tensor_shape_arg(args, nargs, 0, shape, &ndim, "torch.ones")) return error_value;

    TensorObject *t = tensor_alloc(ndim, shape, dtype, "torch.ones");
    if (!t) return error_value;

    for (int64_t i = 0; i < t->numel; ++i) tensor_set_f64(t, i, 1.0);
    return obj_value(t);
}

/* pub func full[U](v float64, shape ...int) Tensor[U] */
static TValue tensor_full_impl(TValue *args, int nargs, TensorDType dtype)
{
    ASSERT(nargs == 2);

    double v = kl_arg_float64(0);
    int64_t shape[TENSOR_MAX_NDIM];
    int ndim;
    if (!tensor_shape_arg(args, nargs, 1, shape, &ndim, "torch.full")) return error_value;

    TensorObject *t = tensor_alloc(ndim, shape, dtype, "torch.full");
    if (!t) return error_value;

    for (int64_t i = 0; i < t->numel; ++i) tensor_set_f64(t, i, v);
    return obj_value(t);
}

/* pub func scalar[U](v float64) Tensor[U] */
static TValue tensor_scalar_impl(TValue *args, int nargs, TensorDType dtype)
{
    ASSERT(nargs == 1);

    double v = kl_arg_float64(0);
    TensorObject *t = tensor_alloc(0, NULL, dtype, "torch.scalar");
    if (!t) return error_value;

    tensor_set_f64(t, 0, v);
    return obj_value(t);
}

/* pub func arange[U](start float64, stop float64, step = 1.0) Tensor[U] */
static TValue tensor_arange_impl(TValue *args, int nargs, TensorDType dtype)
{
    ASSERT(nargs == 2 || nargs == 3);

    double start = kl_arg_float64(0);
    double stop = kl_arg_float64(1);
    double step = 1.0;
    if (nargs == 3) step = kl_arg_float64(2);

    if (step == 0.0) {
        raise_exc_str("torch.arange: step must not be 0");
        return error_value;
    }

    int64_t n = (int64_t)ceil((stop - start) / step);
    if (n < 0) n = 0;

    int64_t shape[1] = { n };
    TensorObject *t = tensor_alloc(1, shape, dtype, "torch.arange");
    if (!t) return error_value;

    for (int64_t i = 0; i < n; ++i) tensor_set_f64(t, i, start + (double)i * step);
    return obj_value(t);
}

/* pub func linspace[U](start float64, stop float64, num = 50) Tensor[U] */
static TValue tensor_linspace_impl(TValue *args, int nargs, TensorDType dtype)
{
    ASSERT(nargs == 2 || nargs == 3);

    double start = kl_arg_float64(0);
    double stop = kl_arg_float64(1);
    int64_t num = 50;
    if (nargs == 3) num = kl_arg_int64(2);

    if (num < 0) {
        raise_exc_fmt("torch.linspace: num %ld is negative", (long)num);
        return error_value;
    }

    int64_t shape[1] = { num };
    TensorObject *t = tensor_alloc(1, shape, dtype, "torch.linspace");
    if (!t) return error_value;

    if (num == 1) {
        tensor_set_f64(t, 0, start);
        return obj_value(t);
    }

    double step = (stop - start) / (double)(num - 1);
    for (int64_t i = 0; i < num; ++i) tensor_set_f64(t, i, start + (double)i * step);
    /* the last value is exactly `stop`, not the accumulated rounding of the steps */
    if (num > 1) tensor_set_f64(t, num - 1, stop);

    return obj_value(t);
}

/* pub func from_list[U](data list[float64], shape ...int) Tensor[U] */
static TValue tensor_from_list_impl(TValue *args, int nargs, TensorDType dtype)
{
    ASSERT(nargs == 2);

    Object *data = kl_arg_obj_as(0, list_type);
    int len = kl_list_len(data);

    int64_t shape[TENSOR_MAX_NDIM];
    int ndim;
    if (!tensor_shape_arg(args, nargs, 1, shape, &ndim, "torch.from_list")) return error_value;

    /* without a shape the result is 1-D */
    if (ndim == 0) {
        shape[0] = len;
        ndim = 1;
    }

    /* check the count before allocating, a wrong shape must not take any memory */
    int64_t numel;
    if (!tensor_shape_numel(ndim, shape, dtype, &numel, "torch.from_list")) return error_value;
    if (numel != len) {
        raise_exc_fmt("torch.from_list: the shape holds %ld values, but data has %ld", (long)numel,
                      (long)len);
        return error_value;
    }

    TensorObject *t = tensor_alloc(ndim, shape, dtype, "torch.from_list");
    if (!t) return error_value;

    for (int i = 0; i < len; ++i) {
        TValue *item = kl_list_get(data, i);
        tensor_set_f64(t, i, to_float64(item));
    }
    return obj_value(t);
}

/* Each specialized clone has a dtype-specific entry point forwarding to its shared
 * implementation. */
static TValue tensor_zeros_F32(TValue *self, TValue *args, int nargs)
{
    return tensor_zeros_impl(args, nargs, TENSOR_F32);
}

static TValue tensor_ones_F32(TValue *self, TValue *args, int nargs)
{
    return tensor_ones_impl(args, nargs, TENSOR_F32);
}

static TValue tensor_full_F32(TValue *self, TValue *args, int nargs)
{
    return tensor_full_impl(args, nargs, TENSOR_F32);
}

static TValue tensor_scalar_F32(TValue *self, TValue *args, int nargs)
{
    return tensor_scalar_impl(args, nargs, TENSOR_F32);
}

static TValue tensor_arange_F32(TValue *self, TValue *args, int nargs)
{
    return tensor_arange_impl(args, nargs, TENSOR_F32);
}

static TValue tensor_linspace_F32(TValue *self, TValue *args, int nargs)
{
    return tensor_linspace_impl(args, nargs, TENSOR_F32);
}

static TValue tensor_from_list_F32(TValue *self, TValue *args, int nargs)
{
    return tensor_from_list_impl(args, nargs, TENSOR_F32);
}

static TValue tensor_zeros_F64(TValue *self, TValue *args, int nargs)
{
    return tensor_zeros_impl(args, nargs, TENSOR_F64);
}

static TValue tensor_ones_F64(TValue *self, TValue *args, int nargs)
{
    return tensor_ones_impl(args, nargs, TENSOR_F64);
}

static TValue tensor_full_F64(TValue *self, TValue *args, int nargs)
{
    return tensor_full_impl(args, nargs, TENSOR_F64);
}

static TValue tensor_scalar_F64(TValue *self, TValue *args, int nargs)
{
    return tensor_scalar_impl(args, nargs, TENSOR_F64);
}

static TValue tensor_arange_F64(TValue *self, TValue *args, int nargs)
{
    return tensor_arange_impl(args, nargs, TENSOR_F64);
}

static TValue tensor_linspace_F64(TValue *self, TValue *args, int nargs)
{
    return tensor_linspace_impl(args, nargs, TENSOR_F64);
}

static TValue tensor_from_list_F64(TValue *self, TValue *args, int nargs)
{
    return tensor_from_list_impl(args, nargs, TENSOR_F64);
}

static TValue tensor_zeros_F16(TValue *self, TValue *args, int nargs)
{
    return tensor_zeros_impl(args, nargs, TENSOR_F16);
}

static TValue tensor_ones_F16(TValue *self, TValue *args, int nargs)
{
    return tensor_ones_impl(args, nargs, TENSOR_F16);
}

static TValue tensor_full_F16(TValue *self, TValue *args, int nargs)
{
    return tensor_full_impl(args, nargs, TENSOR_F16);
}

static TValue tensor_scalar_F16(TValue *self, TValue *args, int nargs)
{
    return tensor_scalar_impl(args, nargs, TENSOR_F16);
}

static TValue tensor_arange_F16(TValue *self, TValue *args, int nargs)
{
    return tensor_arange_impl(args, nargs, TENSOR_F16);
}

static TValue tensor_linspace_F16(TValue *self, TValue *args, int nargs)
{
    return tensor_linspace_impl(args, nargs, TENSOR_F16);
}

static TValue tensor_from_list_F16(TValue *self, TValue *args, int nargs)
{
    return tensor_from_list_impl(args, nargs, TENSOR_F16);
}

static TValue tensor_zeros_BF16(TValue *self, TValue *args, int nargs)
{
    return tensor_zeros_impl(args, nargs, TENSOR_BF16);
}

static TValue tensor_ones_BF16(TValue *self, TValue *args, int nargs)
{
    return tensor_ones_impl(args, nargs, TENSOR_BF16);
}

static TValue tensor_full_BF16(TValue *self, TValue *args, int nargs)
{
    return tensor_full_impl(args, nargs, TENSOR_BF16);
}

static TValue tensor_scalar_BF16(TValue *self, TValue *args, int nargs)
{
    return tensor_scalar_impl(args, nargs, TENSOR_BF16);
}

static TValue tensor_arange_BF16(TValue *self, TValue *args, int nargs)
{
    return tensor_arange_impl(args, nargs, TENSOR_BF16);
}

static TValue tensor_linspace_BF16(TValue *self, TValue *args, int nargs)
{
    return tensor_linspace_impl(args, nargs, TENSOR_BF16);
}

static TValue tensor_from_list_BF16(TValue *self, TValue *args, int nargs)
{
    return tensor_from_list_impl(args, nargs, TENSOR_BF16);
}

static TValue tensor_zeros_BOOL(TValue *self, TValue *args, int nargs)
{
    return tensor_zeros_impl(args, nargs, TENSOR_BOOL);
}

static TValue tensor_ones_BOOL(TValue *self, TValue *args, int nargs)
{
    return tensor_ones_impl(args, nargs, TENSOR_BOOL);
}

static TValue tensor_full_BOOL(TValue *self, TValue *args, int nargs)
{
    return tensor_full_impl(args, nargs, TENSOR_BOOL);
}

static TValue tensor_scalar_BOOL(TValue *self, TValue *args, int nargs)
{
    return tensor_scalar_impl(args, nargs, TENSOR_BOOL);
}

static TValue tensor_arange_BOOL(TValue *self, TValue *args, int nargs)
{
    return tensor_arange_impl(args, nargs, TENSOR_BOOL);
}

static TValue tensor_linspace_BOOL(TValue *self, TValue *args, int nargs)
{
    return tensor_linspace_impl(args, nargs, TENSOR_BOOL);
}

static TValue tensor_from_list_BOOL(TValue *self, TValue *args, int nargs)
{
    return tensor_from_list_impl(args, nargs, TENSOR_BOOL);
}

static TValue tensor_zeros_INT8(TValue *self, TValue *args, int nargs)
{
    return tensor_zeros_impl(args, nargs, TENSOR_INT8);
}

static TValue tensor_ones_INT8(TValue *self, TValue *args, int nargs)
{
    return tensor_ones_impl(args, nargs, TENSOR_INT8);
}

static TValue tensor_full_INT8(TValue *self, TValue *args, int nargs)
{
    return tensor_full_impl(args, nargs, TENSOR_INT8);
}

static TValue tensor_scalar_INT8(TValue *self, TValue *args, int nargs)
{
    return tensor_scalar_impl(args, nargs, TENSOR_INT8);
}

static TValue tensor_arange_INT8(TValue *self, TValue *args, int nargs)
{
    return tensor_arange_impl(args, nargs, TENSOR_INT8);
}

static TValue tensor_linspace_INT8(TValue *self, TValue *args, int nargs)
{
    return tensor_linspace_impl(args, nargs, TENSOR_INT8);
}

static TValue tensor_from_list_INT8(TValue *self, TValue *args, int nargs)
{
    return tensor_from_list_impl(args, nargs, TENSOR_INT8);
}

static TValue tensor_zeros_INT16(TValue *self, TValue *args, int nargs)
{
    return tensor_zeros_impl(args, nargs, TENSOR_INT16);
}

static TValue tensor_ones_INT16(TValue *self, TValue *args, int nargs)
{
    return tensor_ones_impl(args, nargs, TENSOR_INT16);
}

static TValue tensor_full_INT16(TValue *self, TValue *args, int nargs)
{
    return tensor_full_impl(args, nargs, TENSOR_INT16);
}

static TValue tensor_scalar_INT16(TValue *self, TValue *args, int nargs)
{
    return tensor_scalar_impl(args, nargs, TENSOR_INT16);
}

static TValue tensor_arange_INT16(TValue *self, TValue *args, int nargs)
{
    return tensor_arange_impl(args, nargs, TENSOR_INT16);
}

static TValue tensor_linspace_INT16(TValue *self, TValue *args, int nargs)
{
    return tensor_linspace_impl(args, nargs, TENSOR_INT16);
}

static TValue tensor_from_list_INT16(TValue *self, TValue *args, int nargs)
{
    return tensor_from_list_impl(args, nargs, TENSOR_INT16);
}

static TValue tensor_zeros_INT32(TValue *self, TValue *args, int nargs)
{
    return tensor_zeros_impl(args, nargs, TENSOR_INT32);
}

static TValue tensor_ones_INT32(TValue *self, TValue *args, int nargs)
{
    return tensor_ones_impl(args, nargs, TENSOR_INT32);
}

static TValue tensor_full_INT32(TValue *self, TValue *args, int nargs)
{
    return tensor_full_impl(args, nargs, TENSOR_INT32);
}

static TValue tensor_scalar_INT32(TValue *self, TValue *args, int nargs)
{
    return tensor_scalar_impl(args, nargs, TENSOR_INT32);
}

static TValue tensor_arange_INT32(TValue *self, TValue *args, int nargs)
{
    return tensor_arange_impl(args, nargs, TENSOR_INT32);
}

static TValue tensor_linspace_INT32(TValue *self, TValue *args, int nargs)
{
    return tensor_linspace_impl(args, nargs, TENSOR_INT32);
}

static TValue tensor_from_list_INT32(TValue *self, TValue *args, int nargs)
{
    return tensor_from_list_impl(args, nargs, TENSOR_INT32);
}

static TValue tensor_zeros_INT64(TValue *self, TValue *args, int nargs)
{
    return tensor_zeros_impl(args, nargs, TENSOR_INT64);
}

static TValue tensor_ones_INT64(TValue *self, TValue *args, int nargs)
{
    return tensor_ones_impl(args, nargs, TENSOR_INT64);
}

static TValue tensor_full_INT64(TValue *self, TValue *args, int nargs)
{
    return tensor_full_impl(args, nargs, TENSOR_INT64);
}

static TValue tensor_scalar_INT64(TValue *self, TValue *args, int nargs)
{
    return tensor_scalar_impl(args, nargs, TENSOR_INT64);
}

static TValue tensor_arange_INT64(TValue *self, TValue *args, int nargs)
{
    return tensor_arange_impl(args, nargs, TENSOR_INT64);
}

static TValue tensor_linspace_INT64(TValue *self, TValue *args, int nargs)
{
    return tensor_linspace_impl(args, nargs, TENSOR_INT64);
}

static TValue tensor_from_list_INT64(TValue *self, TValue *args, int nargs)
{
    return tensor_from_list_impl(args, nargs, TENSOR_INT64);
}

static TValue tensor_zeros_UINT8(TValue *self, TValue *args, int nargs)
{
    return tensor_zeros_impl(args, nargs, TENSOR_UINT8);
}

static TValue tensor_ones_UINT8(TValue *self, TValue *args, int nargs)
{
    return tensor_ones_impl(args, nargs, TENSOR_UINT8);
}

static TValue tensor_full_UINT8(TValue *self, TValue *args, int nargs)
{
    return tensor_full_impl(args, nargs, TENSOR_UINT8);
}

static TValue tensor_scalar_UINT8(TValue *self, TValue *args, int nargs)
{
    return tensor_scalar_impl(args, nargs, TENSOR_UINT8);
}

static TValue tensor_arange_UINT8(TValue *self, TValue *args, int nargs)
{
    return tensor_arange_impl(args, nargs, TENSOR_UINT8);
}

static TValue tensor_linspace_UINT8(TValue *self, TValue *args, int nargs)
{
    return tensor_linspace_impl(args, nargs, TENSOR_UINT8);
}

static TValue tensor_from_list_UINT8(TValue *self, TValue *args, int nargs)
{
    return tensor_from_list_impl(args, nargs, TENSOR_UINT8);
}

static TValue tensor_zeros_UINT16(TValue *self, TValue *args, int nargs)
{
    return tensor_zeros_impl(args, nargs, TENSOR_UINT16);
}

static TValue tensor_ones_UINT16(TValue *self, TValue *args, int nargs)
{
    return tensor_ones_impl(args, nargs, TENSOR_UINT16);
}

static TValue tensor_full_UINT16(TValue *self, TValue *args, int nargs)
{
    return tensor_full_impl(args, nargs, TENSOR_UINT16);
}

static TValue tensor_scalar_UINT16(TValue *self, TValue *args, int nargs)
{
    return tensor_scalar_impl(args, nargs, TENSOR_UINT16);
}

static TValue tensor_arange_UINT16(TValue *self, TValue *args, int nargs)
{
    return tensor_arange_impl(args, nargs, TENSOR_UINT16);
}

static TValue tensor_linspace_UINT16(TValue *self, TValue *args, int nargs)
{
    return tensor_linspace_impl(args, nargs, TENSOR_UINT16);
}

static TValue tensor_from_list_UINT16(TValue *self, TValue *args, int nargs)
{
    return tensor_from_list_impl(args, nargs, TENSOR_UINT16);
}

static TValue tensor_zeros_UINT32(TValue *self, TValue *args, int nargs)
{
    return tensor_zeros_impl(args, nargs, TENSOR_UINT32);
}

static TValue tensor_ones_UINT32(TValue *self, TValue *args, int nargs)
{
    return tensor_ones_impl(args, nargs, TENSOR_UINT32);
}

static TValue tensor_full_UINT32(TValue *self, TValue *args, int nargs)
{
    return tensor_full_impl(args, nargs, TENSOR_UINT32);
}

static TValue tensor_scalar_UINT32(TValue *self, TValue *args, int nargs)
{
    return tensor_scalar_impl(args, nargs, TENSOR_UINT32);
}

static TValue tensor_arange_UINT32(TValue *self, TValue *args, int nargs)
{
    return tensor_arange_impl(args, nargs, TENSOR_UINT32);
}

static TValue tensor_linspace_UINT32(TValue *self, TValue *args, int nargs)
{
    return tensor_linspace_impl(args, nargs, TENSOR_UINT32);
}

static TValue tensor_from_list_UINT32(TValue *self, TValue *args, int nargs)
{
    return tensor_from_list_impl(args, nargs, TENSOR_UINT32);
}

static TValue tensor_zeros_UINT64(TValue *self, TValue *args, int nargs)
{
    return tensor_zeros_impl(args, nargs, TENSOR_UINT64);
}

static TValue tensor_ones_UINT64(TValue *self, TValue *args, int nargs)
{
    return tensor_ones_impl(args, nargs, TENSOR_UINT64);
}

static TValue tensor_full_UINT64(TValue *self, TValue *args, int nargs)
{
    return tensor_full_impl(args, nargs, TENSOR_UINT64);
}

static TValue tensor_scalar_UINT64(TValue *self, TValue *args, int nargs)
{
    return tensor_scalar_impl(args, nargs, TENSOR_UINT64);
}

static TValue tensor_arange_UINT64(TValue *self, TValue *args, int nargs)
{
    return tensor_arange_impl(args, nargs, TENSOR_UINT64);
}

static TValue tensor_linspace_UINT64(TValue *self, TValue *args, int nargs)
{
    return tensor_linspace_impl(args, nargs, TENSOR_UINT64);
}

static TValue tensor_from_list_UINT64(TValue *self, TValue *args, int nargs)
{
    return tensor_from_list_impl(args, nargs, TENSOR_UINT64);
}

/* Register every specialized clone by its koala dtype name. */
void tensor_reg_factories(NativeLib *lib)
{
    kl_reg_func(lib, "zeros_float32", tensor_zeros_F32);
    kl_reg_func(lib, "ones_float32", tensor_ones_F32);
    kl_reg_func(lib, "full_float32", tensor_full_F32);
    kl_reg_func(lib, "scalar_float32", tensor_scalar_F32);
    kl_reg_func(lib, "arange_float32", tensor_arange_F32);
    kl_reg_func(lib, "linspace_float32", tensor_linspace_F32);
    kl_reg_func(lib, "from_list_float32", tensor_from_list_F32);
    kl_reg_func(lib, "zeros_float64", tensor_zeros_F64);
    kl_reg_func(lib, "ones_float64", tensor_ones_F64);
    kl_reg_func(lib, "full_float64", tensor_full_F64);
    kl_reg_func(lib, "scalar_float64", tensor_scalar_F64);
    kl_reg_func(lib, "arange_float64", tensor_arange_F64);
    kl_reg_func(lib, "linspace_float64", tensor_linspace_F64);
    kl_reg_func(lib, "from_list_float64", tensor_from_list_F64);
    kl_reg_func(lib, "zeros_float16", tensor_zeros_F16);
    kl_reg_func(lib, "ones_float16", tensor_ones_F16);
    kl_reg_func(lib, "full_float16", tensor_full_F16);
    kl_reg_func(lib, "scalar_float16", tensor_scalar_F16);
    kl_reg_func(lib, "arange_float16", tensor_arange_F16);
    kl_reg_func(lib, "linspace_float16", tensor_linspace_F16);
    kl_reg_func(lib, "from_list_float16", tensor_from_list_F16);
    kl_reg_func(lib, "zeros_bfloat16", tensor_zeros_BF16);
    kl_reg_func(lib, "ones_bfloat16", tensor_ones_BF16);
    kl_reg_func(lib, "full_bfloat16", tensor_full_BF16);
    kl_reg_func(lib, "scalar_bfloat16", tensor_scalar_BF16);
    kl_reg_func(lib, "arange_bfloat16", tensor_arange_BF16);
    kl_reg_func(lib, "linspace_bfloat16", tensor_linspace_BF16);
    kl_reg_func(lib, "from_list_bfloat16", tensor_from_list_BF16);
    kl_reg_func(lib, "zeros_bool", tensor_zeros_BOOL);
    kl_reg_func(lib, "ones_bool", tensor_ones_BOOL);
    kl_reg_func(lib, "full_bool", tensor_full_BOOL);
    kl_reg_func(lib, "scalar_bool", tensor_scalar_BOOL);
    kl_reg_func(lib, "arange_bool", tensor_arange_BOOL);
    kl_reg_func(lib, "linspace_bool", tensor_linspace_BOOL);
    kl_reg_func(lib, "from_list_bool", tensor_from_list_BOOL);
    kl_reg_func(lib, "zeros_int8", tensor_zeros_INT8);
    kl_reg_func(lib, "ones_int8", tensor_ones_INT8);
    kl_reg_func(lib, "full_int8", tensor_full_INT8);
    kl_reg_func(lib, "scalar_int8", tensor_scalar_INT8);
    kl_reg_func(lib, "arange_int8", tensor_arange_INT8);
    kl_reg_func(lib, "linspace_int8", tensor_linspace_INT8);
    kl_reg_func(lib, "from_list_int8", tensor_from_list_INT8);
    kl_reg_func(lib, "zeros_int16", tensor_zeros_INT16);
    kl_reg_func(lib, "ones_int16", tensor_ones_INT16);
    kl_reg_func(lib, "full_int16", tensor_full_INT16);
    kl_reg_func(lib, "scalar_int16", tensor_scalar_INT16);
    kl_reg_func(lib, "arange_int16", tensor_arange_INT16);
    kl_reg_func(lib, "linspace_int16", tensor_linspace_INT16);
    kl_reg_func(lib, "from_list_int16", tensor_from_list_INT16);
    kl_reg_func(lib, "zeros_int32", tensor_zeros_INT32);
    kl_reg_func(lib, "ones_int32", tensor_ones_INT32);
    kl_reg_func(lib, "full_int32", tensor_full_INT32);
    kl_reg_func(lib, "scalar_int32", tensor_scalar_INT32);
    kl_reg_func(lib, "arange_int32", tensor_arange_INT32);
    kl_reg_func(lib, "linspace_int32", tensor_linspace_INT32);
    kl_reg_func(lib, "from_list_int32", tensor_from_list_INT32);
    kl_reg_func(lib, "zeros_int64", tensor_zeros_INT64);
    kl_reg_func(lib, "ones_int64", tensor_ones_INT64);
    kl_reg_func(lib, "full_int64", tensor_full_INT64);
    kl_reg_func(lib, "scalar_int64", tensor_scalar_INT64);
    kl_reg_func(lib, "arange_int64", tensor_arange_INT64);
    kl_reg_func(lib, "linspace_int64", tensor_linspace_INT64);
    kl_reg_func(lib, "from_list_int64", tensor_from_list_INT64);
    kl_reg_func(lib, "zeros_uint8", tensor_zeros_UINT8);
    kl_reg_func(lib, "ones_uint8", tensor_ones_UINT8);
    kl_reg_func(lib, "full_uint8", tensor_full_UINT8);
    kl_reg_func(lib, "scalar_uint8", tensor_scalar_UINT8);
    kl_reg_func(lib, "arange_uint8", tensor_arange_UINT8);
    kl_reg_func(lib, "linspace_uint8", tensor_linspace_UINT8);
    kl_reg_func(lib, "from_list_uint8", tensor_from_list_UINT8);
    kl_reg_func(lib, "zeros_uint16", tensor_zeros_UINT16);
    kl_reg_func(lib, "ones_uint16", tensor_ones_UINT16);
    kl_reg_func(lib, "full_uint16", tensor_full_UINT16);
    kl_reg_func(lib, "scalar_uint16", tensor_scalar_UINT16);
    kl_reg_func(lib, "arange_uint16", tensor_arange_UINT16);
    kl_reg_func(lib, "linspace_uint16", tensor_linspace_UINT16);
    kl_reg_func(lib, "from_list_uint16", tensor_from_list_UINT16);
    kl_reg_func(lib, "zeros_uint32", tensor_zeros_UINT32);
    kl_reg_func(lib, "ones_uint32", tensor_ones_UINT32);
    kl_reg_func(lib, "full_uint32", tensor_full_UINT32);
    kl_reg_func(lib, "scalar_uint32", tensor_scalar_UINT32);
    kl_reg_func(lib, "arange_uint32", tensor_arange_UINT32);
    kl_reg_func(lib, "linspace_uint32", tensor_linspace_UINT32);
    kl_reg_func(lib, "from_list_uint32", tensor_from_list_UINT32);
    kl_reg_func(lib, "zeros_uint64", tensor_zeros_UINT64);
    kl_reg_func(lib, "ones_uint64", tensor_ones_UINT64);
    kl_reg_func(lib, "full_uint64", tensor_full_UINT64);
    kl_reg_func(lib, "scalar_uint64", tensor_scalar_UINT64);
    kl_reg_func(lib, "arange_uint64", tensor_arange_UINT64);
    kl_reg_func(lib, "linspace_uint64", tensor_linspace_UINT64);
    kl_reg_func(lib, "from_list_uint64", tensor_from_list_UINT64);
}

#ifdef __cplusplus
}
#endif