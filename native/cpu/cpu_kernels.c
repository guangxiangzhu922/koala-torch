/*
 * This file is part of the koala project with MIT License.
 * Copyright (c) zhuguangxiang <zhuguangxiang@gmail.com>.
 */

/* The CPU backend of the element-wise ops. Each kernel takes a whole TensorIter and
 * walks it itself: the outer dimensions as an odometer recursion, the innermost one as
 * a row loop specialized per dtype. A scalar operand is narrowed
 * to the element type here, into a local of the kernel, and read with stride 0.
 * Kernels never raise; they return a TensorStatus. */

#include <math.h>
#include "tensor_create.h"
#include "tensor_dispatch.h"
#include "tensor_dtype.h"

#ifdef __cplusplus
extern "C" {
#endif

#define CPU_DTYPE_LIST(X) \
    X(F32, "f32", float, float32, FLOAT) \
    X(F64, "f64", double, float64, FLOAT) \
    X(F16, "f16", _Float16, float16, FLOAT) \
    X(BF16, "bf16", __bf16, bfloat16, FLOAT) \
    X(BOOL, "bool", uint8_t, bool, BOOL) \
    X(INT8, "i8", int8_t, int8, INT) \
    X(INT16, "i16", int16_t, int16, INT) \
    X(INT32, "i32", int32_t, int32, INT) \
    X(INT64, "i64", int64_t, int64, INT) \
    X(UINT8, "u8", uint8_t, uint8, INT) \
    X(UINT16, "u16", uint16_t, uint16, INT) \
    X(UINT32, "u32", uint32_t, uint32, INT) \
    X(UINT64, "u64", uint64_t, uint64, INT)

/*---------------------------------------------------------------------------+
 |  Walks                                                                     |
 +---------------------------------------------------------------------------*/

typedef TensorStatus (*CpuRow2)(char *o, const char *a, const char *b, int64_t n, int64_t so,
                                int64_t sa, int64_t sb);
typedef TensorStatus (*CpuRow1)(char *o, const char *a, int64_t n, int64_t so, int64_t sa);

static TensorStatus walk2(TensorIter *it, int dim, char *o, const char *a, const char *b,
                          const int64_t *bs, int esize, CpuRow2 row)
{
    int64_t n = it->shape[dim];
    int64_t so = it->out.strides[dim];
    int64_t sa = it->in[0].strides[dim];
    if (dim == it->ndim - 1) return row(o, a, b, n, so, sa, bs[dim]);
    for (int64_t i = 0; i < n; ++i) {
        TensorStatus st = walk2(it, dim + 1, o + i * so * esize, a + i * sa * esize,
                                b + i * bs[dim] * esize, bs, esize, row);
        if (st != TENSOR_OK) return st;
    }
    return TENSOR_OK;
}

static TensorStatus run2(TensorIter *it, const char *b, const int64_t *bs, CpuRow2 row)
{
    if (it->numel == 0) return TENSOR_OK;
    int esize = tensor_dtypes[it->dtype].size;
    if (it->ndim == 0) return row(it->out.data, it->in[0].data, b, 1, 0, 0, 0);
    return walk2(it, 0, it->out.data, it->in[0].data, b, bs, esize, row);
}

static TensorStatus walk1(TensorIter *it, int dim, char *o, const char *a, const int64_t *as,
                          int esize, CpuRow1 row)
{
    int64_t n = it->shape[dim];
    int64_t so = it->out.strides[dim];
    if (dim == it->ndim - 1) return row(o, a, n, so, as[dim]);
    for (int64_t i = 0; i < n; ++i) {
        TensorStatus st =
            walk1(it, dim + 1, o + i * so * esize, a + i * as[dim] * esize, as, esize, row);
        if (st != TENSOR_OK) return st;
    }
    return TENSOR_OK;
}

/* `a` with strides `as`: an input, or the scalar with all-zero strides (fill) */
static TensorStatus run1(TensorIter *it, const char *a, const int64_t *as, CpuRow1 row)
{
    if (it->numel == 0) return TENSOR_OK;
    int esize = tensor_dtypes[it->dtype].size;
    if (it->ndim == 0) return row(it->out.data, a, 1, 0, 0);
    return walk1(it, 0, it->out.data, a, as, esize, row);
}

static const int64_t zero_strides[TENSOR_MAX_NDIM];

/* 8 bytes holding one narrowed scalar; the alignment covers every dtype */
typedef union {
    double d;
    int64_t i;
} CpuScalarBuf;

/*---------------------------------------------------------------------------+
 |  Binary                                                                    |
 +---------------------------------------------------------------------------*/

// clang-format off
#define CPU_BIN_ROW_(NAME, SUF, CTYPE, EXPR) \
    static TensorStatus bin_##NAME##_##SUF(char *o, const char *a, const char *b, int64_t n, \
                                           int64_t so, int64_t sa, int64_t sb) \
    { \
        CTYPE *op = (CTYPE *)o; \
        const CTYPE *ap = (const CTYPE *)a; \
        const CTYPE *bp = (const CTYPE *)b; \
        for (int64_t i = 0; i < n; ++i) { \
            CTYPE x = ap[i * sa]; \
            CTYPE y = bp[i * sb]; \
            EXPR \
        } \
        return TENSOR_OK; \
    }

/* integer division by zero is an error, float division follows IEEE-754 */
#define CPU_DIV_CHECK_FLOAT
#define CPU_DIV_CHECK_INT  if (y == 0) return TENSOR_ERR_DIV_ZERO;
#define CPU_DIV_CHECK_BOOL if (y == 0) return TENSOR_ERR_DIV_ZERO;

#define CPU_BIN_ROWS_(SUF, NAME, CTYPE, KNAME, KIND) \
    CPU_BIN_ROW_(add, SUF, CTYPE, op[i * so] = (CTYPE)(x + y);) \
    CPU_BIN_ROW_(sub, SUF, CTYPE, op[i * so] = (CTYPE)(x - y);) \
    CPU_BIN_ROW_(mul, SUF, CTYPE, op[i * so] = (CTYPE)(x * y);) \
    CPU_BIN_ROW_(div, SUF, CTYPE, CPU_DIV_CHECK_##KIND op[i * so] = (CTYPE)(x / y);) \
    static const CpuRow2 bin_rows_##SUF[TENSOR_NUM_BIN_OPS] = { \
        bin_add_##SUF, bin_sub_##SUF, bin_mul_##SUF, bin_div_##SUF, \
    };
CPU_DTYPE_LIST(CPU_BIN_ROWS_)
#undef CPU_BIN_ROWS_
// clang-format on

static TensorStatus cpu_binary(TensorIter *it, TensorBinaryOp op)
{
    CpuRow2 row = NULL;
    switch (it->dtype) {
#define CPU_BIN_CASE_(SUF, NAME, CTYPE, KNAME, KIND) \
    case TENSOR_##SUF: \
        row = bin_rows_##SUF[op]; \
        break;
        CPU_DTYPE_LIST(CPU_BIN_CASE_)
#undef CPU_BIN_CASE_
    }
    ASSERT(row);

    if (it->has_scalar) {
        /* narrowed to the element type into a kernel local, read with stride 0 */
        CpuScalarBuf s;
        tensor_put_f64(&s, it->dtype, it->scalar.f);
        return run2(it, (const char *)&s, zero_strides, row);
    }
    return run2(it, it->in[1].data, it->in[1].strides, row);
}

/*---------------------------------------------------------------------------+
 |  Unary and fill                                                            |
 +---------------------------------------------------------------------------*/

/* abs/relu stay in the element type, so a uint64 above 2^53 never goes through
 * double; bool is 0/1, abs and relu are the identity on it */
#define CPU_ABS_FLOAT \
    if (v < 0) v = -v;
#define CPU_ABS_INT \
    if (v < 0) v = -v;
#define CPU_ABS_BOOL
#define CPU_RELU_FLOAT \
    if (v < 0) v = 0;
#define CPU_RELU_INT \
    if (v < 0) v = 0;
#define CPU_RELU_BOOL

// clang-format off
#define CPU_UN_ROW_(NAME, SUF, CTYPE, BODY) \
    static TensorStatus un_##NAME##_##SUF(char *o, const char *a, int64_t n, int64_t so, \
                                          int64_t sa) \
    { \
        CTYPE *op = (CTYPE *)o; \
        const CTYPE *ap = (const CTYPE *)a; \
        for (int64_t i = 0; i < n; ++i) { \
            CTYPE v = ap[i * sa]; \
            BODY \
            op[i * so] = v; \
        } \
        return TENSOR_OK; \
    }

#define CPU_UN_ROWS_(SUF, NAME, CTYPE, KNAME, KIND) \
    CPU_UN_ROW_(neg, SUF, CTYPE, v = -v;) \
    CPU_UN_ROW_(exp, SUF, CTYPE, v = exp((double)v);) \
    CPU_UN_ROW_(log, SUF, CTYPE, v = log((double)v);) \
    CPU_UN_ROW_(sqrt, SUF, CTYPE, v = sqrt((double)v);) \
    CPU_UN_ROW_(abs, SUF, CTYPE, CPU_ABS_##KIND) \
    CPU_UN_ROW_(relu, SUF, CTYPE, CPU_RELU_##KIND) \
    CPU_UN_ROW_(sigmoid, SUF, CTYPE, v = 1.0 / (1.0 + exp(-(double)v));) \
    CPU_UN_ROW_(tanh, SUF, CTYPE, v = tanh((double)v);) \
    /* copy one element: the fill row, its source is the narrowed scalar */ \
    CPU_UN_ROW_(copy, SUF, CTYPE, ) \
    static const CpuRow1 un_rows_##SUF[TENSOR_NUM_UN_OPS] = { \
        un_neg_##SUF, un_exp_##SUF, un_log_##SUF, un_sqrt_##SUF, \
        un_abs_##SUF, un_relu_##SUF, un_sigmoid_##SUF, un_tanh_##SUF, \
    };
CPU_DTYPE_LIST(CPU_UN_ROWS_)
#undef CPU_UN_ROWS_
// clang-format on

static TensorStatus cpu_unary(TensorIter *it, TensorUnaryOp op)
{
    CpuRow1 row = NULL;
    switch (it->dtype) {
#define CPU_UN_CASE_(SUF, NAME, CTYPE, KNAME, KIND) \
    case TENSOR_##SUF: \
        row = un_rows_##SUF[op]; \
        break;
        CPU_DTYPE_LIST(CPU_UN_CASE_)
#undef CPU_UN_CASE_
    }
    ASSERT(row);
    return run1(it, it->in[0].data, it->in[0].strides, row);
}

static TensorStatus cpu_fill(TensorIter *it)
{
    ASSERT(it->has_scalar);
    CpuRow1 row = NULL;
    switch (it->dtype) {
#define CPU_FILL_CASE_(SUF, NAME, CTYPE, KNAME, KIND) \
    case TENSOR_##SUF: \
        row = un_copy_##SUF; \
        break;
        CPU_DTYPE_LIST(CPU_FILL_CASE_)
#undef CPU_FILL_CASE_
    }
    ASSERT(row);

    CpuScalarBuf s;
    tensor_put_f64(&s, it->dtype, it->scalar.f);
    return run1(it, (const char *)&s, zero_strides, row);
}

#undef CPU_DTYPE_LIST

const TensorKernels cpu_kernels = {
    .binary = cpu_binary,
    .unary = cpu_unary,
    .fill = cpu_fill,
};

#ifdef __cplusplus
}
#endif