/*
 * This file is part of the koala project with MIT License.
 * Copyright (c) zhuguangxiang <zhuguangxiang@gmail.com>.
 */

#include "tensor_format.h"
#include <math.h>
#include <stdio.h>
#include "tensor_dtype.h"
#include "tensorobj.h"

#ifdef __cplusplus
extern "C" {
#endif

enum {
    TENSOR_PRINT_PRECISION = 4,
    TENSOR_PRINT_THRESHOLD = 1000,
    TENSOR_PRINT_EDGEITEMS = 3,
};

/* Formatting widens values to double; scalar reads retain the tensor dtype. */
static double tensor_format_get_f64(TensorObject *t, int64_t pos)
{
    void *p = (char *)t->storage->data + (t->offset + pos) * tensor_dtypes[t->dtype].size;
    switch (t->dtype) {
        case TENSOR_F32:
            return (double)*(float *)p;
        case TENSOR_F64:
            return (double)*(double *)p;
        case TENSOR_F16:
            return (double)*(_Float16 *)p;
        case TENSOR_BF16:
            return (double)*(__bf16 *)p;
        case TENSOR_BOOL:
            return (double)*(uint8_t *)p;
        case TENSOR_INT8:
            return (double)*(int8_t *)p;
        case TENSOR_INT16:
            return (double)*(int16_t *)p;
        case TENSOR_INT32:
            return (double)*(int32_t *)p;
        case TENSOR_INT64:
            return (double)*(int64_t *)p;
        case TENSOR_UINT8:
            return (double)*(uint8_t *)p;
        case TENSOR_UINT16:
            return (double)*(uint16_t *)p;
        case TENSOR_UINT32:
            return (double)*(uint32_t *)p;
        case TENSOR_UINT64:
            return (double)*(uint64_t *)p;
    }
    UNREACHABLE();
    return 0.0;
}

static const char *tensor_dtype_name(TensorDType dtype)
{
    ASSERT(dtype < TENSOR_NUM_DTYPES);
    return tensor_dtypes[dtype].name;
}

/* bools and integers use concise forms; floats retain precision and a trailing dot
 * when every finite value is integer-valued. */
static int tensor_elem_str(char *buf, double v, int int_mode, int kind)
{
    if (kind == TENSOR_KIND_BOOL) {
        if (v != 0.0) {
            buf[0] = 'T';
            buf[1] = 'r';
            buf[2] = 'u';
            buf[3] = 'e';
            buf[4] = '\0';
            return 4;
        }
        buf[0] = 'F';
        buf[1] = 'a';
        buf[2] = 'l';
        buf[3] = 's';
        buf[4] = 'e';
        buf[5] = '\0';
        return 5;
    }

    if (isnan(v)) {
        buf[0] = 'n';
        buf[1] = 'a';
        buf[2] = 'n';
        buf[3] = '\0';
        return 3;
    }

    if (isinf(v)) {
        if (v > 0) {
            buf[0] = 'i';
            buf[1] = 'n';
            buf[2] = 'f';
            buf[3] = '\0';
            return 3;
        }
        buf[0] = '-';
        buf[1] = 'i';
        buf[2] = 'n';
        buf[3] = '\0';
        return 4;
    }

    if (kind == TENSOR_KIND_INT) return snprintf(buf, 64, "%.0f", v);

    if (int_mode) {
        int n = snprintf(buf, 64, "%.0f", v);
        buf[n] = '.';
        buf[n + 1] = '\0';
        return n + 1;
    }

    return snprintf(buf, 64, "%.*f", TENSOR_PRINT_PRECISION, v);
}

typedef struct {
    /* all finite values are integer-valued: print `1.` instead of `1.0000` */
    int int_mode;
    /* elements are right-aligned to the widest rendered value */
    int max_width;
    int kind;
} TensorPrintFmt;

/* Two passes decide float formatting and then measure the widest element. */
static void tensor_compute_fmt(TensorObject *t, TensorPrintFmt *pf)
{
    pf->int_mode = 1;
    pf->max_width = 0;
    pf->kind = tensor_dtypes[t->dtype].kind;

    int64_t idx[TENSOR_MAX_NDIM];
    for (int i = 0; i < TENSOR_MAX_NDIM; ++i) idx[i] = 0;
    char buf[64];

    for (int64_t n = 0; n < t->numel; ++n) {
        int64_t pos = 0;
        for (int i = 0; i < t->ndim; ++i) pos += idx[i] * t->strides[i];
        double v = tensor_format_get_f64(t, pos);
        if (!isnan(v) && !isinf(v) && v != floor(v)) pf->int_mode = 0;
        for (int i = t->ndim - 1; i >= 0; --i) {
            idx[i]++;
            if (idx[i] < t->shape[i]) break;
            idx[i] = 0;
        }
    }

    for (int i = 0; i < TENSOR_MAX_NDIM; ++i) idx[i] = 0;

    for (int64_t n = 0; n < t->numel; ++n) {
        int64_t pos = 0;
        for (int i = 0; i < t->ndim; ++i) pos += idx[i] * t->strides[i];
        double v = tensor_format_get_f64(t, pos);
        int len = tensor_elem_str(buf, v, pf->int_mode, pf->kind);
        if (len > pf->max_width) pf->max_width = len;
        for (int i = t->ndim - 1; i >= 0; --i) {
            idx[i]++;
            if (idx[i] < t->shape[i]) break;
            idx[i] = 0;
        }
    }
}

typedef struct {
    TensorObject *t;
    Formatter *fmt;
    TensorPrintFmt pf;
    /* Large dimensions collapse to `...`. */
    int summarize;
} TensorPrintCtx;

static void tensor_fmt_elem(TensorPrintCtx *ctx, int64_t pos)
{
    char buf[64];
    double v = tensor_format_get_f64(ctx->t, pos);
    int len = tensor_elem_str(buf, v, ctx->pf.int_mode, ctx->pf.kind);
    for (int i = len; i < ctx->pf.max_width; ++i) buf_write_char(&ctx->fmt->buf, ' ');
    buf_write_nstr(&ctx->fmt->buf, buf, len);
}

static void tensor_fmt_ellipsis(TensorPrintCtx *ctx)
{
    int w = ctx->pf.max_width;
    if (w < 3) w = 3;
    for (int i = 3; i < w; ++i) buf_write_char(&ctx->fmt->buf, ' ');
    buf_write_str(&ctx->fmt->buf, "...");
}

/* The last dimension stays inline; higher dimensions continue on aligned lines. */
static void tensor_fmt_dim(TensorPrintCtx *ctx, int dim, int64_t pos, int indent)
{
    TensorObject *t = ctx->t;
    Formatter *fmt = ctx->fmt;

    if (dim == t->ndim) {
        tensor_fmt_elem(ctx, pos);
        return;
    }

    int64_t n = t->shape[dim];
    int last = (dim == t->ndim - 1);
    int sum = ctx->summarize && n > 2 * TENSOR_PRINT_EDGEITEMS;
    int nitems = n;
    if (sum) nitems = 2 * TENSOR_PRINT_EDGEITEMS + 1;

    buf_write_char(&fmt->buf, '[');
    for (int k = 0; k < nitems; ++k) {
        if (k > 0) {
            if (last) {
                buf_write_str(&fmt->buf, ", ");
            } else {
                buf_write_str(&fmt->buf, ",\n");
                if (t->ndim - dim >= 3) buf_write_char(&fmt->buf, '\n');
                for (int s = 0; s < indent; ++s) buf_write_char(&fmt->buf, ' ');
            }
        }

        if (sum && k == TENSOR_PRINT_EDGEITEMS) {
            if (last) {
                tensor_fmt_ellipsis(ctx);
            } else {
                buf_write_str(&fmt->buf, "...");
            }
            continue;
        }

        int64_t i = k;
        if (sum && k > TENSOR_PRINT_EDGEITEMS) {
            i = n - TENSOR_PRINT_EDGEITEMS + (k - TENSOR_PRINT_EDGEITEMS - 1);
        }
        tensor_fmt_dim(ctx, dim + 1, pos + i * t->strides[dim], indent + 1);
    }
    buf_write_char(&fmt->buf, ']');
}

TValue tensor_format(TValue *self, TValue *args, int nargs)
{
    TensorObject *t = SELF_AS(tensor_type);
    ASSERT(nargs == 1);

    Formatter *fmt = kl_arg_fmt(0);
    if (!t->storage) {
        buf_write_str(&fmt->buf, "Tensor[freed]");
        return no_value;
    }

    buf_write_str(&fmt->buf, "Tensor(");

    TensorPrintCtx ctx;
    ctx.t = t;
    ctx.fmt = fmt;
    tensor_compute_fmt(t, &ctx.pf);
    ctx.summarize = (t->numel > TENSOR_PRINT_THRESHOLD);

    int col = 0;
    char *s = BUF_STR(fmt->buf);
    int len = BUF_LEN(fmt->buf);
    for (int i = len - 1; i >= 0; --i) {
        if (s[i] == '\n') break;
        col++;
    }

    tensor_fmt_dim(&ctx, 0, 0, col + 1);

    buf_write_str(&fmt->buf, ", shape=(");
    for (int i = 0; i < t->ndim; ++i) {
        if (i > 0) buf_write_str(&fmt->buf, ", ");
        buf_write_int64_str(&fmt->buf, t->shape[i]);
    }
    buf_write_str(&fmt->buf, "), dtype=");
    buf_write_str(&fmt->buf, tensor_dtype_name(t->dtype));
    buf_write_char(&fmt->buf, ')');

    return no_value;
}

#ifdef __cplusplus
}
#endif
