/*
 * This file is part of the koala project with MIT License.
 * Copyright (c) zhuguangxiang <zhuguangxiang@gmail.com>.
 */

#include "tensorobj.h"
#include "gc.h"
#include "listobj.h"
#include "tensor_create.h"
#include "tensor_dtype.h"
#include "tensor_format.h"
#include "tensor_ops.h"
#include "tupleobj.h"

#ifdef __cplusplus
extern "C" {
#endif

/* the element `pos` elements past the first one of the tensor, as a byte address */
static void *tensor_elem(TensorObject *t, int64_t pos)
{
    ASSERT(t != NULL);
    ASSERT(t->storage != NULL);
    ASSERT(t->storage->data != NULL);

    return (char *)t->storage->data + (t->offset + pos) * tensor_dtypes[t->dtype].size;
}

/* read one element as a TValue of its own dtype, so item()/at()/tolist() return T
 * (PyTorch semantics): int64 keeps full precision via .ival, floats widen losslessly. */
static TValue tensor_get_value(TensorObject *t, int64_t pos)
{
    void *p = tensor_elem(t, pos);
    ASSERT(p != NULL);

    switch (t->dtype) {
        case TENSOR_F32:
            return float32_value(*(float *)p);
        case TENSOR_F64:
            return float64_value(*(double *)p);
        case TENSOR_F16:
            return float16_value(*(_Float16 *)p);
        case TENSOR_BF16:
            return bfloat16_value(*(__bf16 *)p);
        case TENSOR_BOOL:
            return bool_value(*(uint8_t *)p != 0);
        case TENSOR_INT8:
            return int8_value(*(int8_t *)p);
        case TENSOR_INT16:
            return int16_value(*(int16_t *)p);
        case TENSOR_INT32:
            return int32_value(*(int32_t *)p);
        case TENSOR_INT64:
            return int64_value(*(int64_t *)p);
        case TENSOR_UINT8:
            return uint8_value(*(uint8_t *)p);
        case TENSOR_UINT16:
            return uint16_value(*(uint16_t *)p);
        case TENSOR_UINT32:
            return uint32_value(*(uint32_t *)p);
        case TENSOR_UINT64:
            return uint64_value(*(uint64_t *)p);
    }
    UNREACHABLE();
    return float64_value(0);
}

static int tensor_is(Object *ob) { return IS_TYPE(ob, &tensor_type); }

static void kl_tensor_free(TensorObject *t)
{
    ASSERT(tensor_is((Object *)t));
    if (!t->storage) return;

    storage_release(t->storage);
    t->storage = NULL;
}

static void tensor_mark(Object *obj)
{
    TensorObject *t = (TensorObject *)obj;
    gc_mark(t->storage);
    gc_mark(t->ext_dims);
}

Object *kl_new_tensor(int ndim, const int64_t *shape)
{
    return (Object *)tensor_alloc(ndim, shape, TENSOR_F32, "Tensor");
}

/*---------------------------------------------------------------------------+
 |  Attributes                                                               |
 +---------------------------------------------------------------------------*/

/* pub func shape() list[int] */
static TValue _tensor_shape(TValue *self, TValue *args, int nargs)
{
    TensorObject *t = SELF_AS(tensor_type);
    ASSERT(nargs == 0);
    if (!tensor_check(t, "Tensor.shape")) return error_value;

    Object *list = kl_new_list();
    for (int i = 0; i < t->ndim; ++i) {
        kl_list_append(list, int64_value(t->shape[i]));
    }
    return obj_value(list);
}

/* pub func ndim() int */
static TValue _tensor_ndim(TValue *self, TValue *args, int nargs)
{
    TensorObject *t = SELF_AS(tensor_type);
    ASSERT(nargs == 0);
    if (!tensor_check(t, "Tensor.ndim")) return error_value;

    return int64_value(t->ndim);
}

/* pub func numel() int */
static TValue _tensor_numel(TValue *self, TValue *args, int nargs)
{
    TensorObject *t = SELF_AS(tensor_type);
    ASSERT(nargs == 0);
    if (!tensor_check(t, "Tensor.numel")) return error_value;

    return int64_value(t->numel);
}

/* pub func stride() list[int] */
static TValue _tensor_stride(TValue *self, TValue *args, int nargs)
{
    TensorObject *t = SELF_AS(tensor_type);
    ASSERT(nargs == 0);
    if (!tensor_check(t, "Tensor.stride")) return error_value;

    Object *list = kl_new_list();
    for (int i = 0; i < t->ndim; ++i) {
        kl_list_append(list, int64_value(t->strides[i]));
    }
    return obj_value(list);
}

/* pub func is_contiguous() bool */
static TValue _tensor_is_contiguous(TValue *self, TValue *args, int nargs)
{
    TensorObject *t = SELF_AS(tensor_type);
    ASSERT(nargs == 0);
    if (!tensor_check(t, "Tensor.is_contiguous")) return error_value;

    /* a dimension of size 1 is walked once, its stride does not matter */
    int64_t acc = 1;
    for (int i = t->ndim - 1; i >= 0; --i) {
        if (t->shape[i] != 1 && t->strides[i] != acc) return bool_value(0);
        acc *= t->shape[i];
    }
    return bool_value(1);
}

/*---------------------------------------------------------------------------+
 |  Scalars and output                                                       |
 +---------------------------------------------------------------------------*/

/* pub func item() float64 */
static TValue _tensor_item(TValue *self, TValue *args, int nargs)
{
    TensorObject *t = SELF_AS(tensor_type);
    ASSERT(nargs == 0);

    if (!tensor_check(t, "Tensor.item")) return error_value;

    if (t->numel != 1) {
        raise_exc_fmt("Tensor.item: the tensor holds %ld elements, not 1", (long)t->numel);
        return error_value;
    }

    return tensor_get_value(t, 0);
}

/* pub func at(idx ...int) float64 */
static TValue _tensor_at(TValue *self, TValue *args, int nargs)
{
    TensorObject *t = SELF_AS(tensor_type);
    ASSERT(nargs == 1);

    if (!tensor_check(t, "Tensor.at")) return error_value;

    Object *ob = kl_arg_tuple(0);
    TValue *items = TUPLE_ITEMS(ob);
    int n = TUPLE_SIZE(ob);

    if (n != t->ndim) {
        raise_exc_fmt("Tensor.at: got %d indices for a tensor of %d dimensions", n, t->ndim);
        return error_value;
    }

    int64_t pos = 0;

    for (int i = 0; i < n; ++i) {
        int64_t idx = to_int64(items + i);

        /* a negative index counts from the end, as in a list */
        if (idx < 0) idx += t->shape[i];

        if (idx < 0 || idx >= t->shape[i]) {
            raise_exc_fmt("Tensor.at: index %ld is out of range for dim %d of size %ld",
                          (long)to_int64(items + i), i, (long)t->shape[i]);
            return error_value;
        }

        pos += idx * t->strides[i];
    }

    return tensor_get_value(t, pos);
}

/* pub func tolist() list[float64] */
static TValue _tensor_tolist(TValue *self, TValue *args, int nargs)
{
    TensorObject *t = SELF_AS(tensor_type);
    ASSERT(nargs == 0);

    if (!tensor_check(t, "Tensor.tolist")) return error_value;

    Object *list = kl_new_list();
    int64_t idx[TENSOR_MAX_NDIM] = { 0 };

    /* row-major order of the view, so a strided tensor reads the same as a dense one */
    for (int64_t n = 0; n < t->numel; ++n) {
        int64_t pos = 0;
        for (int i = 0; i < t->ndim; ++i) {
            pos += idx[i] * t->strides[i];
        }

        kl_list_append(list, tensor_get_value(t, pos));

        for (int i = t->ndim - 1; i >= 0; --i) {
            idx[i]++;
            if (idx[i] < t->shape[i]) break;
            idx[i] = 0;
        }
    }

    return obj_value(list);
}

/* pub func free() */
static TValue _tensor_free(TValue *self, TValue *args, int nargs)
{
    TensorObject *t = SELF_AS(tensor_type);
    ASSERT(nargs == 0);

    kl_tensor_free(t);
    return no_value;
}

static TValue _tensor_fmt(TValue *self, TValue *args, int nargs)
{
    return tensor_format(self, args, nargs);
}

static TValue _tensor_add(TValue *self, TValue *args, int nargs)
{
    return tensor_ops_binary(self, args, nargs, TENSOR_BIN_ADD, 0, "add");
}

static TValue _tensor_iadd(TValue *self, TValue *args, int nargs)
{
    return tensor_ops_binary(self, args, nargs, TENSOR_BIN_ADD, 1, "iadd");
}

static TValue _tensor_sub(TValue *self, TValue *args, int nargs)
{
    return tensor_ops_binary(self, args, nargs, TENSOR_BIN_SUB, 0, "sub");
}

static TValue _tensor_isub(TValue *self, TValue *args, int nargs)
{
    return tensor_ops_binary(self, args, nargs, TENSOR_BIN_SUB, 1, "isub");
}

static TValue _tensor_mul(TValue *self, TValue *args, int nargs)
{
    return tensor_ops_binary(self, args, nargs, TENSOR_BIN_MUL, 0, "mul");
}

static TValue _tensor_imul(TValue *self, TValue *args, int nargs)
{
    return tensor_ops_binary(self, args, nargs, TENSOR_BIN_MUL, 1, "imul");
}

static TValue _tensor_div(TValue *self, TValue *args, int nargs)
{
    return tensor_ops_binary(self, args, nargs, TENSOR_BIN_DIV, 0, "div");
}

static TValue _tensor_idiv(TValue *self, TValue *args, int nargs)
{
    return tensor_ops_binary(self, args, nargs, TENSOR_BIN_DIV, 1, "idiv");
}

static TValue _tensor_neg(TValue *self, TValue *args, int nargs)
{
    ASSERT(nargs == 0);
    return tensor_ops_unary(self, TENSOR_UN_NEG, "neg");
}

static TValue _tensor_exp(TValue *self, TValue *args, int nargs)
{
    ASSERT(nargs == 0);
    return tensor_ops_unary(self, TENSOR_UN_EXP, "exp");
}

static TValue _tensor_log(TValue *self, TValue *args, int nargs)
{
    ASSERT(nargs == 0);
    return tensor_ops_unary(self, TENSOR_UN_LOG, "log");
}

static TValue _tensor_sqrt(TValue *self, TValue *args, int nargs)
{
    ASSERT(nargs == 0);
    return tensor_ops_unary(self, TENSOR_UN_SQRT, "sqrt");
}

static TValue _tensor_abs(TValue *self, TValue *args, int nargs)
{
    ASSERT(nargs == 0);
    return tensor_ops_unary(self, TENSOR_UN_ABS, "abs");
}

static TValue _tensor_relu(TValue *self, TValue *args, int nargs)
{
    ASSERT(nargs == 0);
    return tensor_ops_unary(self, TENSOR_UN_RELU, "relu");
}

static TValue _tensor_sigmoid(TValue *self, TValue *args, int nargs)
{
    ASSERT(nargs == 0);
    return tensor_ops_unary(self, TENSOR_UN_SIGMOID, "sigmoid");
}

static TValue _tensor_tanh(TValue *self, TValue *args, int nargs)
{
    ASSERT(nargs == 0);
    return tensor_ops_unary(self, TENSOR_UN_TANH, "tanh");
}

static TValue _tensor_fill_(TValue *self, TValue *args, int nargs)
{
    ASSERT(nargs == 1);
    return tensor_ops_fill(self, kl_arg_float64(0), "fill_");
}

static TValue _tensor_zero_(TValue *self, TValue *args, int nargs)
{
    ASSERT(nargs == 0);
    return tensor_ops_fill(self, 0.0, "zero_");
}

static MethodDef _tensor_methods[] = {
    { "shape", _tensor_shape },
    { "ndim", _tensor_ndim },
    { "numel", _tensor_numel },
    { "stride", _tensor_stride },
    { "is_contiguous", _tensor_is_contiguous },
    { "item", _tensor_item },
    { "at", _tensor_at },
    { "tolist", _tensor_tolist },
    { "free", _tensor_free },
    { "fmt", _tensor_fmt },
    { "__add__", _tensor_add },
    { "__sub__", _tensor_sub },
    { "__mul__", _tensor_mul },
    { "__div__", _tensor_div },
    { "__iadd__", _tensor_iadd },
    { "__isub__", _tensor_isub },
    { "__imul__", _tensor_imul },
    { "__idiv__", _tensor_idiv },
    { "neg", _tensor_neg },
    { "exp", _tensor_exp },
    { "log", _tensor_log },
    { "sqrt", _tensor_sqrt },
    { "abs", _tensor_abs },
    { "relu", _tensor_relu },
    { "sigmoid", _tensor_sigmoid },
    { "tanh", _tensor_tanh },
    { "fill_", _tensor_fill_ },
    { "zero_", _tensor_zero_ },
    { NULL },
};

/* pub class Tensor[T] { ... }, the class of torch/tensor.kl binds here */
TypeObject tensor_type = {
    ._type = &type_type,
    .name = "Tensor",
    .flags = TP_FLAGS_CLASS,
    .objsize = sizeof(TensorObject),
    .methdefs = _tensor_methods,
    ._mark = tensor_mark,
};

#ifdef __cplusplus
}
#endif