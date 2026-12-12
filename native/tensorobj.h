/*
 * This file is part of the koala project with MIT License.
 * Copyright (c) zhuguangxiang <zhuguangxiang@gmail.com>.
 */

#ifndef _KOALA_TENSOR_OBJECT_H_
#define _KOALA_TENSOR_OBJECT_H_

#include "excobj.h"
#include "object.h"
#include "storage.h"

#ifdef __cplusplus
extern "C" {
#endif

/* at most 16 dimensions; the first 6 of them are stored inline */
enum {
    TENSOR_MAX_NDIM = 16,
    TENSOR_INLINE_DIMS = 6,
    TENSOR_ALIGN = 64,
};

/* element types (docs/koala_tensor.md §2.1). bool stores 0/1 in a uint8_t;
 * float16/bfloat16 use the compiler's native _Float16 / __bf16. */
typedef enum _TensorDType {
    TENSOR_F32,
    TENSOR_F64,
    TENSOR_F16,
    TENSOR_BF16,
    TENSOR_BOOL,
    TENSOR_INT8,
    TENSOR_INT16,
    TENSOR_INT32,
    TENSOR_INT64,
    TENSOR_UINT8,
    TENSOR_UINT16,
    TENSOR_UINT32,
    TENSOR_UINT64,
    TENSOR_NUM_DTYPES,
} TensorDType;

/* element category, for output formatting */
enum {
    TENSOR_KIND_FLOAT,
    TENSOR_KIND_INT,
    TENSOR_KIND_BOOL,
};

typedef struct _TensorObject {
    OBJECT_HEAD
    /* NULL once free() released it */
    Storage *storage;
    /* sizes and strides, in elements; they point into dims or ext_dims */
    int64_t *shape;
    int64_t *strides;
    /* index of the first element in the storage, in elements */
    int64_t offset;
    int64_t numel;
    int32_t ndim;
    TensorDType dtype;
    /* the first 6 dimensions: the sizes, then the strides */
    int64_t dims[2 * TENSOR_INLINE_DIMS];
    /* all dimensions when ndim > 6, NULL otherwise */
    int64_t *ext_dims;
} TensorObject;

extern TypeObject tensor_type;

/* A contiguous, zeroed float32 tensor of the given shape (the default dtype). */
Object *kl_new_tensor(int ndim, const int64_t *shape);

/* every entry point starts here: a freed tensor must not be read */
static inline int tensor_check(TensorObject *t, const char *who)
{
    if (t->storage) return 1;
    raise_exc_fmt("%s: the tensor was freed", who);
    return 0;
}

#ifdef __cplusplus
}
#endif

#endif /* _KOALA_TENSOR_OBJECT_H_ */