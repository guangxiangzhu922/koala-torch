/*
 * This file is part of the koala project with MIT License.
 * Copyright (c) zhuguangxiang <zhuguangxiang@gmail.com>.
 */

#ifndef _KOALA_TENSOR_DTYPE_H_
#define _KOALA_TENSOR_DTYPE_H_

#include "tensorobj.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct _TensorDTypeInfo {
    const char *name;
    int size;
    int kind;
} TensorDTypeInfo;

extern const TensorDTypeInfo tensor_dtypes[TENSOR_NUM_DTYPES];

#ifdef __cplusplus
}
#endif

#endif /* _KOALA_TENSOR_DTYPE_H_ */
