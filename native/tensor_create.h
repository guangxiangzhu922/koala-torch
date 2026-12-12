/*
 * This file is part of the koala project with MIT License.
 * Copyright (c) zhuguangxiang <zhuguangxiang@gmail.com>.
 */

#ifndef _KOALA_TENSOR_CREATE_H_
#define _KOALA_TENSOR_CREATE_H_

#include "tensorobj.h"

#ifdef __cplusplus
extern "C" {
#endif

int tensor_shape_numel(int ndim, const int64_t *shape, TensorDType dtype, int64_t *numel,
                       const char *who);
TensorObject *tensor_alloc(int ndim, const int64_t *shape, TensorDType dtype, const char *who);
TensorObject *tensor_alloc_on(int ndim, const int64_t *shape, TensorDType dtype, Device dev,
                              const char *who);
int tensor_shape_arg(TValue *args, int nargs, int index, int64_t *shape, int *ndim,
                     const char *who);
void tensor_set_f64(TensorObject *t, int64_t pos, double v);
void tensor_put_f64(void *p, TensorDType dtype, double v);

#ifdef __cplusplus
}
#endif

#endif /* _KOALA_TENSOR_CREATE_H_ */
