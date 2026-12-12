/*
 * This file is part of the koala project with MIT License.
 * Copyright (c) zhuguangxiang <zhuguangxiang@gmail.com>.
 */

#ifndef _KOALA_TENSOR_OPS_H_
#define _KOALA_TENSOR_OPS_H_

#include "tensor_dispatch.h"

#ifdef __cplusplus
extern "C" {
#endif

TValue tensor_ops_binary(TValue *self, TValue *args, int nargs, TensorBinaryOp op, int inplace,
                         const char *who);
TValue tensor_ops_unary(TValue *self, TensorUnaryOp op, const char *who);
TValue tensor_ops_fill(TValue *self, double value, const char *who);

#ifdef __cplusplus
}
#endif

#endif /* _KOALA_TENSOR_OPS_H_ */
