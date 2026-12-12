/*
 * This file is part of the koala project with MIT License.
 * Copyright (c) zhuguangxiang <zhuguangxiang@gmail.com>.
 */

#include "tensor_dtype.h"

#ifdef __cplusplus
extern "C" {
#endif

const TensorDTypeInfo tensor_dtypes[TENSOR_NUM_DTYPES] = {
    [TENSOR_F32] = { "f32", (int)sizeof(float), TENSOR_KIND_FLOAT },
    [TENSOR_F64] = { "f64", (int)sizeof(double), TENSOR_KIND_FLOAT },
    [TENSOR_F16] = { "f16", (int)sizeof(_Float16), TENSOR_KIND_FLOAT },
    [TENSOR_BF16] = { "bf16", (int)sizeof(__bf16), TENSOR_KIND_FLOAT },
    [TENSOR_BOOL] = { "bool", (int)sizeof(uint8_t), TENSOR_KIND_BOOL },
    [TENSOR_INT8] = { "i8", (int)sizeof(int8_t), TENSOR_KIND_INT },
    [TENSOR_INT16] = { "i16", (int)sizeof(int16_t), TENSOR_KIND_INT },
    [TENSOR_INT32] = { "i32", (int)sizeof(int32_t), TENSOR_KIND_INT },
    [TENSOR_INT64] = { "i64", (int)sizeof(int64_t), TENSOR_KIND_INT },
    [TENSOR_UINT8] = { "u8", (int)sizeof(uint8_t), TENSOR_KIND_INT },
    [TENSOR_UINT16] = { "u16", (int)sizeof(uint16_t), TENSOR_KIND_INT },
    [TENSOR_UINT32] = { "u32", (int)sizeof(uint32_t), TENSOR_KIND_INT },
    [TENSOR_UINT64] = { "u64", (int)sizeof(uint64_t), TENSOR_KIND_INT },
};

#ifdef __cplusplus
}
#endif
