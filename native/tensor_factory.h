/*
 * This file is part of the koala project with MIT License.
 * Copyright (c) zhuguangxiang <zhuguangxiang@gmail.com>.
 */

#ifndef _KOALA_TENSOR_FACTORY_H_
#define _KOALA_TENSOR_FACTORY_H_

#include "object.h"

#ifdef __cplusplus
extern "C" {
#endif

void tensor_reg_factories(NativeLib *lib);

#ifdef __cplusplus
}
#endif

#endif /* _KOALA_TENSOR_FACTORY_H_ */
