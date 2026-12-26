/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file quant_lightning_indexer_vector.h
 * \brief
 */
#ifndef SHORT_quant_lightning_indexer_VECTOR_H
#define SHORT_quant_lightning_indexer_VECTOR_H

#include "kernel_operator.h"
#include "quant_lightning_indexer_vector.h"

namespace QLIShortServiceVec {
#define QLI_VECTOR_PACKED_INDICES
#include "../quant_lightning_indexer_vector_primitives.h"
#undef QLI_VECTOR_PACKED_INDICES

} // namespace QLIShortServiceVec
#endif // quant_lightning_indexer_VECTOR_H
