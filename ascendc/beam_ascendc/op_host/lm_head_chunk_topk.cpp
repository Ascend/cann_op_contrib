// LmHeadChunkTopk host：OpDef + tiling（lm_head 分块流式 LSE + top-k）。
#include "../op_kernel/lm_head_chunk_topk_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"
#include "tiling/platform/platform_ascendc.h"

#include <cstdint>
#include <cstring>

constexpr int32_t kMaxK = 8;
constexpr int32_t kBlocks = 20;

namespace optiling {

static LmHeadChunkTopkTilingData g_cache;
static int64_t g_rows = -1, g_chunk = -1, g_vocabOff = -1, g_flags = -1;

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    LmHeadChunkTopkTilingData *tiling = context->GetTilingData<LmHeadChunkTopkTilingData>();
    const gert::StorageShape *xShape = context->GetInputShape(0);
    const gert::StorageShape *metaShape = context->GetInputShape(2);
    const int64_t rows = xShape->GetStorageShape().GetDim(0);
    const int64_t chunk = xShape->GetStorageShape().GetDim(1);
    const int64_t vocabOff = metaShape->GetStorageShape().GetDim(0) - 1;
    const int64_t flagRaw = metaShape->GetStorageShape().GetDim(1) - 1;
    // 编码：高位移入 k（flagRaw>=4 时 k=flagRaw>>2），低位 isFirst/isLast
    const int64_t kOut = (flagRaw >= 4) ? (flagRaw >> 2) : kMaxK;
    const int64_t flagCode = flagRaw & 3;

    static uint32_t cachedAiv = 0;
    if (cachedAiv == 0) {
        auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
        const uint32_t aiv = platform.GetCoreNumAiv();
        cachedAiv = (aiv > 0) ? aiv : static_cast<uint32_t>(kBlocks);
    }
    const uint32_t blocks = cachedAiv;
    if (rows == g_rows && chunk == g_chunk && vocabOff == g_vocabOff &&
        flagRaw == g_flags) {
        std::memcpy(tiling, &g_cache, sizeof(*tiling));
        context->SetBlockDim(blocks);
        context->GetWorkspaceSizes(1)[0] = 0;
        return ge::GRAPH_SUCCESS;
    }
    tiling->rows = static_cast<uint32_t>(rows);
    tiling->chunk = static_cast<uint32_t>(chunk);
    tiling->vocabOff = static_cast<uint32_t>(vocabOff);
    tiling->k = static_cast<uint32_t>(kOut);
    tiling->isFirst = (flagCode & 2) ? 1u : 0u;
    tiling->isLast = (flagCode & 1) ? 1u : 0u;
    tiling->blocks = blocks;
    context->SetBlockDim(blocks);
    context->GetWorkspaceSizes(1)[0] = 0;
    std::memcpy(&g_cache, tiling, sizeof(*tiling));
    g_rows = rows;
    g_chunk = chunk;
    g_vocabOff = vocabOff;
    g_flags = flagRaw;
    return ge::GRAPH_SUCCESS;
}

}  // namespace optiling

namespace ge {

static ge::graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *x = context->GetInputShape(0);
    for (int32_t i = 0; i < 2; ++i) {
        gert::Shape *o = context->GetOutputShape(i);
        o->SetDimNum(2);
        o->SetDim(0, x->GetDim(0));
        o->SetDim(1, kMaxK);
    }
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, ge::DT_FLOAT);
    context->SetOutputDataType(1, ge::DT_INT32);
    return GRAPH_SUCCESS;
}

}  // namespace ge

namespace ops {

class LmHeadChunkTopk : public OpDef {
public:
    explicit LmHeadChunkTopk(const char *name) : OpDef(name)
    {
        this->Input("logits")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        // 跨块状态 [rows, 24] int32：[0..7] top val(fp32 bits) [8..15] top idx
        // [16] sum(exp) (fp32 bits)
        this->Input("state")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        // 形状编码标量参数：dim0-1=vocabOff，dim1-1=flagCode(isFirst=bit1,isLast=bit0)
        this->Input("meta")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT8})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("out_lp")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("out_idx")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");
    }
};

OP_ADD(LmHeadChunkTopk);
}  // namespace ops
