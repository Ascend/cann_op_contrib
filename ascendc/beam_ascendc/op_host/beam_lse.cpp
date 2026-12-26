// BeamLse host：OpDef + tiling（逐行完整词表 LSE）。
#include "../op_kernel/beam_lse_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"

#include <cstdint>
#include <cstring>

constexpr int32_t kLseCols = 8;
constexpr int32_t kChunk = 8192;
constexpr int32_t kBlocks = 40;   // 纯向量：用满 40 个 AIV

namespace optiling {

static BeamLseTilingData g_cache;
static int64_t g_rows = -1, g_vocab = -1, g_bf16 = -1;

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    BeamLseTilingData *tiling = context->GetTilingData<BeamLseTilingData>();
    const gert::StorageShape *xShape = context->GetInputShape(0);
    const int64_t rows = xShape->GetStorageShape().GetDim(0);
    const int64_t vocab = xShape->GetStorageShape().GetDim(1);
    const int64_t isBf16 =
        (context->GetInputDesc(0)->GetDataType() == ge::DT_BF16) ? 1 : 0;

    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    const uint32_t aiv = platform.GetCoreNumAiv();
    const uint32_t blocks = aiv > 0 ? aiv : static_cast<uint32_t>(kBlocks);
    if (rows == g_rows && vocab == g_vocab && isBf16 == g_bf16) {
        std::memcpy(tiling, &g_cache, sizeof(*tiling));
        context->SetBlockDim(blocks);
        context->GetWorkspaceSizes(1)[0] = 0;
        return ge::GRAPH_SUCCESS;
    }
    tiling->rows = static_cast<uint32_t>(rows);
    tiling->vocab = static_cast<uint32_t>(vocab);
    tiling->blocks = blocks;
    tiling->isBf16 = static_cast<uint32_t>(isBf16);
    context->SetBlockDim(blocks);
    context->GetWorkspaceSizes(1)[0] = 0;
    std::memcpy(&g_cache, tiling, sizeof(*tiling));
    g_rows = rows;
    g_vocab = vocab;
    g_bf16 = isBf16;
    return ge::GRAPH_SUCCESS;
}

}  // namespace optiling

namespace ge {

static ge::graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *x = context->GetInputShape(0);
    gert::Shape *o0 = context->GetOutputShape(0);
    o0->SetDimNum(2);
    o0->SetDim(0, x->GetDim(0));
    o0->SetDim(1, kLseCols);
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, ge::DT_FLOAT);
    return GRAPH_SUCCESS;
}

}  // namespace ge

namespace ops {

class BeamLse : public OpDef {
public:
    explicit BeamLse(const char *name) : OpDef(name)
    {
        // 两个 dtype 变体（fp32 / bf16 输入），输出恒为 fp32
        this->Input("logits").ParamType(REQUIRED).DataType({ge::DT_FLOAT, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("lse").ParamType(REQUIRED).DataType({ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");
    }
};

OP_ADD(BeamLse);
}  // namespace ops
