// BeamLseTopk host：OpDef + tiling（逐行 LSE + top-8）。
#include "../op_kernel/beam_lse_topk_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"
#include "tiling/platform/platform_ascendc.h"

#include <cstdint>
#include <cstdlib>
#include <cstring>

constexpr int32_t kMaxK = 8;
constexpr int32_t kBlocks = 20;

namespace optiling {

static BeamLseTopkTilingData g_cache;
static int64_t g_rows = -1, g_vocab = -1, g_bf16 = -1;

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    BeamLseTopkTilingData *tiling = context->GetTilingData<BeamLseTopkTilingData>();
    const gert::StorageShape *xShape = context->GetInputShape(0);
    const int64_t rows = xShape->GetStorageShape().GetDim(0);
    const int64_t vocab = xShape->GetStorageShape().GetDim(1);
    const int64_t isBf16 =
        (context->GetInputDesc(0)->GetDataType() == ge::DT_BF16) ? 1 : 0;

    // 平台查询只做一次（每次构造 PlatformAscendC 约几十 us；decode 每步都调用）。
    static uint32_t cachedAiv = 0;
    if (cachedAiv == 0) {
        auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
        const uint32_t aiv = platform.GetCoreNumAiv();
        cachedAiv = (aiv > 0) ? aiv : static_cast<uint32_t>(kBlocks);
    }
    const uint32_t blocks = cachedAiv;
    if (rows == g_rows && vocab == g_vocab && isBf16 == g_bf16) {
        std::memcpy(tiling, &g_cache, sizeof(*tiling));
        context->SetBlockDim(blocks);
        context->GetWorkspaceSizes(1)[0] = 0;
        return ge::GRAPH_SUCCESS;
    }
    tiling->rows = static_cast<uint32_t>(rows);
    tiling->vocab = static_cast<uint32_t>(vocab);
    tiling->k = kMaxK;
    tiling->blocks = blocks;
    tiling->isBf16 = static_cast<uint32_t>(isBf16);
    tiling->skip1b =
        (std::getenv("BEAM_LSE_SKIP1B") != nullptr && std::getenv("BEAM_LSE_SKIP1B")[0] == '1')
            ? 1u
            : 0u;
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
    for (int32_t i = 0; i < 3; ++i) {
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
    context->SetOutputDataType(2, ge::DT_FLOAT);
    return GRAPH_SUCCESS;
}

}  // namespace ge

namespace ops {

class BeamLseTopk : public OpDef {
public:
    explicit BeamLseTopk(const char *name) : OpDef(name)
    {
        this->Input("logits").ParamType(REQUIRED).DataType({ge::DT_FLOAT, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("lp").ParamType(REQUIRED).DataType({ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
        this->Output("idx").ParamType(REQUIRED).DataType({ge::DT_INT32, ge::DT_INT32})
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

OP_ADD(BeamLseTopk);
}  // namespace ops
