// GrpAttnAsm host：OpDef + tiling（纯向量拼装 O → out）。
#include "../op_kernel/grp_attn_pv_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"

// 纯向量算子：开满 40 个 AIV（910B3 是 20 AIC / 40 AIV）
constexpr int32_t kBlocks = 40;

namespace optiling {

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    GrpAttnAsmTilingData *tiling = context->GetTilingData<GrpAttnAsmTilingData>();
    const gert::StorageShape *grpShape = context->GetInputShape(1);
    const gert::StorageShape *gqShape = context->GetInputShape(3);
    const int64_t grp_elems = grpShape->GetStorageShape().GetDim(0);
    const int64_t groups = grp_elems / 4;
    int64_t gq = gqShape->GetStorageShape().GetDim(1);
    if (gq < 1) {
        gq = 1;
    }
    const int64_t chunkQ = (gq == 1) ? 1 : ((gq > 4) ? 4 : gq);
    const int64_t chunks = (gq == 1) ? 1 : ((gq + chunkQ - 1) / chunkQ);
    const int64_t mChunk = (gq == 1) ? 16 : (chunkQ * 8);
    tiling->groups = static_cast<uint32_t>(groups);
    tiling->gq = static_cast<uint32_t>(gq);
    tiling->chunks = static_cast<uint32_t>(chunks);
    tiling->chunkQ = static_cast<uint32_t>(chunkQ);
    tiling->mChunk = static_cast<uint32_t>(mChunk);
    tiling->bs = static_cast<uint32_t>(groups * 4 * gq);
    // 纯向量算子：按平台实际 AIV 核数开块（910B3 是 40），拿不到就退回 20
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    const uint32_t aiv = platform.GetCoreNumAiv();
    context->SetBlockDim(aiv > 0 ? aiv : static_cast<uint32_t>(kBlocks));
    size_t *workspace = context->GetWorkspaceSizes(1);
    workspace[0] = 0;   // 纯向量算子，不需要 workspace
    return ge::GRAPH_SUCCESS;
}

}  // namespace optiling

namespace ge {

static ge::graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *grp = context->GetInputShape(1);
    const gert::Shape *gqMeta = context->GetInputShape(3);
    const int64_t gq = gqMeta->GetDim(1);
    gert::Shape *out = context->GetOutputShape(0);
    out->SetDimNum(2);
    out->SetDim(0, grp->GetDim(0) * gq + 1);
    out->SetDim(1, 16 * 128);
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, ge::DT_BF16);
    return GRAPH_SUCCESS;
}

}  // namespace ge

namespace ops {

class GrpAttnAsm : public OpDef {
public:
    explicit GrpAttnAsm(const char *name) : OpDef(name)
    {
        // O 由 GrpAttnPv 以 fp16 落地，ASM 转 bf16 并拼装
        this->Input("o").ParamType(REQUIRED).DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("grp").ParamType(REQUIRED).DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        // per-channel V 反量化 scale（[KVH][kRows=8][D] fp32，按行复制便于逐元素乘）
        this->Input("v_scale").ParamType(REQUIRED).DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        // 形状 [1, gq]：向 InferShape/Tiling 传递每 beam query 数（gq=1 decode）
        this->Input("gq_meta").ParamType(REQUIRED).DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("out").ParamType(REQUIRED).DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");
    }
};

OP_ADD(GrpAttnAsm);
}  // namespace ops
