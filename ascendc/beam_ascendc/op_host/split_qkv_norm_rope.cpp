// SplitQkvNormRope host：OpDef + tiling（QKV split + Q/K RMSNorm + RoPE + V 直写）。
#include "../op_kernel/split_qkv_norm_rope_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

constexpr int32_t kBlocks = 40;

namespace optiling {

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    SplitQkvNormRopeTilingData *tiling = context->GetTilingData<SplitQkvNormRopeTilingData>();
    const gert::StorageShape *qkvShape = context->GetInputShape(0);
    const int64_t rows = qkvShape->GetStorageShape().GetDim(0);
    tiling->rows = static_cast<uint32_t>(rows);
    // 平台查询只做一次（每次构造 PlatformAscendC 约几十 us；prefill 每层都调用）。
    static uint32_t cachedAiv = 0;
    if (cachedAiv == 0) {
        auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
        const uint32_t aiv = platform.GetCoreNumAiv();
        cachedAiv = (aiv > 0) ? aiv : static_cast<uint32_t>(kBlocks);
    }
    const uint32_t blocks = cachedAiv;
    tiling->blocks = blocks;
    context->SetBlockDim(blocks);
    size_t *workspace = context->GetWorkspaceSizes(1);
    workspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}

}  // namespace optiling

namespace ge {

static ge::graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *qkv = context->GetInputShape(0);
    const int64_t rows = qkv->GetDim(0);
    gert::Shape *qOut = context->GetOutputShape(0);
    gert::Shape *kOut = context->GetOutputShape(1);
    gert::Shape *vOut = context->GetOutputShape(2);
    qOut->SetDimNum(2);
    qOut->SetDim(0, rows);
    qOut->SetDim(1, 16 * 128);
    kOut->SetDimNum(2);
    kOut->SetDim(0, rows);
    kOut->SetDim(1, 8 * 128);
    vOut->SetDimNum(2);
    vOut->SetDim(0, rows);
    vOut->SetDim(1, 8 * 128);
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, ge::DT_BF16);
    context->SetOutputDataType(1, ge::DT_BF16);
    context->SetOutputDataType(2, ge::DT_BF16);
    return GRAPH_SUCCESS;
}

}  // namespace ge

namespace ops {

class SplitQkvNormRope : public OpDef {
public:
    explicit SplitQkvNormRope(const char *name) : OpDef(name)
    {
        this->Input("qkv").ParamType(REQUIRED).DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("sin").ParamType(REQUIRED).DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("cos").ParamType(REQUIRED).DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("q_weight").ParamType(REQUIRED).DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("k_weight").ParamType(REQUIRED).DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("q_out").ParamType(REQUIRED).DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("k_out").ParamType(REQUIRED).DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("v_out").ParamType(REQUIRED).DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");
    }
};

OP_ADD(SplitQkvNormRope);
}  // namespace ops
