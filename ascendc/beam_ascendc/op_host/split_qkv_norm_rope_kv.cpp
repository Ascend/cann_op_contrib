// SplitQkvNormRopeKv host：decode 融合算子（QKV split + Q/K Norm + RoPE +
// K/V int8 静态量化直写 cache）。
#include "../op_kernel/split_qkv_norm_rope_kv_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

constexpr int32_t kBlocks = 40;

namespace optiling {

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    SplitQkvNormRopeKvTilingData *tiling =
        context->GetTilingData<SplitQkvNormRopeKvTilingData>();
    const gert::StorageShape *qkvShape = context->GetInputShape(0);
    const int64_t rows = qkvShape->GetStorageShape().GetDim(0);
    tiling->rows = static_cast<uint32_t>(rows);
    static uint32_t cachedAiv = 0;
    if (cachedAiv == 0) {
        auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
        const uint32_t aiv = platform.GetCoreNumAiv();
        cachedAiv = (aiv > 0) ? aiv : static_cast<uint32_t>(kBlocks);
    }
    tiling->blocks = cachedAiv;
    context->SetBlockDim(cachedAiv);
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
    qOut->SetDimNum(2);
    qOut->SetDim(0, rows);
    qOut->SetDim(1, 16 * 128);
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, ge::DT_BF16);
    return GRAPH_SUCCESS;
}

}  // namespace ge

namespace ops {

class SplitQkvNormRopeKv : public OpDef {
public:
    explicit SplitQkvNormRopeKv(const char *name) : OpDef(name)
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
        this->Input("k_cache").ParamType(REQUIRED).DataType({ge::DT_INT8})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("v_cache").ParamType(REQUIRED).DataType({ge::DT_INT8})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("slots").ParamType(REQUIRED).DataType({ge::DT_INT64})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("k_inv").ParamType(REQUIRED).DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("v_inv").ParamType(REQUIRED).DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("q_out").ParamType(REQUIRED).DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");
    }
};

OP_ADD(SplitQkvNormRopeKv);
}  // namespace ops
