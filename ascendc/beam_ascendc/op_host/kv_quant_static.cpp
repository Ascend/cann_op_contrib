// KvQuantStatic host：OpDef + tiling（静态 per-channel scale 的 KV int8 量化散射，
// AIV_ONLY；支持单层 2D 与多层 3D 批量两种输入形态）。
#include "../op_kernel/kv_quant_static_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

#include <cstdlib>

namespace optiling {

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    KvQuantStaticTilingData *tiling = context->GetTilingData<KvQuantStaticTilingData>();
    const gert::Shape &kShape = context->GetInputShape(0)->GetStorageShape();
    int64_t layers = 1;
    int64_t cap = 0;
    if (kShape.GetDimNum() >= 3) {
        layers = kShape.GetDim(0);
        cap = kShape.GetDim(1);
    } else {
        cap = kShape.GetDim(0);
    }
    const int64_t rows = context->GetInputShape(2)->GetStorageShape().GetDim(0);
    const gert::Shape &cShape = context->GetInputShape(3)->GetStorageShape();
    const int64_t cacheSlots =
        (cShape.GetDimNum() >= 3) ? cShape.GetDim(1) : cShape.GetDim(0);
    const gert::Shape &invShape = context->GetInputShape(5)->GetStorageShape();
    const int64_t invStride =
        (invShape.GetDimNum() >= 2) ? invShape.GetDim(1) : 0;

    tiling->layers = static_cast<uint32_t>(layers);
    tiling->cap = static_cast<uint32_t>(cap);
    tiling->rows = static_cast<uint32_t>(rows);
    tiling->cacheSlots = static_cast<uint32_t>(cacheSlots);
    tiling->invStride = static_cast<uint32_t>(invStride);
    const auto slotsDt = context->GetInputDesc(2)->GetDataType();
    tiling->slotI64 = (slotsDt == ge::DT_INT64) ? 1u : 0u;

    // 平台查询只做一次（每次调用重新构造 PlatformAscendC 约几十 us host 开销）
    static uint32_t cachedAiv = 0;
    if (cachedAiv == 0) {
        auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
        const uint32_t aiv = platform.GetCoreNumAiv();
        cachedAiv = (aiv > 0) ? aiv : 40u;
    }
    const int64_t total = layers * rows;
    uint32_t blocks = cachedAiv;
    // decode 行数较少时少开核：避免 40 个核各自重复搬 inv 副本与任务启动开销；
    // 实测（profiler 单算子）rows<=512 用 16 核、rows<=2048 用 20 核、大 batch 用满。
    // KVQ_BLOCKS 仅用于调参实验。
    if (const char *kb = std::getenv("KVQ_BLOCKS")) {
        const int32_t v = std::atoi(kb);
        if (v > 0) {
            blocks = (static_cast<uint32_t>(v) < cachedAiv)
                         ? static_cast<uint32_t>(v)
                         : cachedAiv;
        }
    } else if (total <= 512) {
        if (blocks > 16u) {
            blocks = 16u;
        }
    } else if (total <= 2048) {
        if (blocks > 20u) {
            blocks = 20u;
        }
    }
    if (total < static_cast<int64_t>(blocks)) {
        blocks = (total > 0) ? static_cast<uint32_t>(total) : 1u;
    }
    context->SetBlockDim(blocks);
    size_t *workspace = context->GetWorkspaceSizes(1);
    workspace[0] = 0;   // 纯向量算子，不需要 workspace
    return ge::GRAPH_SUCCESS;
}

}  // namespace optiling

namespace ge {

static ge::graphStatus InferShape(gert::InferShapeContext *context)
{
    gert::Shape *out = context->GetOutputShape(0);
    out->SetDimNum(1);
    out->SetDim(0, 1);
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, ge::DT_INT8);
    return GRAPH_SUCCESS;
}

}  // namespace ge

namespace ops {

class KvQuantStatic : public OpDef {
public:
    explicit KvQuantStatic(const char *name) : OpDef(name)
    {
        // 单层 [rows, KVH*D] 或多层 [layers, cap, KVH*D]
        this->Input("k_tmp").ParamType(REQUIRED).DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("v_tmp").ParamType(REQUIRED).DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        // 写入槽位（int64；decode 图为 int32 时由 Python 侧一次性转成静态 int64 缓冲）
        this->Input("slots").ParamType(REQUIRED).DataType({ge::DT_INT64})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        // int8 KV cache（按 slot 就地写入；aclnn 不限制输入 GM 被写）
        this->Input("k_cache").ParamType(REQUIRED).DataType({ge::DT_INT8})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("v_cache").ParamType(REQUIRED).DataType({ge::DT_INT8})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        // 静态 scale 倒数 [KVH*D] 或 [layers, KVH*D] fp32
        this->Input("k_inv").ParamType(REQUIRED).DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("v_inv").ParamType(REQUIRED).DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("dummy").ParamType(REQUIRED).DataType({ge::DT_INT8})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");
    }
};

OP_ADD(KvQuantStatic);
}  // namespace ops
