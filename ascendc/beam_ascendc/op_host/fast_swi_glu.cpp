#include <cstdlib>
// FastSwiGlu host：OpDef + tiling（[rows,6144] bf16 -> [rows,3072] bf16）。
#include "../op_kernel/fast_swi_glu_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"
#include "tiling/platform/platform_ascendc.h"

#include <cstdint>
#include <cstring>

namespace optiling {

static FastSwiGluTilingData g_cache;
static int64_t g_rows = -1;
static uint32_t g_blocks = 0;

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    FastSwiGluTilingData *tiling = context->GetTilingData<FastSwiGluTilingData>();
    const gert::StorageShape *xShape = context->GetInputShape(0);
    const int64_t rows = xShape->GetStorageShape().GetDim(0);
    const int64_t cols = xShape->GetStorageShape().GetDim(1);
    if (cols != 6144) {
        return ge::GRAPH_FAILED;
    }
    if (g_blocks == 0) {
        auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
        const uint32_t aiv = platform.GetCoreNumAiv();
        g_blocks = (aiv > 0) ? aiv : 40u;
        if (const char* eb = std::getenv("FAST_OP_BLOCKS")) {
            int v = std::atoi(eb);
            if (v > 0) g_blocks = static_cast<uint32_t>(v);
        }
    }
    if (rows == g_rows && g_blocks == g_cache.blocks) {
        std::memcpy(tiling, &g_cache, sizeof(*tiling));
        context->SetBlockDim(g_blocks);
        context->GetWorkspaceSizes(1)[0] = 0;
        return ge::GRAPH_SUCCESS;
    }
    tiling->rows = static_cast<uint32_t>(rows);
    tiling->blocks = g_blocks;
    context->SetBlockDim(g_blocks);
    context->GetWorkspaceSizes(1)[0] = 0;
    std::memcpy(&g_cache, tiling, sizeof(*tiling));
    g_rows = rows;
    return ge::GRAPH_SUCCESS;
}

}  // namespace optiling

namespace ge {

static ge::graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *x = context->GetInputShape(0);
    gert::Shape *o = context->GetOutputShape(0);
    o->SetDimNum(2);
    o->SetDim(0, x->GetDim(0));
    o->SetDim(1, x->GetDim(1) / 2);
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, ge::DT_BF16);
    return GRAPH_SUCCESS;
}

}  // namespace ge

namespace ops {

class FastSwiGlu : public OpDef {
public:
    explicit FastSwiGlu(const char *name) : OpDef(name)
    {
        this->Input("gu").ParamType(REQUIRED).DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("out").ParamType(REQUIRED).DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");
    }
};

OP_ADD(FastSwiGlu);
}  // namespace ops
