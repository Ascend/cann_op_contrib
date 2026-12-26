// BeamGrpTile host：OpDef + tiling。
#include "../op_kernel/beam_grp_tile_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"

#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace optiling {

static BeamGrpTileTilingData g_cache;
static int64_t g_ng = -1, g_rows = -1, g_stride = -1, g_bls = -1, g_bp = -1, g_sm = -1;
static int64_t g_gq = -1, g_lens_rows = -1;

static int64_t EnvInt(const char *name, int64_t def)
{
    const char *v = std::getenv(name);
    if (v == nullptr || *v == '\0') {
        return def;
    }
    return std::atoll(v);
}

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    BeamGrpTileTilingData *tiling = context->GetTilingData<BeamGrpTileTilingData>();
    const gert::StorageShape *rttShape = context->GetInputShape(0);
    const gert::StorageShape *rpShape = context->GetInputShape(1);
    const gert::StorageShape *lensShape = context->GetInputShape(2);
    const gert::StorageShape *grpShape = context->GetInputShape(3);
    const gert::StorageShape *plenShape = context->GetInputShape(4);
    const gert::StorageShape *refShape = context->GetInputShape(5);
    const int64_t rows = rpShape->GetStorageShape().GetDim(0);
    const int64_t n_groups = plenShape->GetStorageShape().GetDim(0);
    const int64_t stride = rttShape->GetStorageShape().GetDim(1);
    const int64_t bls = refShape->GetStorageShape().GetDim(1);
    const int64_t grp_elems = grpShape->GetStorageShape().GetDim(0);
    const int64_t lens_rows = lensShape->GetStorageShape().GetDim(0);
    const int64_t bw = (n_groups > 0) ? (grp_elems / n_groups) : 4;
    int64_t gq = (grp_elems > 0) ? (lens_rows / grp_elems) : 1;
    if (gq < 1) {
        gq = 1;
    }
    const int64_t bp = EnvInt("SGLANG_BEAM_GRP_BP", 128);
    const int64_t sm = EnvInt("SGLANG_BEAM_GRP_SM", 24);

    if (n_groups == g_ng && rows == g_rows && stride == g_stride && bls == g_bls &&
        bp == g_bp && sm == g_sm && gq == g_gq && lens_rows == g_lens_rows) {
        std::memcpy(tiling, &g_cache, sizeof(*tiling));
        context->SetBlockDim(g_cache.blocks);
        context->GetWorkspaceSizes(1)[0] = 0;
        return ge::GRAPH_SUCCESS;
    }
    uint32_t blocks = (n_groups > 0 && n_groups < 40) ? static_cast<uint32_t>(n_groups) : 40;
    if (blocks < 1) {
        blocks = 1;
    }
    tiling->n_groups = static_cast<uint32_t>(n_groups);
    tiling->rows = static_cast<uint32_t>(rows);
    tiling->bw = static_cast<uint32_t>(bw);
    tiling->bp = static_cast<uint32_t>(bp);
    tiling->sm = static_cast<uint32_t>(sm);
    tiling->bls = static_cast<uint32_t>(bls);
    tiling->stride = static_cast<uint32_t>(stride);
    tiling->blocks = blocks;
    tiling->gq = static_cast<uint32_t>(gq);
    tiling->lensRows = static_cast<uint32_t>(lens_rows);
    context->SetBlockDim(blocks);
    context->GetWorkspaceSizes(1)[0] = 0;
    std::memcpy(&g_cache, tiling, sizeof(*tiling));
    g_ng = n_groups;
    g_rows = rows;
    g_stride = stride;
    g_bls = bls;
    g_bp = bp;
    g_sm = sm;
    g_gq = gq;
    g_lens_rows = lens_rows;
    return ge::GRAPH_SUCCESS;
}

}  // namespace optiling

namespace ge {

static ge::graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *ref = context->GetInputShape(5);
    gert::Shape *o = context->GetOutputShape(0);
    o->SetDimNum(2);
    o->SetDim(0, ref->GetDim(0));
    o->SetDim(1, ref->GetDim(1));
    // mask 输出 [G, bw*gq*2, bls]（与 GrpAttnPv 的 [kRows][bls] mask 布局一致）
    const gert::Shape *lens = context->GetInputShape(2);
    const gert::Shape *grp = context->GetInputShape(3);
    const gert::Shape *plen = context->GetInputShape(4);
    const int64_t ng = plen->GetDim(0);
    const int64_t grp_elems = grp->GetDim(0);
    const int64_t bw = (ng > 0) ? (grp_elems / ng) : 4;
    int64_t gq = (grp_elems > 0) ? (lens->GetDim(0) / grp_elems) : 1;
    if (gq < 1) {
        gq = 1;
    }
    gert::Shape *m = context->GetOutputShape(1);
    m->SetDimNum(3);
    m->SetDim(0, ref->GetDim(0));
    m->SetDim(1, bw * gq * 2);
    m->SetDim(2, ref->GetDim(1));
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, ge::DT_INT32);
    context->SetOutputDataType(1, ge::DT_FLOAT);
    return GRAPH_SUCCESS;
}

}  // namespace ge

namespace ops {

class BeamGrpTile : public OpDef {
public:
    explicit BeamGrpTile(const char *name) : OpDef(name)
    {
        this->Input("rtt").ParamType(REQUIRED).DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("rp").ParamType(REQUIRED).DataType({ge::DT_INT64})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("lens").ParamType(REQUIRED).DataType({ge::DT_INT64})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("grp").ParamType(REQUIRED).DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("plen").ParamType(REQUIRED).DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("shape_ref").ParamType(REQUIRED).DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("tile").ParamType(REQUIRED).DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("mask").ParamType(REQUIRED).DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");
    }
};

OP_ADD(BeamGrpTile);
}  // namespace ops
