// SplitAttnQkPv host：融合 SplitQkvNormRopeKv + QK/PV/Asm 单 MIX kernel tiling。
// 输入：q, k, v, slots, grp, plens, lens, q_scale, v_scale, mask
// 输出：s（QK 分数 fp32，同时作 AIV→PV 中间缓冲）, o（PV 输出 fp16）
#include "../op_kernel/grp_attn_qk_pv_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"
#include "tiling/platform/platform_ascendc.h"

#include <cmath>
#include <cstdlib>
#include <cstring>

constexpr int32_t kMP = 16;
constexpr int32_t kH = 16;
constexpr int32_t kKVH = 8;
constexpr int32_t kD = 128;
constexpr int32_t kBlocks = 20;

// 小 groups 时按 groups 收缩 blockDim（MIX kernel 启动开销与 block 数相关，
// 且空闲 block 只增加调度/同步开销）；groups>=kBlocks 时保持 20。
static int32_t BlocksFor(int64_t groups)
{
    int32_t nb = (groups > 0 && groups < kBlocks) ? static_cast<int32_t>(groups) : kBlocks;
    if (const char *eb = std::getenv("GRP_ATTN_BLOCKS")) {
        int v = std::atoi(eb);
        if (v > 0 && v <= kBlocks) {
            nb = v;
        }
    }
    return nb;
}

static inline int64_t Align512(int64_t v) { return (v + 511) / 512 * 512; }

namespace optiling {

static GrpAttnQkPvTilingData g_cache;
static int64_t g_rows = -1, g_ldb = -1, g_groups = -1, g_bls = -1, g_maskF = -1, g_gq = -1;
static size_t g_ws = 0;

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    GrpAttnQkPvTilingData *tiling = context->GetTilingData<GrpAttnQkPvTilingData>();
    const gert::StorageShape *qShape = context->GetInputShape(0);
    const gert::StorageShape *kShape = context->GetInputShape(1);
    const gert::StorageShape *vShape = context->GetInputShape(2);
    const gert::StorageShape *slotsShape = context->GetInputShape(3);
    const gert::StorageShape *grpShape = context->GetInputShape(4);
    const gert::StorageShape *lensShape = context->GetInputShape(6);
    const gert::StorageShape *maskShape = context->GetInputShape(9);

    const int64_t rows = qShape->GetStorageShape().GetDim(0);
    const int64_t ldb = vShape->GetStorageShape().GetDim(1);
    const int64_t groups = slotsShape->GetStorageShape().GetDim(0);
    const int64_t bls = slotsShape->GetStorageShape().GetDim(1);
    const int64_t lens_rows = lensShape->GetStorageShape().GetDim(0);
    const int64_t grp_elems = grpShape->GetStorageShape().GetDim(0);
    int64_t gq = (grp_elems > 0) ? (lens_rows / grp_elems) : 1;
    if (gq < 1) {
        gq = 1;
    }
    const int64_t chunkQ = (gq == 1) ? 1 : ((gq > 4) ? 4 : gq);
    const int64_t chunks = (gq == 1) ? 1 : ((gq + chunkQ - 1) / chunkQ);
    const int64_t mChunk = (gq == 1) ? kMP : (chunkQ * 8);
    const int64_t chunkRows = (gq == 1) ? 8 : mChunk;
    const int64_t maskFromGm =
        (maskShape != nullptr && maskShape->GetStorageShape().GetDimNum() >= 2 &&
         maskShape->GetStorageShape().GetDim(0) > 0)
            ? 1
            : 0;

    if (rows == g_rows && ldb == g_ldb && groups == g_groups && bls == g_bls &&
        maskFromGm == g_maskF && gq == g_gq) {
        std::memcpy(tiling, &g_cache, sizeof(*tiling));
        context->SetBlockDim(static_cast<uint32_t>(BlocksFor(groups)));
        context->GetWorkspaceSizes(1)[0] = g_ws;
        return ge::GRAPH_SUCCESS;
    }

    tiling->groups = static_cast<uint32_t>(groups);
    tiling->bls = static_cast<uint32_t>(bls);
    tiling->blocks = static_cast<uint32_t>(BlocksFor(groups));
    tiling->rows = static_cast<uint32_t>(rows);
    tiling->gq = static_cast<uint32_t>(gq);
    tiling->chunks = static_cast<uint32_t>(chunks);
    tiling->chunkQ = static_cast<uint32_t>(chunkQ);
    tiling->mChunk = static_cast<uint32_t>(mChunk);
    tiling->maskFromGm = static_cast<uint32_t>(maskFromGm);
    tiling->outBs = static_cast<uint32_t>(groups * 4 * gq);
    tiling->scale = static_cast<float>(1.0 / std::sqrt(128.0));
    tiling->qkStage = 7;
    if (const char *st = std::getenv("GRP_QK_STAGE")) {
        tiling->qkStage = static_cast<uint32_t>(std::atoi(st));
    }
    if (const char *dg = std::getenv("GRP_DBG")) {
        tiling->qkStage |= static_cast<uint32_t>(std::atoi(dg)) << 8;
    }
    tiling->pvStage = 15;
    if (const char *st = std::getenv("GRP_PV_STAGE")) {
        tiling->pvStage = static_cast<uint32_t>(std::atoi(st));
    }
    int32_t mmBatch = 4;
    if (const char *mb = std::getenv("GRP_ATTN_MM_BATCH")) {
        mmBatch = std::atoi(mb);
    }
    if (mmBatch != 4 && mmBatch != 8) {
        mmBatch = 4;
    }
    if (kKVH % mmBatch != 0) {
        mmBatch = 4;
    }
    tiling->mmBatch = static_cast<uint32_t>(mmBatch);

    int32_t smHeads = 2;
    if (const char *sh = std::getenv("GRP_PV_SM_HEADS")) {
        smHeads = std::atoi(sh);
    }
    if (smHeads != 1 && smHeads != 2 && smHeads != 4) {
        smHeads = 2;
    }
    if (kKVH % smHeads != 0) {
        smHeads = 1;
    }

    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());

    // ---- QK cube tiling ----
    matmul_tiling::MatmulApiTiling qk(platform);
    qk.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
                matmul_tiling::DataType::DT_FLOAT16, false);
    qk.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
                matmul_tiling::DataType::DT_FLOAT16, true);
    qk.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
                matmul_tiling::DataType::DT_FLOAT);
    qk.SetOrgShape(mChunk, static_cast<int32_t>(bls), kD, kD);
    qk.SetShape(mChunk, static_cast<int32_t>(bls), kD);
    qk.SetALayout(1, mChunk, kKVH, 1, kD);
    qk.SetBLayout(1, static_cast<int32_t>(bls), kKVH, 1, kD);
    qk.SetCLayout(4, mChunk, 1, 1, static_cast<int32_t>(bls));
    qk.SetBatchNum(mmBatch);
    qk.SetBias(false);
    optiling::TCubeTiling cubeQk;
    if (qk.GetTiling(cubeQk) != 0 || cubeQk.GetDataSize() > sizeof(tiling->cubeQk)) {
        return ge::GRAPH_FAILED;
    }
    cubeQk.SaveToBuffer(tiling->cubeQk, sizeof(tiling->cubeQk));

    // ---- PV cube tiling ----
    matmul_tiling::MatmulApiTiling pv(platform);
    pv.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
                matmul_tiling::DataType::DT_FLOAT16, false);
    pv.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
                matmul_tiling::DataType::DT_FLOAT16, false);
    pv.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
                matmul_tiling::DataType::DT_FLOAT16);
    pv.SetOrgShape(mChunk, kD, static_cast<int32_t>(bls), static_cast<int32_t>(bls));
    pv.SetShape(mChunk, kD, static_cast<int32_t>(bls));
    pv.SetALayout(1, mChunk, kKVH, 1, static_cast<int32_t>(bls));
    pv.SetBLayout(1, static_cast<int32_t>(bls), kKVH, 1, kD);
    pv.SetCLayout(4, mChunk, 1, 1, kD);
    pv.SetBatchNum(mmBatch);
    pv.SetBias(false);
    optiling::TCubeTiling cubePv;
    if (pv.GetTiling(cubePv) != 0 || cubePv.GetDataSize() > sizeof(tiling->cubePv)) {
        return ge::GRAPH_FAILED;
    }
    cubePv.SaveToBuffer(tiling->cubePv, sizeof(tiling->cubePv));

    // ---- PV softmax tiling（与 GrpAttnPv host 一致）----
    uint64_t ubSize = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    const int32_t metaRowsUb = static_cast<int32_t>(groups * 4 * gq);
    const int32_t metaIntsUb =
        static_cast<int32_t>(((groups + 7) & ~7) + ((groups * 4 + 7) & ~7) +
                             ((metaRowsUb + 7) & ~7));
    auto calcFixedUb = [&](int32_t sh) -> int64_t {
        const int64_t smR = static_cast<int64_t>(chunkRows) * sh;
        const int64_t ch = (sh >= 4 || gq > 1) ? 8 : 20;
        const int64_t gElems = ch * kKVH * kD;
        const int64_t pElems = smR * bls;
        return 2 * gElems * static_cast<int64_t>(sizeof(int8_t)) +
               2 * (pElems > gElems ? pElems : gElems) * static_cast<int64_t>(sizeof(uint16_t)) +
               (chunkRows * bls + 64) * sizeof(float) +
               smR * bls * static_cast<int64_t>(sizeof(float)) +
               2 * (smR * 8 + 128) * static_cast<int64_t>(sizeof(float)) +
               static_cast<int64_t>(bls) * sizeof(int32_t) +
               static_cast<int64_t>(metaIntsUb) * sizeof(int32_t);
    };
    if (smHeads > 1) {
        const int64_t cap2 = static_cast<int64_t>(ubSize) - calcFixedUb(smHeads) - 1024;
        AscendC::TensorShape sh2({static_cast<uint32_t>((kMP / 2) * smHeads),
                                  static_cast<uint32_t>(bls)});
        const uint32_t need2 = AscendC::GetSoftMaxMinTmpSize(sh2, sizeof(float), false);
        if (cap2 < static_cast<int64_t>(need2)) {
            smHeads = 1;
        }
    }
    tiling->smHeads = static_cast<uint32_t>(smHeads);
    AscendC::TensorShape srcShape({static_cast<uint32_t>((kMP / 2) * smHeads),
                                   static_cast<uint32_t>(bls)});
    const uint32_t tmpMin = AscendC::GetSoftMaxMinTmpSize(srcShape, sizeof(float), false);
    uint32_t tmpMax = AscendC::GetSoftMaxMaxTmpSize(srcShape, sizeof(float), false);
    const int32_t smRows = static_cast<int32_t>(chunkRows) * smHeads;
    const int64_t fixedUb = calcFixedUb(smHeads);
    int64_t tmpCap = static_cast<int64_t>(ubSize) - fixedUb - 1024;
    tmpCap = tmpCap / 512 * 512;
    if (tmpCap < static_cast<int64_t>(tmpMin)) {
        tmpCap = tmpMin;
    }
    uint32_t tmpSize =
        (tmpMax < static_cast<uint32_t>(tmpCap)) ? tmpMax : static_cast<uint32_t>(tmpCap);
    if (const char *ts = std::getenv("GRP_PV_SM_TMP")) {
        if (std::strcmp(ts, "min") == 0) {
            tmpSize = tmpMin;
        } else {
            tmpSize = static_cast<uint32_t>(std::atoi(ts));
        }
    }
    if (tmpSize < tmpMin) {
        tmpSize = tmpMin;
    }
    if (tmpSize > static_cast<uint32_t>(tmpCap)) {
        tmpSize = static_cast<uint32_t>(tmpCap);
    }
    tiling->tmpBytes = tmpSize;

    // ---- workspace：QK 区 + PV 区 + 16MB 系统保留 ----
    const int64_t perIter =
        chunks * static_cast<int64_t>(kKVH) * mChunk * kD + static_cast<int64_t>(bls) * ldb;
    const int64_t qkWsBytes = Align512(perIter * 4 * kBlocks * 2);
    tiling->qkWsBytes = static_cast<uint32_t>(qkWsBytes);
    const int64_t vBytes = Align512(static_cast<int64_t>(bls) * ldb * sizeof(uint16_t));
    const int64_t pBytes =
        chunks * Align512(static_cast<int64_t>(kKVH) * mChunk * bls * sizeof(uint16_t));
    const int64_t wsV = 0;
    const int64_t wsP = vBytes;
    const int64_t wsPerIter = Align512(wsV + vBytes + pBytes);
    const int64_t perBlockIters = (groups + kBlocks - 1) / kBlocks;
    const int64_t slots = (perBlockIters < 4) ? perBlockIters : 4;
    const int64_t wsPerBlock = wsPerIter * (slots > 0 ? slots : 1);
    tiling->wsV = static_cast<uint32_t>(wsV);
    tiling->wsP = static_cast<uint32_t>(wsP);
    tiling->wsPerIter = static_cast<uint32_t>(wsPerIter);
    tiling->wsPerBlock = static_cast<uint32_t>(wsPerBlock);
    size_t *workspace = context->GetWorkspaceSizes(1);
    workspace[0] = static_cast<size_t>(qkWsBytes) +
                   static_cast<size_t>(wsPerBlock * kBlocks) + 16u * 1024u * 1024u;
    g_ws = workspace[0];

    context->SetBlockDim(static_cast<uint32_t>(BlocksFor(groups)));
    std::memcpy(&g_cache, tiling, sizeof(*tiling));
    g_rows = rows;
    g_ldb = ldb;
    g_groups = groups;
    g_bls = bls;
    g_maskF = maskFromGm;
    g_gq = gq;
    return ge::GRAPH_SUCCESS;
}

}  // namespace optiling

namespace ge {

static ge::graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *q = context->GetInputShape(0);
    const gert::Shape *slots = context->GetInputShape(3);
    const int64_t rows = q->GetDim(0);
    const int64_t grp_elems = context->GetInputShape(4)->GetDim(0);
    int64_t gq = (grp_elems > 0) ? (rows / grp_elems) : 1;
    if (gq < 1) {
        gq = 1;
    }
    const int64_t chunkQ = (gq == 1) ? 1 : ((gq > 4) ? 4 : gq);
    const int64_t chunks = (gq == 1) ? 1 : ((gq + chunkQ - 1) / chunkQ);
    const int64_t mChunk = (gq == 1) ? kMP : (chunkQ * 8);
    for (int i = 0; i < 2; ++i) {
        gert::Shape *out = context->GetOutputShape(i);
        out->SetDimNum(4);
        out->SetDim(0, slots->GetDim(0) * chunks);
        out->SetDim(1, kKVH);
        out->SetDim(2, mChunk);
        out->SetDim(3, slots->GetDim(1));
    }
    {
        gert::Shape *out = context->GetOutputShape(2);
        out->SetDimNum(2);
        out->SetDim(0, rows);
        out->SetDim(1, kH * kD);
    }
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, ge::DT_FLOAT);
    context->SetOutputDataType(1, ge::DT_FLOAT16);
    context->SetOutputDataType(2, ge::DT_BF16);
    return GRAPH_SUCCESS;
}

}  // namespace ge

namespace ops {

class SplitAttnQkPv : public OpDef {
public:
    explicit SplitAttnQkPv(const char *name) : OpDef(name)
    {
        this->Input("q").ParamType(REQUIRED).DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("k").ParamType(REQUIRED).DataType({ge::DT_INT8})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("v").ParamType(REQUIRED).DataType({ge::DT_INT8})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("slots").ParamType(REQUIRED).DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("grp").ParamType(REQUIRED).DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("plens").ParamType(REQUIRED).DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("lens").ParamType(REQUIRED).DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("q_scale").ParamType(REQUIRED).DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("v_scale").ParamType(REQUIRED).DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("mask").ParamType(REQUIRED).DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("v_scale_rep").ParamType(REQUIRED).DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("sin").ParamType(REQUIRED).DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("cos").ParamType(REQUIRED).DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("q_weight").ParamType(REQUIRED).DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("k_weight").ParamType(REQUIRED).DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("row_slots").ParamType(REQUIRED).DataType({ge::DT_INT64})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("k_inv").ParamType(REQUIRED).DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("v_inv").ParamType(REQUIRED).DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("s").ParamType(REQUIRED).DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("o").ParamType(REQUIRED).DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("out").ParamType(REQUIRED).DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");
    }
};

OP_ADD(SplitAttnQkPv);
}  // namespace ops
