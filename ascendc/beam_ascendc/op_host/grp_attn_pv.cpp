// GrpAttnPv host：OpDef + tiling（PV cube tiling + softmax tiling + 每组槽位 workspace）。
#include "../op_kernel/grp_attn_pv_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"
#include "tiling/platform/platform_ascendc.h"

#include <cmath>
#include <cstdlib>
#include <cstring>

constexpr int32_t kMP = 16;
constexpr int32_t kD = 128;
constexpr int32_t kKVH = 8;
constexpr int32_t kBlocks = 20;

static inline int64_t Align512(int64_t v) { return (v + 511) / 512 * 512; }

namespace optiling {

// tiling 只与 (groups, bls, ldb) 有关（env 调参在进程内固定），aclnn 每次 launch 都会重跑
// TilingFunc，这里缓存计算结果省掉 matmul/softmax tiling 的重复计算。
static GrpAttnPvTilingData g_pvCache;
static int64_t g_pvGroups = -1, g_pvBls = -1, g_pvLdb = -1, g_pvMaskF = -1;
static int64_t g_pvGq = -1;
static size_t g_pvWs = 0;

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    GrpAttnPvTilingData *tiling = context->GetTilingData<GrpAttnPvTilingData>();
    const gert::StorageShape *sShape = context->GetInputShape(0);
    const gert::StorageShape *vShape = context->GetInputShape(1);
    const gert::StorageShape *slotsShape = context->GetInputShape(2);
    const int64_t groups = slotsShape->GetStorageShape().GetDim(0);
    const int64_t bls = slotsShape->GetStorageShape().GetDim(1);
    const int64_t ldb = vShape->GetStorageShape().GetDim(1);
    const int64_t lens_rows = context->GetInputShape(4)->GetStorageShape().GetDim(0);
    const int64_t grp_elems = context->GetInputShape(5)->GetStorageShape().GetDim(0);
    int64_t gq = (grp_elems > 0) ? (lens_rows / grp_elems) : 1;
    if (gq < 1) {
        gq = 1;
    }
    const int64_t chunkQ = (gq == 1) ? 1 : ((gq > 4) ? 4 : gq);
    const int64_t chunks = (gq == 1) ? 1 : ((gq + chunkQ - 1) / chunkQ);
    const int64_t mChunk = (gq == 1) ? kMP : (chunkQ * 8);
    const int64_t chunkRows = (gq == 1) ? 8 : mChunk;
    // mask 输入 shape[0] > 0 表示每步预构建 mask 走 GM 读（否则内核内逐组建）
    const gert::StorageShape *maskShape = context->GetInputShape(7);
    const int64_t maskFromGm =
        (maskShape != nullptr && maskShape->GetStorageShape().GetDimNum() >= 2 &&
         maskShape->GetStorageShape().GetDim(0) > 0)
            ? 1
            : 0;

    if (groups == g_pvGroups && bls == g_pvBls && ldb == g_pvLdb &&
        maskFromGm == g_pvMaskF && gq == g_pvGq) {
        std::memcpy(tiling, &g_pvCache, sizeof(*tiling));
        context->SetBlockDim(static_cast<uint32_t>(kBlocks));
        context->GetWorkspaceSizes(1)[0] = g_pvWs;
        return ge::GRAPH_SUCCESS;
    }

    tiling->groups = static_cast<uint32_t>(groups);
    tiling->bls = static_cast<uint32_t>(bls);
    tiling->gq = static_cast<uint32_t>(gq);
    tiling->chunks = static_cast<uint32_t>(chunks);
    tiling->chunkQ = static_cast<uint32_t>(chunkQ);
    tiling->mChunk = static_cast<uint32_t>(mChunk);
    tiling->maskFromGm = static_cast<uint32_t>(maskFromGm);
    tiling->scale = static_cast<float>(1.0 / std::sqrt(128.0));
    // 位掩码：1=gather 2=softmax 4=matmul 8=掩码（诊断用，逐步隔离）
    tiling->stage = 15;
    if (const char *st = std::getenv("GRP_PV_STAGE")) {
        tiling->stage = static_cast<uint32_t>(std::atoi(st));
    }

    // 每次 SoftMax 合并的 head 数：1 = 逐 head（旧行为），2/4 = 合并调用。
    // 内核已改就地 SoftMax（省 pF 缓冲），gq>1 时 smHeads=2 也可进 UB；
    // 拿到 ubSize 后用 calcFixedUb 校验，放不下自动回退 1。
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
    // 每次 IterateBatch 合并的 head 数（KFC 消息数随 mmBatch 减半；L1 需放下）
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

    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    matmul_tiling::MatmulApiTiling pv(platform);
    pv.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
                matmul_tiling::DataType::DT_FLOAT16, false);
    pv.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
                matmul_tiling::DataType::DT_FLOAT16, false);
    // cube 用 fp16（V staging 只需 int8→half 一次 cast）；O 以 half 落地，ASM 转回 bf16
    pv.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
                matmul_tiling::DataType::DT_FLOAT16);
    pv.SetOrgShape(mChunk, kD, static_cast<int32_t>(bls), static_cast<int32_t>(bls));
    pv.SetShape(mChunk, kD, static_cast<int32_t>(bls));
    // B 用 BSNGD 直接吃 token-major 的 vTile [bls][KVH*D]（行宽 D*N*G=1024）；
    // A/C NORMAL；每 4 个 head 一次 IterateBatch（kernel 调两次）。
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
    // softmax 只处理每个 head 的 kMP/2=8 个有效行（补齐行输出被 Asm 丢弃）
    AscendC::TensorShape srcShape({static_cast<uint32_t>((kMP / 2) * smHeads),
                                   static_cast<uint32_t>(bls)});
    const uint32_t tmpMin = AscendC::GetSoftMaxMinTmpSize(srcShape, sizeof(float), false);
    uint32_t tmpMax = AscendC::GetSoftMaxMaxTmpSize(srcShape, sizeof(float), false);
    // 与 kernel 的 InitBuffer 一一对应（chunk 规则也必须一致：smHeads>=4 时收窄到 8）
    const int32_t smRows = static_cast<int32_t>(chunkRows) * smHeads;
    const int64_t chunk = (smHeads >= 4 || gq > 1) ? 8 : 20;
    const int64_t gatherElems = chunk * kKVH * kD;
    const int64_t pElemsUb = static_cast<int64_t>(smRows) * bls;
    const int64_t fixedUb = calcFixedUb(smHeads);
    int64_t tmpCap = static_cast<int64_t>(ubSize) - fixedUb - 1024;   // 1KB 余量
    tmpCap = tmpCap / 512 * 512;
    if (tmpCap < static_cast<int64_t>(tmpMin)) {
        tmpCap = tmpMin;
    }
    uint32_t tmpSize = (tmpMax < static_cast<uint32_t>(tmpCap)) ? tmpMax : static_cast<uint32_t>(tmpCap);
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
        tmpSize = static_cast<uint32_t>(tmpCap);   // 调试值也不允许越过 UB 预算
    }
    tiling->tmpBytes = tmpSize;
    static_assert(sizeof(AscendC::tiling::SoftMaxTiling) <= sizeof(tiling->smTilingByW[0]),
                  "sm tiling blob too small");
    const int64_t wMax = (bls > 256) ? 256 : bls;
    // 按 device 侧 SoftMaxTilingFunc 的公式（workLocalSize 为 float 元素数）在 host
    // 预计算，避免 host API 与 device 对 workSpace 单位/公式不一致导致 splitM 变差，
    // 同时保证 shape 与 tiling 匹配、device 端不再每次调用重算 tiling。
    const uint32_t elemPerBlk = 8u;  // ONE_BLK_SIZE(32B) / sizeof(float)
    const uint32_t workElems = tmpSize / static_cast<uint32_t>(sizeof(float));
    for (int64_t w = 16; w <= wMax; w += 16) {
        AscendC::tiling::SoftMaxTiling sm{};
        const uint32_t m = static_cast<uint32_t>(smRows);
        const uint32_t k = static_cast<uint32_t>(w);
        uint32_t splitM = workElems / (elemPerBlk + 64u);
        if (splitM > m) {
            splitM = m;
        }
        if (splitM < m && splitM > 8u) {
            splitM = splitM / 8u * 8u;
        }
        if (splitM == 0u) {
            splitM = 1u;
        }
        sm.srcM = m;
        sm.srcK = k;
        sm.srcSize = m * k;
        sm.outMaxM = m;
        sm.outMaxK = elemPerBlk;
        sm.outMaxSize = m * elemPerBlk;
        sm.reduceM = splitM;
        sm.reduceK = elemPerBlk;
        sm.reduceSize = splitM * elemPerBlk;
        sm.splitM = splitM;
        sm.splitK = k;
        sm.splitSize = splitM * k;
        sm.rangeM = m / splitM;
        sm.tailM = m % splitM;
        sm.tailSplitSize = sm.tailM * k;
        sm.tailReduceSize = sm.tailM * elemPerBlk;
        std::memcpy(tiling->smTilingByW[w / 16 - 1], &sm, sizeof(sm));
    }

    context->SetBlockDim(static_cast<uint32_t>(kBlocks));
    // 每组一个槽位（512B 对齐）：V tile(bf16) | P(8 head × kMP × BLS bf16)
    const int64_t vBytes = Align512(static_cast<int64_t>(bls) * ldb * sizeof(uint16_t));
    const int64_t pBytes =
        chunks * Align512(static_cast<int64_t>(kKVH) * mChunk * bls * sizeof(uint16_t));
    const int64_t wsV = 0;
    const int64_t wsP = vBytes;
    const int64_t wsPerIter = Align512(wsV + vBytes + pBytes);
    // AIV 只能领先 cube 有限个组（KFC 消息环有深度），4 个槽足够且省 workspace
    const int64_t perBlockIters = (groups + kBlocks - 1) / kBlocks;
    const int64_t slots = (perBlockIters < 4) ? perBlockIters : 4;
    const int64_t wsPerBlock = wsPerIter * (slots > 0 ? slots : 1);
    tiling->wsV = static_cast<uint32_t>(wsV);
    tiling->wsP = static_cast<uint32_t>(wsP);
    tiling->wsPerIter = static_cast<uint32_t>(wsPerIter);
    tiling->wsPerBlock = static_cast<uint32_t>(wsPerBlock);
    size_t *workspace = context->GetWorkspaceSizes(1);
    workspace[0] = static_cast<size_t>(wsPerBlock * kBlocks) + 16u * 1024u * 1024u;
    g_pvWs = workspace[0];
    std::memcpy(&g_pvCache, tiling, sizeof(*tiling));
    g_pvGroups = groups;
    g_pvBls = bls;
    g_pvLdb = ldb;
    g_pvMaskF = maskFromGm;
    g_pvGq = gq;
    return ge::GRAPH_SUCCESS;
}

}  // namespace optiling

namespace ge {

static ge::graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *s = context->GetInputShape(0);
    gert::Shape *o = context->GetOutputShape(0);
    o->SetDimNum(4);
    o->SetDim(0, s->GetDim(0));
    o->SetDim(1, 8);
    o->SetDim(2, s->GetDim(2));
    o->SetDim(3, 128);
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, ge::DT_FLOAT16);
    return GRAPH_SUCCESS;
}

}  // namespace ge

namespace ops {

class GrpAttnPv : public OpDef {
public:
    explicit GrpAttnPv(const char *name) : OpDef(name)
    {
        this->Input("s").ParamType(REQUIRED).DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("v").ParamType(REQUIRED).DataType({ge::DT_INT8})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("slots").ParamType(REQUIRED).DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("plens").ParamType(REQUIRED).DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("lens").ParamType(REQUIRED).DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("grp").ParamType(REQUIRED).DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        // per-channel 静态反量化 scale（[KVH*D] fp16）
        this->Input("v_scale").ParamType(REQUIRED).DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        // 每步预构建的 mask [G][kRows][bls] fp32；空张量表示内核内逐组建（测试路径）
        this->Input("mask").ParamType(REQUIRED).DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("o").ParamType(REQUIRED).DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");
    }
};

OP_ADD(GrpAttnPv);
}  // namespace ops
