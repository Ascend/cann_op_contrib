// GrpAttnQk host：OpDef + tiling（QK matmul：A=Q[16,128]，B=K tile 跨步，C=S[16,224]）。
#include "../op_kernel/grp_attn_qk_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"
#include "tiling/platform/platform_ascendc.h"

#include <cstdlib>
#include <cstring>

constexpr int32_t kMP = 16;
constexpr int32_t kKVH = 8;
constexpr int32_t kD = 128;
constexpr int32_t kBlocks = 20;

namespace optiling {

// tiling 只与 (rows, ldb, groups, bls, stage) 有关，而 aclnn 每次 launch 都会重建
// executor 并重跑 TilingFunc；把结果缓存下来，省掉每层的 matmul tiling 计算。
static GrpAttnQkTilingData g_qkCache;
static int64_t g_qkRows = -1, g_qkLdb = -1, g_qkGroups = -1, g_qkBls = -1;

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    GrpAttnQkTilingData *tiling = context->GetTilingData<GrpAttnQkTilingData>();
    const gert::StorageShape *qShape = context->GetInputShape(0);
    const gert::StorageShape *kShape = context->GetInputShape(1);
    const gert::StorageShape *slotsShape = context->GetInputShape(2);

    const int64_t rows = qShape->GetStorageShape().GetDim(0);
    const int64_t ldb = kShape->GetStorageShape().GetDim(1);          // KVH*D
    const int64_t groups = slotsShape->GetStorageShape().GetDim(0);
    const int64_t bls = slotsShape->GetStorageShape().GetDim(1);
    const int64_t grp_elems = context->GetInputShape(3)->GetStorageShape().GetDim(0);
    int64_t gq = (grp_elems > 0) ? (rows / grp_elems) : 1;
    if (gq < 1) {
        gq = 1;
    }
    const int64_t chunkQ = (gq == 1) ? 1 : ((gq > 4) ? 4 : gq);
    const int64_t chunks = (gq == 1) ? 1 : ((gq + chunkQ - 1) / chunkQ);
    const int64_t mChunk = (gq == 1) ? kMP : (chunkQ * 8);

    if (rows == g_qkRows && ldb == g_qkLdb && groups == g_qkGroups && bls == g_qkBls) {
        std::memcpy(tiling, &g_qkCache, sizeof(*tiling));
        context->SetBlockDim(static_cast<uint32_t>(kBlocks));
        context->GetWorkspaceSizes(1)[0] = tiling->wsBytes;
        return ge::GRAPH_SUCCESS;
    }

    tiling->groups = static_cast<uint32_t>(groups);
    tiling->bls = static_cast<uint32_t>(bls);
    tiling->blocks = static_cast<uint32_t>(kBlocks);
    tiling->rows = static_cast<uint32_t>(rows);
    tiling->gq = static_cast<uint32_t>(gq);
    tiling->chunks = static_cast<uint32_t>(chunks);
    tiling->chunkQ = static_cast<uint32_t>(chunkQ);
    tiling->mChunk = static_cast<uint32_t>(mChunk);
    // 每组 4 个 workspace 槽位（异步流水）：chunks 份 q staging + K tile（half）
    const int64_t perIter =
        chunks * static_cast<int64_t>(kKVH) * mChunk * kD + static_cast<int64_t>(bls) * ldb;
    // 先按 64 个 block 留余量：MIX 模式下 AIV 的 GetBlockNum() 可能大于 AIC 数
    tiling->wsBytes = static_cast<uint32_t>(perIter * 4 * 64 * 2);
    tiling->stage = 7;
    if (const char *st = std::getenv("GRP_QK_STAGE")) {
        tiling->stage = static_cast<uint32_t>(std::atoi(st));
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

    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    matmul_tiling::MatmulApiTiling mmTiling(platform);
    mmTiling.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
                      matmul_tiling::DataType::DT_FLOAT16, false);
    mmTiling.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
                      matmul_tiling::DataType::DT_FLOAT16, true);
    mmTiling.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
                      matmul_tiling::DataType::DT_FLOAT);
    // B 用 BSNGD 布局直接吃 token-major 的 kTile [bls][KVH*D]（行宽 D*N*G=1024，
    // head 间 stride=singleCoreK=128）；A/C 保持 NORMAL（逐 head 连续）。
    // 每次 IterateBatch 批 4 个 head（kernel 调两次），L1 双缓冲 ~376KB 放得下。
    mmTiling.SetOrgShape(mChunk, static_cast<int32_t>(bls), kD, kD);
    mmTiling.SetShape(mChunk, static_cast<int32_t>(bls), kD);
    mmTiling.SetALayout(1, mChunk, kKVH, 1, kD);
    mmTiling.SetBLayout(1, static_cast<int32_t>(bls), kKVH, 1, kD);
    mmTiling.SetCLayout(4, mChunk, 1, 1, static_cast<int32_t>(bls));
    mmTiling.SetBatchNum(mmBatch);
    mmTiling.SetBias(false);

    optiling::TCubeTiling cube;
    if (mmTiling.GetTiling(cube) != 0) {
        printf("[grp_attn_qk] GetTiling failed rows=%ld bls=%ld ldb=%ld\n",
               (long)rows, (long)bls, (long)ldb);
        return ge::GRAPH_FAILED;
    }
    if (cube.GetDataSize() > sizeof(tiling->cube)) {
        return ge::GRAPH_FAILED;
    }
    cube.SaveToBuffer(tiling->cube, sizeof(tiling->cube));

    context->SetBlockDim(static_cast<uint32_t>(kBlocks));
    size_t *workspace = context->GetWorkspaceSizes(1);
    workspace[0] = tiling->wsBytes;
    std::memcpy(&g_qkCache, tiling, sizeof(*tiling));
    g_qkRows = rows;
    g_qkLdb = ldb;
    g_qkGroups = groups;
    g_qkBls = bls;
    return ge::GRAPH_SUCCESS;
}

}  // namespace optiling

namespace ge {

static ge::graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *slots = context->GetInputShape(2);
    const int64_t rows = context->GetInputShape(0)->GetDim(0);
    const int64_t grp_elems = context->GetInputShape(3)->GetDim(0);
    int64_t gq = (grp_elems > 0) ? (rows / grp_elems) : 1;
    if (gq < 1) {
        gq = 1;
    }
    const int64_t chunkQ = (gq == 1) ? 1 : ((gq > 4) ? 4 : gq);
    const int64_t chunks = (gq == 1) ? 1 : ((gq + chunkQ - 1) / chunkQ);
    const int64_t mChunk = (gq == 1) ? kMP : (chunkQ * 8);
    gert::Shape *s = context->GetOutputShape(0);
    s->SetDimNum(4);
    s->SetDim(0, slots->GetDim(0) * chunks);
    s->SetDim(1, kKVH);
    s->SetDim(2, mChunk);
    s->SetDim(3, slots->GetDim(1));
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, ge::DT_FLOAT);
    return GRAPH_SUCCESS;
}

}  // namespace ge

namespace ops {

class GrpAttnQk : public OpDef {
public:
    explicit GrpAttnQk(const char *name) : OpDef(name)
    {
        this->Input("q")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("k")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT8})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("slots")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("grp")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        // 每组共享前缀的真实长度（= prompt 长度）
        this->Input("plens")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        // 每行当前总长度（seq_lens）：packed 布局下 suf_j = lens[row] - plen，
        // kernel 用它算每组有效列数 nEnd = sum_j suf_j + min(plen, bp)。
        this->Input("lens")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        // per-channel 静态反量化 scale 折进 Q：[H*D=2048] fp32（每 kv head 的
        // 128 维 scale 连续重复给该 kv head 的 2 个 q head，kernel 再复制 4 个 beam）
        this->Input("q_scale")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("s")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");
    }
};

OP_ADD(GrpAttnQk);
}  // namespace ops
