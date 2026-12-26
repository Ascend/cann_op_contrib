// PrefillAttn host：OpDef + tiling（QK/PV 两个 BSNGD batch matmul + SoftMax tiling）。
#include "../op_kernel/prefill_attn_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"
#include "tiling/platform/platform_ascendc.h"

#include <cmath>
#include <cstdlib>
#include <cstring>

constexpr int32_t kT = 128;
constexpr int32_t kH = 16;
constexpr int32_t kKVH = 8;
constexpr int32_t kD = 128;
constexpr int32_t kBlocks = 20;
constexpr int32_t kBatchA = 4;

namespace optiling {

static PrefillAttnTilingData gCache;
static int64_t gRows = -1;
static int64_t gGroups = -1;
static size_t gWs = 0;

static ge::graphStatus TilingFunc(gert::TilingContext *context)
{
    PrefillAttnTilingData *tiling = context->GetTilingData<PrefillAttnTilingData>();
    const gert::StorageShape *qShape = context->GetInputShape(0);
    const gert::StorageShape *cuShape = context->GetInputShape(3);
    const int64_t rows = qShape->GetStorageShape().GetDim(0);
    const int64_t groups = cuShape->GetStorageShape().GetDim(0);

    if (rows == gRows && groups == gGroups) {
        std::memcpy(tiling, &gCache, sizeof(*tiling));
        context->SetBlockDim(static_cast<uint32_t>(kBlocks));
        context->GetWorkspaceSizes(1)[0] = gWs;
        return ge::GRAPH_SUCCESS;
    }

    tiling->groups = static_cast<uint32_t>(groups);
    tiling->blocks = static_cast<uint32_t>(kBlocks);
    tiling->stage = 7;
    if (const char *st = std::getenv("PF_ATTN_STAGE")) {
        tiling->stage = static_cast<uint32_t>(std::atoi(st));
    }
    tiling->scale = static_cast<float>(1.0 / std::sqrt(128.0));

    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());

    // ---- QK matmul: A=Q BSNGD(non-trans) / B=K BSNGD(trans) / C=S fp32 BSNGD ----
    {
        matmul_tiling::MatmulApiTiling qk(platform);
        qk.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
                    matmul_tiling::DataType::DT_BFLOAT16, false);
        qk.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
                    matmul_tiling::DataType::DT_BFLOAT16, true);
        qk.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
                    matmul_tiling::DataType::DT_FLOAT16);
        qk.SetOrgShape(kT, kT, kD);
        qk.SetShape(kT, kT, kD);
        qk.SetALayout(1, kT, kKVH, 2, kD);
        qk.SetBLayout(1, kT, kKVH, 1, kD);
        qk.SetCLayout(1, kT, kKVH, 2, kT);  // NORMAL 输出；G=2 避免 reduceG
        qk.SetBatchNum(kBatchA);
        qk.SetBias(false);
        optiling::TCubeTiling cubeQk;
        int rc = qk.GetTiling(cubeQk);
        if (rc != 0 || cubeQk.GetDataSize() > sizeof(tiling->cubeQk)) {
            printf("[prefill_attn] QK GetTiling failed rc=%d\n", rc);
            return ge::GRAPH_FAILED;
        }
        cubeQk.SaveToBuffer(tiling->cubeQk, sizeof(tiling->cubeQk));
    }

    // ---- PV matmul: A=P BSNGD / B=V BSNGD(non-trans) / C=O bf16 BSNGD ----
    {
        matmul_tiling::MatmulApiTiling pv(platform);
        pv.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
                    matmul_tiling::DataType::DT_BFLOAT16, false);
        pv.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
                    matmul_tiling::DataType::DT_BFLOAT16, false);
        pv.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
                    matmul_tiling::DataType::DT_BFLOAT16);
        pv.SetOrgShape(kT, kD, kT);
        pv.SetShape(kT, kD, kT);
        pv.SetALayout(1, kT, kKVH, 2, kD);  // NORMAL 输出；G=2 供 B 的 G 轴 BRC
        pv.SetBLayout(1, kT, kKVH, 1, kD);
        pv.SetCLayout(1, kT, kKVH, 2, kD);
        pv.SetBatchNum(kBatchA);
        pv.SetBias(false);
        optiling::TCubeTiling cubePv;
        int rc = pv.GetTiling(cubePv);
        if (rc != 0 || cubePv.GetDataSize() > sizeof(tiling->cubePv)) {
            printf("[prefill_attn] PV GetTiling failed rc=%d\n", rc);
            return ge::GRAPH_FAILED;
        }
        cubePv.SaveToBuffer(tiling->cubePv, sizeof(tiling->cubePv));
    }

    // ---- softmax 由 kernel 自研向量原语实现（固定 R=64，W=64/128），仅占位字段 ----
    tiling->smRows = 64;
    tiling->tmpBytes = 0;
    std::memset(tiling->smTiling, 0, sizeof(tiling->smTiling));

    // ---- workspace：每 block 2 槽，每槽 S([128][16][128] fp16) 与 P 共用同一区域 ----
    const int64_t sBytes = static_cast<int64_t>(kT) * kH * kD * sizeof(uint16_t);
    tiling->wsP = 0;
    tiling->wsPerSlot = static_cast<uint32_t>(sBytes);
    tiling->wsPerBlock = static_cast<uint32_t>(2 * sBytes);
    // AscendC 保留 16MB 系统工作区（GetUserWorkspace = sys_ws + RESERVED_WORKSPACE），
    // 内核里 workspace 访问会自动偏移 16MB，因此 host 需多申请 16MB。
    size_t ws = 16u * 1024u * 1024u + static_cast<size_t>(tiling->wsPerBlock) * kBlocks;
    context->SetBlockDim(static_cast<uint32_t>(kBlocks));
    context->GetWorkspaceSizes(1)[0] = ws;
    gWs = ws;
    std::memcpy(&gCache, tiling, sizeof(*tiling));
    gRows = rows;
    gGroups = groups;
    return ge::GRAPH_SUCCESS;
}

}  // namespace optiling

namespace ge {

static ge::graphStatus InferShape(gert::InferShapeContext *context)
{
    const gert::Shape *q = context->GetInputShape(0);
    gert::Shape *o = context->GetOutputShape(0);
    o->SetDimNum(q->GetDimNum());
    for (int64_t i = 0; i < q->GetDimNum(); ++i) {
        o->SetDim(i, q->GetDim(i));
    }
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, ge::DT_BF16);
    return GRAPH_SUCCESS;
}

}  // namespace ge

namespace ops {

class PrefillAttn : public OpDef {
public:
    explicit PrefillAttn(const char *name) : OpDef(name)
    {
        this->Input("q")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("k")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("v")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("cu")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("mask64")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("mask128")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("out")
            .ParamType(REQUIRED)
            .DataType({ge::DT_BF16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);
        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend910b");
    }
};

OP_ADD(PrefillAttn);
}  // namespace ops
