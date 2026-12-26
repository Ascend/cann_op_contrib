// PrefillAttn：prefill 变长 causal attention（TND，GQA 16/8，head_dim=128）。
//
// 单 MIX_AIC_1_1 kernel，每 block 处理最多 2 条序列（cu 设备张量给出各序列的
// 累计结束位置，长度 ≤ 128）：
//   Phase1 (AIC): QK  —— A=Q[token][16h][128] BSNGD（G 轴 BRC 实现 GQA 广播），
//                        B=K[token][8kvh][128] BSNGD 转置读；batchA=4,batchB=2
//                        逐 4 个 q head 做 IterateBatch；C=S 以 NORMAL 写
//                        head-major [16][128][128] fp32。
//   AIV: 自研 softmax（BlockReduceMax/Sum + Brcb + Sub/Exp/Mul，倒数用 64 元素
//        Div 后广播乘），双缓冲（TBuf + 手写事件）重叠 MTE2/V/MTE3。
//        causal 分块：行 0..63 只算列 0..63（W=64），行 64..127 用 W=128；
//        W=64 块把 P 列 [64,128) 填零供 PV 固定 K=128。
//   Phase2 (AIC): PV —— A=P head-major NORMAL（batch stride 16384），B=V BSNGD
//                        （非转置，G 轴 BRC），C=O BSNGD 直写 out [B,16,128]。
// 槽位双缓冲（slot = task & 1）：CrossCoreSetFlag/WaitFlag（mode 0x2）做 AIC↔AIV 同步。
#include "kernel_operator.h"
#include <cstdint>
#include "prefill_attn_tiling.h"
#include "adv_api/matmul_intf.h"
#include "adv_api/matmul/matmul.h"

using namespace AscendC;

namespace {
constexpr int32_t kH = 16;       // q head 数
constexpr int32_t kKVH = 8;      // kv head 数
constexpr int32_t kD = 128;      // head_dim
constexpr int32_t kT = 128;      // token 块宽（= 最大序列长度）
constexpr int32_t kRowQ = kH * kD;    // 2048
constexpr int32_t kRowKV = kKVH * kD; // 1024
constexpr int32_t kBatchA = 4;   // 每次 IterateBatch 的 q head 数
constexpr int32_t kBatchB = 2;   // 每次 IterateBatch 的 kv head 数
constexpr int32_t kMaxTasks = 8;
constexpr int32_t kHeadElems = kT * kT;  // 128*128（head-major 矩阵元素数）
constexpr int32_t kR = 64;               // softmax 每次处理的行数
constexpr uint64_t kM64 = 64;
constexpr float kScale = 0.08838834764831845f;  // 1/sqrt(128)
}  // namespace

// QK: A=Q BSNGD（token-major）/ B=K BSNGD(trans) / C=S head-major fp32 NORMAL
// PV: A=P head-major NORMAL / B=V BSNGD(non-trans) / C=O BSNGD 直写 out
using A_QK_TYPE = MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t, false, LayoutMode::BSNGD>;
using A_PV_TYPE = MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t, false, LayoutMode::NORMAL>;
using B_QK_TYPE = MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t, true, LayoutMode::BSNGD>;
using B_PV_TYPE = MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t, false, LayoutMode::BSNGD>;
using C_QK_TYPE = MatmulType<TPosition::GM, CubeFormat::ND, half, false, LayoutMode::NORMAL>;
using C_PV_TYPE = MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t, false, LayoutMode::BSNGD>;
using BIAS_TYPE = MatmulType<TPosition::GM, CubeFormat::ND, float, false, LayoutMode::NORMAL>;

__aicore__ constexpr MatmulConfig MakeCfg()
{
    MatmulConfig c = CFG_NORM;
    c.isBiasBatch = false;
    return c;
}
constexpr MatmulConfig kCfg = MakeCfg();

// rows 行 × 64 列 fp32 softmax（sF 紧凑 [rows][64]，mask64 同形）；rows<=64 动态
__aicore__ inline void PaSoftmax64(const LocalTensor<float>& sF, const LocalTensor<float>& part,
                                   const LocalTensor<float>& stat, const LocalTensor<float>& brc,
                                   const LocalTensor<float>& ones, const LocalTensor<bfloat16_t>& pB,
                                   const LocalTensor<float>& mask64, const int32_t rows)
{
    const int32_t g8 = (rows + 7) >> 3;
    Muls(sF, sF, kScale, rows * 64);
    Add(sF, sF, mask64, rows * 64);
    PipeBarrier<PIPE_V>();
    BlockReduceMax<float, true>(part, sF, rows, kM64, 1, 1, 8);
    PipeBarrier<PIPE_V>();
    BlockReduceMax<float, true>(stat, part, g8, kM64, 1, 1, 8);
    PipeBarrier<PIPE_V>();
    Brcb(brc, stat, static_cast<uint8_t>(g8), BrcbRepeatParams(1, 8));
    PipeBarrier<PIPE_V>();
    Sub<float, true>(sF, sF, brc, kM64, rows, BinaryRepeatParams(1, 1, 0, 8, 8, 1));
    PipeBarrier<PIPE_V>();
    Exp(sF, sF, rows * 64);
    PipeBarrier<PIPE_V>();
    BlockReduceSum<float, true>(part, sF, rows, kM64, 1, 1, 8);
    PipeBarrier<PIPE_V>();
    BlockReduceSum<float, true>(stat, part, g8, kM64, 1, 1, 8);
    PipeBarrier<PIPE_V>();
    Div(stat, ones, stat, 64);
    PipeBarrier<PIPE_V>();
    Brcb(brc, stat, static_cast<uint8_t>(g8), BrcbRepeatParams(1, 8));
    PipeBarrier<PIPE_V>();
    Mul<float, true>(sF, sF, brc, kM64, rows, BinaryRepeatParams(1, 1, 0, 8, 8, 1));
    PipeBarrier<PIPE_V>();
    Cast(pB, sF, RoundMode::CAST_RINT, rows * 64);
}

// rows 行 × 128 列 fp32 softmax（sF 紧凑 [rows][128]，mask128 同形）；rows<=64 动态
__aicore__ inline void PaSoftmax128(const LocalTensor<float>& sF, const LocalTensor<float>& tmp64,
                                    const LocalTensor<float>& part, const LocalTensor<float>& stat,
                                    const LocalTensor<float>& brc, const LocalTensor<float>& ones,
                                    const LocalTensor<bfloat16_t>& pB, const LocalTensor<float>& mask128,
                                    const int32_t rows)
{
    const int32_t g8 = (rows + 7) >> 3;
    Muls(sF, sF, kScale, rows * 128);
    Add(sF, sF, mask128, rows * 128);
    PipeBarrier<PIPE_V>();
    Max<float, true>(tmp64, sF, sF[64], kM64, rows, BinaryRepeatParams(1, 1, 1, 8, 16, 16));
    PipeBarrier<PIPE_V>();
    BlockReduceMax<float, true>(part, tmp64, rows, kM64, 1, 1, 8);
    PipeBarrier<PIPE_V>();
    BlockReduceMax<float, true>(stat, part, g8, kM64, 1, 1, 8);
    PipeBarrier<PIPE_V>();
    Brcb(brc, stat, static_cast<uint8_t>(g8), BrcbRepeatParams(1, 8));
    PipeBarrier<PIPE_V>();
    Sub<float, true>(sF, sF, brc, kM64, rows, BinaryRepeatParams(1, 1, 0, 16, 16, 1));
    Sub<float, true>(sF[64], sF[64], brc, kM64, rows, BinaryRepeatParams(1, 1, 0, 16, 16, 1));
    PipeBarrier<PIPE_V>();
    Exp(sF, sF, rows * 128);
    PipeBarrier<PIPE_V>();
    Add<float, true>(tmp64, sF, sF[64], kM64, rows, BinaryRepeatParams(1, 1, 1, 8, 16, 16));
    PipeBarrier<PIPE_V>();
    BlockReduceSum<float, true>(part, tmp64, rows, kM64, 1, 1, 8);
    PipeBarrier<PIPE_V>();
    BlockReduceSum<float, true>(stat, part, g8, kM64, 1, 1, 8);
    PipeBarrier<PIPE_V>();
    Div(stat, ones, stat, 64);
    PipeBarrier<PIPE_V>();
    Brcb(brc, stat, static_cast<uint8_t>(g8), BrcbRepeatParams(1, 8));
    PipeBarrier<PIPE_V>();
    Mul<float, true>(sF, sF, brc, kM64, rows, BinaryRepeatParams(1, 1, 0, 16, 16, 1));
    Mul<float, true>(sF[64], sF[64], brc, kM64, rows, BinaryRepeatParams(1, 1, 0, 16, 16, 1));
    PipeBarrier<PIPE_V>();
    Cast(pB, sF, RoundMode::CAST_RINT, rows * 128);
}

extern "C" __global__ __aicore__ void prefill_attn(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR cu,
                                                   GM_ADDR mask64, GM_ADDR mask128, GM_ADDR out,
                                                   GM_ADDR workspace, GM_ADDR tiling)
{
    // MIX 1:2：每 block 两 AIV 子核把 softmax 的 16 个 head 按奇偶拆分（各 8 head），
    // AIC 侧不变；mode-2 旗标：AIC 置 slot → 两 AIV 同收；两 AIV 同置 2+slot → AIC 等齐。
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    REGISTER_TILING_DEFAULT(PrefillAttnTilingData);
    GET_TILING_DATA(tilingData, tiling);
    if (static_cast<int32_t>(tilingData.stage) == 128) {
        return;
    }

    const int32_t groups = static_cast<int32_t>(tilingData.groups);
    const int32_t blocks = static_cast<int32_t>(tilingData.blocks);
    const bool isAic = (g_coreType == AIC);
    const int32_t blk = isAic ? static_cast<int32_t>(GetBlockIdx())
                              : (static_cast<int32_t>(GetBlockIdx()) >> 1);
    const int32_t sub = isAic ? 0 : static_cast<int32_t>(GetSubBlockIdx());
    const int32_t stage = static_cast<int32_t>(tilingData.stage);
    const bool doQk = (stage & 1) != 0;
    const bool doSm = (stage & 2) != 0;
    const bool doPv = (stage & 4) != 0;
    const bool doSmApi = (stage & 8) == 0;   // 调试：关 softmax 计算
    const bool doStore = (stage & 16) == 0;  // 调试：关 P 写回
    const bool doLoad = (stage & 32) == 0;   // 调试：关 S 载入

    GlobalTensor<bfloat16_t> qGm, kGm, vGm, outGm;
    GlobalTensor<int32_t> cuGm;
    GlobalTensor<float> mask64Gm, mask128Gm;
    qGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(q));
    kGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(k));
    vGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(v));
    outGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(out));
    cuGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(cu));
    mask64Gm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(mask64));
    mask128Gm.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(mask128));

    // 任务粒度 = 4 个 q head（kBatchA）：全批共 groups*4 个任务按 blk 轮转均分
    // 到 20 块（原实现按整条序列分配，32 条 seq 时 12 块做 2 条/8 块做 1 条，
    // 关键路径 2:1 不均衡；改后每块最多 7 个 4-head 任务，负载均衡 ~12.5%）。
    int32_t taskStart[kMaxTasks];
    int32_t taskLen[kMaxTasks];
    int32_t taskHead[kMaxTasks];
    int32_t nTasks = 0;
    const int32_t headGroups = kH / kBatchA;
    const int32_t totalTasks = groups * headGroups;
    const int32_t iters = (totalTasks + blocks - 1) / blocks;
    for (int32_t it = 0; it < iters; ++it) {
        const int32_t tk = blk + it * blocks;
        if (tk >= totalTasks) {
            break;
        }
        const int32_t g = tk / headGroups;
        const int32_t hg = tk - g * headGroups;
        const int32_t end = cuGm.GetValue(g);
        const int32_t start = (g == 0) ? 0 : cuGm.GetValue(g - 1);
        const int32_t len = end - start;
        if (len <= 0 || len > kT) {
            continue;
        }
        if (nTasks < kMaxTasks) {
            taskStart[nTasks] = start;
            taskLen[nTasks] = len;
            taskHead[nTasks] = hg * kBatchA;
            ++nTasks;
        }
    }
    // 每任务独立 128KB 槽（4 head × kHeadElems × 2B）；每 block 1MB 工作区
    // 恰好容纳 8 槽（groups=40 时每块 8 任务）。
    const int64_t slotBytes =
        static_cast<int64_t>(kBatchA) * kHeadElems * sizeof(uint16_t);

    if (stage == 129) {
        return;
    }
    __gm__ uint8_t *wsRoot = reinterpret_cast<__gm__ uint8_t *>(workspace);

    if (g_coreType == AIC) {
        TPipe pipe;
        if (doQk) {
            MatmulImpl<A_QK_TYPE, B_QK_TYPE, C_QK_TYPE, BIAS_TYPE, kCfg> mmQk;
            AscendC::tiling::TCubeTiling *qkTiling =
                reinterpret_cast<AscendC::tiling::TCubeTiling *>(tilingData.cubeQk);
            mmQk.SetSubBlockIdx(0);
            mmQk.Init(qkTiling, &pipe);
            for (int32_t t = 0; t < nTasks; ++t) {
                const int32_t slot = t;
                const int32_t s = taskStart[t];
                const int32_t L = taskLen[t];
                const int32_t h0 = taskHead[t];
                __gm__ uint8_t *ws = wsRoot + static_cast<int64_t>(blk) * tilingData.wsPerBlock +
                                     static_cast<int64_t>(slot) * slotBytes;
                GlobalTensor<half> sGm;
                sGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(ws));
                mmQk.SetTail(L, kT, kD);
                mmQk.SetTensorA(qGm[static_cast<int64_t>(s) * kRowQ + h0 * kD], false);
                mmQk.SetTensorB(kGm[static_cast<int64_t>(s) * kRowKV + (h0 >> 1) * kD], true);
                mmQk.SetBatchNum(kBatchA, kBatchB);
                mmQk.IterateBatch(sGm[0], false, 0, false, kD, kD, 0);
                if (doSm) {
                    CrossCoreSetFlag<0x2, PIPE_FIX>(static_cast<uint16_t>(slot));
                }
            }
            mmQk.End();
        }
        // 复用同一 TPipe：Reset 后重新从 0 分配 L0A/L0B/L1/L0C 给 PV 的 matmul 对象
        pipe.Reset();
        if (doPv) {
            MatmulImpl<A_PV_TYPE, B_PV_TYPE, C_PV_TYPE, BIAS_TYPE, kCfg> mmPv;
            AscendC::tiling::TCubeTiling *pvTiling =
                reinterpret_cast<AscendC::tiling::TCubeTiling *>(tilingData.cubePv);
            mmPv.SetSubBlockIdx(0);
            mmPv.Init(pvTiling, &pipe);
            for (int32_t t = 0; t < nTasks; ++t) {
                const int32_t slot = t;
                if (doSm) {
                    CrossCoreWaitFlag(static_cast<uint16_t>(8 + slot));
                }
                const int32_t s = taskStart[t];
                const int32_t L = taskLen[t];
                const int32_t h0 = taskHead[t];
                __gm__ uint8_t *ws = wsRoot + static_cast<int64_t>(blk) * tilingData.wsPerBlock +
                                     static_cast<int64_t>(slot) * slotBytes;
                GlobalTensor<bfloat16_t> pGm;
                pGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(ws + tilingData.wsP));
                mmPv.SetTail(L, kD, kT);
                mmPv.SetTensorA(pGm[0], false);
                mmPv.SetTensorB(vGm[static_cast<int64_t>(s) * kRowKV + (h0 >> 1) * kD], false);
                mmPv.SetBatchNum(kBatchA, kBatchB);
                mmPv.IterateBatch(outGm[static_cast<int64_t>(s) * kRowQ + h0 * kD], false, 0, false,
                                  kHeadElems, kD, 0);
            }
            mmPv.End();
        }
    } else if (doSm) {
        TPipe pipe;
        TBuf<TPosition::VECCALC> mask64Buf, mask128Buf, tmp64Buf, partBuf, statBuf, brcBuf, onesBuf, zeroBuf;
        TBuf<TPosition::VECCALC> inBuf, sFBuf;
        pipe.InitBuffer(mask64Buf, kR * 64 * sizeof(float));
        pipe.InitBuffer(mask128Buf, kR * 128 * sizeof(float));
        pipe.InitBuffer(tmp64Buf, kR * 64 * sizeof(float));
        pipe.InitBuffer(partBuf, kR * 8 * sizeof(float));
        pipe.InitBuffer(statBuf, 64 * sizeof(float));
        pipe.InitBuffer(brcBuf, kR * 8 * sizeof(float));
        pipe.InitBuffer(onesBuf, 64 * sizeof(float));
        pipe.InitBuffer(zeroBuf, kR * 64 * sizeof(bfloat16_t));
        pipe.InitBuffer(inBuf, 2 * kHeadElems * sizeof(half));
        pipe.InitBuffer(sFBuf, kR * 128 * sizeof(float));

        LocalTensor<float> mask64L = mask64Buf.Get<float>();
        LocalTensor<float> mask128L = mask128Buf.Get<float>();
        LocalTensor<float> tmp64L = tmp64Buf.Get<float>();
        LocalTensor<float> partL = partBuf.Get<float>();
        LocalTensor<float> statL = statBuf.Get<float>();
        LocalTensor<float> brcL = brcBuf.Get<float>();
        LocalTensor<float> onesL = onesBuf.Get<float>();
        LocalTensor<bfloat16_t> zeroL = zeroBuf.Get<bfloat16_t>();
        LocalTensor<half> inH = inBuf.Get<half>();
        LocalTensor<bfloat16_t> outB = inBuf.Get<bfloat16_t>();
        LocalTensor<float> sF = sFBuf.Get<float>();

        if (doLoad) {
            DataCopy(mask64L, mask64Gm[0], kR * 64);
            DataCopy(mask128L, mask128Gm[0], kR * 128);
        }
        Duplicate(onesL, 1.0f, 64);
        Duplicate(zeroL, static_cast<bfloat16_t>(0.0f), kR * 64);
        TEventID evInit = pipe.AllocEventID<HardEvent::MTE2_V>();
        SetFlag<HardEvent::MTE2_V>(evInit);
        WaitFlag<HardEvent::MTE2_V>(evInit);

        // 3 管环双缓冲（inBuf 内就地写回 P）：每 head 6 次同步
        TEventID evLd[2], evSt[2], evFr[2];
        for (int32_t b = 0; b < 2; ++b) {
            evLd[b] = pipe.AllocEventID<HardEvent::MTE2_V>();
            evSt[b] = pipe.AllocEventID<HardEvent::V_MTE3>();
            evFr[b] = pipe.AllocEventID<HardEvent::MTE3_MTE2>();
        }
        SetFlag<HardEvent::MTE3_MTE2>(evFr[0]);
        SetFlag<HardEvent::MTE3_MTE2>(evFr[1]);

        for (int32_t t = 0; t < nTasks; ++t) {
            const int32_t slot = t;
            if (doQk) {
                CrossCoreWaitFlag(static_cast<uint16_t>(slot));
            }
            const int32_t L = taskLen[t];
            const int32_t rows1 = (L < kR) ? L : kR;
            const int32_t rows2 = (L > kR) ? (L - kR) : 0;
            const bool twoHalf = rows2 > 0;
            __gm__ uint8_t *ws = wsRoot + static_cast<int64_t>(blk) * tilingData.wsPerBlock +
                                 static_cast<int64_t>(slot) * slotBytes;
            GlobalTensor<half> sGm;
            sGm.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(ws));
            GlobalTensor<bfloat16_t> pGm;
            pGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(ws + tilingData.wsP));

            int32_t hIter = 0;
            for (int32_t lh = sub; lh < kBatchA; lh += 2, ++hIter) {
                const int64_t off = static_cast<int64_t>(lh) * kHeadElems;
                const int32_t b = hIter & 1;
                LocalTensor<half> sT = inH[b * kHeadElems];
                LocalTensor<bfloat16_t> pTop = outB[b * kHeadElems];
                LocalTensor<bfloat16_t> pBot = outB[b * kHeadElems + kR * 64];

                WaitFlag<HardEvent::MTE3_MTE2>(evFr[b]);
                if (doLoad) {
                    // 仅搬有效行：top 只取每行左 64 列（causal），bottom 连续 rows2 行
                    DataCopyParams tl{static_cast<uint16_t>(rows1), 4, 4, 4};
                    DataCopy(sT, sGm[off], tl);
                    if (twoHalf) {
                        DataCopy(sT[kR * kT], sGm[off + kR * kT], rows2 * 128);
                    }
                }
                SetFlag<HardEvent::MTE2_V>(evLd[b]);

                WaitFlag<HardEvent::MTE2_V>(evLd[b]);
                if (doSmApi) {
                    Cast(sF, sT, RoundMode::CAST_NONE, 64, rows1, UnaryRepeatParams(1, 1, 8, 8));
                    PipeBarrier<PIPE_V>();
                    PaSoftmax64(sF, partL, statL, brcL, onesL, pTop, mask64L, rows1);
                    if (twoHalf) {
                        Cast(sF, sT[kR * kT], RoundMode::CAST_NONE, rows2 * 128);
                        PipeBarrier<PIPE_V>();
                        PaSoftmax128(sF, tmp64L, partL, statL, brcL, onesL, pBot, mask128L,
                                     rows2);
                    }
                }
                SetFlag<HardEvent::V_MTE3>(evSt[b]);

                WaitFlag<HardEvent::V_MTE3>(evSt[b]);
                if (doStore) {
                    DataCopyParams sp{static_cast<uint16_t>(rows1), 4, 0, 4};
                    DataCopy(pGm[off], pTop, sp);
                    DataCopy(pGm[off + 64], zeroL, sp);
                    if (twoHalf) {
                        DataCopyParams spb{static_cast<uint16_t>(rows2), 8, 0, 0};
                        DataCopy(pGm[off + kR * kT], pBot, spb);
                    }
                }
                SetFlag<HardEvent::MTE3_MTE2>(evFr[b]);
            }
            if (doQk) {
                CrossCoreSetFlag<0x2, PIPE_MTE3>(static_cast<uint16_t>(8 + slot));
            }
        }
        WaitFlag<HardEvent::MTE3_MTE2>(evFr[0]);
        WaitFlag<HardEvent::MTE3_MTE2>(evFr[1]);
    }
}
