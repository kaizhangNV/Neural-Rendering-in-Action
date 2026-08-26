// NRC compatibility adapter for the inherited path-tracing shader.
//
// This is intentionally the only NRC-local textual include. The renderer's
// material system is preprocessor-configured, whereas imported Slang modules
// have isolated preprocessor state. Keep renderer types on the caller side and
// pass semantic NRC values through this narrow boundary.

#ifndef NRC_RENDERER_ADAPTER_H_SLANG
#define NRC_RENDERER_ADAPTER_H_SLANG

import nrc.types;
import nrc.features;
import nrc.estimator;

// Descriptor set 3 is a frozen host ABI (see nrc_pass.cpp).
[[vk::binding(0, 3)]] RWStructuredBuffer<nrc::TrainingRecord> g_trainingRecords;
[[vk::binding(1, 3)]] RWStructuredBuffer<nrc::QueryRecord> g_queryRecords;
[[vk::binding(2, 3)]] RWStructuredBuffer<uint> g_trainingCount;
[[vk::binding(3, 3)]] RWStructuredBuffer<uint> g_queryCount;
[[vk::binding(4, 3)]] RWStructuredBuffer<float4> g_nrcContrib;
[[vk::binding(5, 3)]] RWStructuredBuffer<float4> g_pathPrefix;

void nrcEmitQuery(
    nrc::NrcVertexFeatures features,
    uint pixelIndex,
    float3 pathThroughput,
    uint capacity)
{
    uint index;
    InterlockedAdd(g_queryCount[0], 1u, index);
    if(index >= capacity)
    {
        return;
    }

    g_queryRecords[index] = nrc::makeQueryRecord(
        features, pixelIndex, pathThroughput);
}

void nrcEmitTrainingStack(
    nrc::PendingTrainingRecord stack[nrc::kMaxPendingTrainingRecords],
    int stackSize,
    nrc::NrcVertexFeatures suffixEndFeatures,
    float3 suffixEndThroughputEye,
    bool isUnbiasedRr,
    bool suffixTerminated,
    uint capacity)
{
    if(stackSize <= 0)
    {
        return;
    }

    [loop]
    for(int stackIndex = 0; stackIndex < stackSize; ++stackIndex)
    {
        uint recordIndex;
        InterlockedAdd(g_trainingCount[0], 1u, recordIndex);
        if(recordIndex >= capacity)
        {
            continue;
        }

        g_trainingRecords[recordIndex] = nrc::completeTrainingRecord(
            stack[stackIndex],
            suffixEndFeatures,
            suffixEndThroughputEye,
            isUnbiasedRr,
            suffixTerminated);
    }
}

#endif // NRC_RENDERER_ADAPTER_H_SLANG
