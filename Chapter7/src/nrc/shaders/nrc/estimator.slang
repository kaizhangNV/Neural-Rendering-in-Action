#language slang 2026

module estimator;

import nrc.types;

namespace nrc
{
    internal static const float kSpreadThreshold = 0.01;

    // These helpers intentionally preserve Chapter 7's existing estimator
    // formulas and call timing; this module split is not an algorithm change.
    public float spreadContribution(
        float segmentLength,
        float pdf,
        float cosTheta)
    {
        if(pdf > 1e20)
        {
            return 0.0;
        }
        float denominator = max(pdf * max(cosTheta, 1e-3), 1e-8);
        return sqrt(segmentLength * segmentLength / denominator);
    }

    public bool spreadExceeds(float spreadSqrtSum, float primaryFootprint)
    {
        float spread = spreadSqrtSum * spreadSqrtSum;
        return spread > kSpreadThreshold * primaryFootprint;
    }

    public bool isTrainingRay(uint2 pixel, uint frameIndex, uint threshold)
    {
        uint hash = pixel.x * 1973u + pixel.y * 9277u + frameIndex * 26699u;
        hash = (hash ^ (hash >> 16)) * 0x85ebca6bu;
        hash = (hash ^ (hash >> 13)) * 0xc2b2ae35u;
        hash = hash ^ (hash >> 16);
        return hash < threshold;
    }

    public bool isTrainingRay(uint pixelIndex, uint frameIndex, uint threshold)
    {
        uint hash = pixelIndex * 2654435761u + frameIndex * 26699u;
        hash = (hash ^ (hash >> 16)) * 0x85ebca6bu;
        hash = (hash ^ (hash >> 13)) * 0xc2b2ae35u;
        hash = hash ^ (hash >> 16);
        return hash < threshold;
    }

    public bool isUnbiasedRrPath(uint pixelIndex, uint frameIndex)
    {
        uint hash = pixelIndex * 0x9E3779B9u + frameIndex * 0x85EBCA6Bu;
        hash = (hash ^ (hash >> 16)) * 0xc2b2ae35u;
        hash = (hash ^ (hash >> 13)) * 0x27d4eb2du;
        hash = hash ^ (hash >> 16);
        return (hash & 0xFu) == 0u;
    }

    public QueryRecord makeQueryRecord(
        NrcVertexFeatures features,
        uint pixelIndex,
        float3 pathThroughput)
    {
        QueryRecord record;
        record.position = features.position;
        record.viewDirSph = features.viewDirSph;
        record.normalSph = features.normalSph;
        record.roughness = features.roughness;
        record.diffuseAlbedo = features.diffuseAlbedo;
        record.specularAlbedo = features.specularAlbedo;
        record.pixelIdx = pixelIndex;
        record.pathThroughput = pathThroughput;
        record._pad0 = 0.0;
        record._pad1 = 0.0;
        return record;
    }

    public PendingTrainingRecord makePendingTrainingRecord(
        NrcVertexFeatures features,
        float3 startThroughputEye,
        uint vertexIndex)
    {
        PendingTrainingRecord record;
        record.features = features;
        record.suffixDirect = float3(0);
        record.startThroughputEye = startThroughputEye;
        record.vertexIndex = vertexIndex;
        return record;
    }

    public TrainingRecord completeTrainingRecord(
        PendingTrainingRecord pending,
        NrcVertexFeatures suffixEndFeatures,
        float3 suffixEndThroughputEye,
        bool isUnbiasedRr,
        bool suffixTerminated)
    {
        TrainingRecord record;
        record.position = pending.features.position;
        record.viewDirSph = pending.features.viewDirSph;
        record.normalSph = pending.features.normalSph;
        record.roughness = pending.features.roughness;
        record.diffuseAlbedo = pending.features.diffuseAlbedo;
        record.specularAlbedo = pending.features.specularAlbedo;
        record.suffixDirect = pending.suffixDirect;
        record.suffixThroughput = suffixEndThroughputEye
            / max(pending.startThroughputEye, float3(1e-6));
        record.suffixEndPosition = suffixEndFeatures.position;
        record.suffixEndViewDirSph = suffixEndFeatures.viewDirSph;
        record.suffixEndNormalSph = suffixEndFeatures.normalSph;
        record.suffixEndRoughness = suffixEndFeatures.roughness;
        record.suffixEndDiffuse = suffixEndFeatures.diffuseAlbedo;
        record.suffixEndSpecular = suffixEndFeatures.specularAlbedo;
        record.flags = kTrainingRecordValid
            | (isUnbiasedRr ? kTrainingRecordUnbiasedRr : 0u)
            | ((pending.vertexIndex & kTrainingRecordVertexIndexMask)
                << kTrainingRecordVertexIndexShift)
            | (suffixTerminated ? kTrainingRecordSuffixTerminated : 0u);
        return record;
    }
}
