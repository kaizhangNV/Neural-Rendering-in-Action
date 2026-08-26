#language slang 2026

module types;

namespace nrc
{
    // GPU record flags. Names replace the raw masks used by pass code while
    // preserving the existing packed representation.
    public static const uint kTrainingRecordValid = 0x1u;
    public static const uint kTrainingRecordUnbiasedRr = 0x2u;
    public static const uint kTrainingRecordVertexIndexMask = 0x3Fu;
    public static const uint kTrainingRecordVertexIndexShift = 2u;
    public static const uint kTrainingRecordSuffixTerminated = 0x100u;

    public static const int kMaxPendingTrainingRecords = 8;

    // Semantic features shared by record construction and the network facade.
    // Directions use the existing normalized spherical representation so
    // converting a GPU record to this type is lossless.
    public struct NrcVertexFeatures
    {
        public float3 position;
        public float2 viewDirSph;
        public float2 normalSph;
        public float roughness;
        public float3 diffuseAlbedo;
        public float3 specularAlbedo;
    }

    // Buffer-facing training record. Field order and types are a frozen host
    // ABI: the natural/scalar layout stride is 140 bytes.
    public struct TrainingRecord
    {
        public float3 position;
        public float2 viewDirSph;
        public float2 normalSph;
        public float roughness;
        public float3 diffuseAlbedo;
        public float3 specularAlbedo;

        public float3 suffixDirect;
        public float3 suffixThroughput;

        public float3 suffixEndPosition;
        public float2 suffixEndViewDirSph;
        public float2 suffixEndNormalSph;
        public float suffixEndRoughness;
        public float3 suffixEndDiffuse;
        public float3 suffixEndSpecular;

        public uint flags;

        public NrcVertexFeatures getStartFeatures()
        {
            NrcVertexFeatures result;
            result.position = position;
            result.viewDirSph = viewDirSph;
            result.normalSph = normalSph;
            result.roughness = roughness;
            result.diffuseAlbedo = diffuseAlbedo;
            result.specularAlbedo = specularAlbedo;
            return result;
        }

        public NrcVertexFeatures getEndFeatures()
        {
            NrcVertexFeatures result;
            result.position = suffixEndPosition;
            result.viewDirSph = suffixEndViewDirSph;
            result.normalSph = suffixEndNormalSph;
            result.roughness = suffixEndRoughness;
            result.diffuseAlbedo = suffixEndDiffuse;
            result.specularAlbedo = suffixEndSpecular;
            return result;
        }

        public bool isValid()
        {
            return (flags & kTrainingRecordValid) != 0u;
        }

        public bool isUnbiasedRr()
        {
            return (flags & kTrainingRecordUnbiasedRr) != 0u;
        }

        public bool isSuffixTerminated()
        {
            return (flags & kTrainingRecordSuffixTerminated) != 0u;
        }
    }

    // Buffer-facing query record. Field order and types are a frozen host ABI:
    // the natural/scalar layout stride is 80 bytes.
    public struct QueryRecord
    {
        public float3 position;
        public float2 viewDirSph;
        public float2 normalSph;
        public float roughness;
        public float3 diffuseAlbedo;
        public float3 specularAlbedo;
        public uint pixelIdx;
        public float3 pathThroughput;
        public float _pad0;
        public float _pad1;

        public NrcVertexFeatures getFeatures()
        {
            NrcVertexFeatures result;
            result.position = position;
            result.viewDirSph = viewDirSph;
            result.normalSph = normalSph;
            result.roughness = roughness;
            result.diffuseAlbedo = diffuseAlbedo;
            result.specularAlbedo = specularAlbedo;
            return result;
        }
    }

    // Ray-generation state that has not yet been completed into a GPU record.
    // This type is local path state and is not part of the host ABI.
    public struct PendingTrainingRecord
    {
        public NrcVertexFeatures features;
        public float3 suffixDirect;
        public float3 startThroughputEye;
        public uint vertexIndex;
    }

    public struct TrainingSample
    {
        public NrcVertexFeatures features;
        public float3 target;
    }

    public TrainingSample makeTrainingSample(
        NrcVertexFeatures features,
        float3 target)
    {
        TrainingSample sample;
        sample.features = features;
        sample.target = target;
        return sample;
    }
}
