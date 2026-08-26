#language slang 2026

module features;

import nrc.types;

namespace nrc
{
    internal static const float kPi = 3.14159265;
    internal static const int kFrequencyCount = 12;
    internal static const int kEncodedFeatureCount = 64;

    // Maps a unit direction to normalized spherical (theta, phi).
    internal float2 encodeDirection(float3 direction)
    {
        float3 value = normalize(direction);
        float theta = acos(clamp(value.z, -1.0, 1.0)) * (1.0 / kPi);
        float phi = atan2(value.y, value.x) * (1.0 / (2.0 * kPi)) + 0.5;
        return float2(theta, phi);
    }

    public NrcVertexFeatures makeVertexFeatures(
        float3 position,
        float3 viewDirection,
        float3 normal,
        float roughness,
        float3 diffuseAlbedo,
        float3 specularAlbedo)
    {
        NrcVertexFeatures result;
        result.position = position;
        result.viewDirSph = encodeDirection(viewDirection);
        result.normalSph = encodeDirection(normal);
        result.roughness = roughness;
        result.diffuseAlbedo = diffuseAlbedo;
        result.specularAlbedo = specularAlbedo;
        return result;
    }

    internal float quarticCdf(float value, float inverseRadius)
    {
        float u = value * inverseRadius;
        float u2 = u * u;
        float u4 = u2 * u2;
        return clamp(
            0.9375 * u * (1.0 - (2.0 / 3.0) * u2 + (1.0 / 5.0) * u4) + 0.5,
            0.0,
            1.0);
    }

    internal void encodeOneBlob4(
        float value,
        out float bin0,
        out float bin1,
        out float bin2,
        out float bin3)
    {
        float x = saturate(value);
        bin0 = quarticCdf(0.25 - x, 4.0) - quarticCdf(0.00 - x, 4.0);
        bin1 = quarticCdf(0.50 - x, 4.0) - quarticCdf(0.25 - x, 4.0);
        bin2 = quarticCdf(0.75 - x, 4.0) - quarticCdf(0.50 - x, 4.0);
        bin3 = quarticCdf(1.00 - x, 4.0) - quarticCdf(0.75 - x, 4.0);
    }

    internal void encodeFrequency(float value, out float frequencies[kFrequencyCount])
    {
        float phase = kPi * value;
        float frequency = 1.0;
        [ForceUnroll]
        for(int index = 0; index < kFrequencyCount; ++index)
        {
            frequencies[index] = sin(frequency * phase);
            frequency *= 2.0;
        }
    }

    // Network input storage is deliberately opaque outside this type. The
    // network facade consumes it through getLane(), so pass APIs never expose
    // the implementation's raw 64-element array.
    public struct EncodedNrcFeatures
    {
        private float lanes[kEncodedFeatureCount];

        public float getLane(int index)
        {
            return lanes[index];
        }

        public static EncodedNrcFeatures encode(NrcVertexFeatures features)
        {
            EncodedNrcFeatures result;

            [ForceUnroll]
            for(int index = 0; index < kEncodedFeatureCount; ++index)
            {
                result.lanes[index] = 0.0;
            }

            float frequenciesX[kFrequencyCount];
            float frequenciesY[kFrequencyCount];
            float frequenciesZ[kFrequencyCount];
            encodeFrequency(features.position.x, frequenciesX);
            encodeFrequency(features.position.y, frequenciesY);
            encodeFrequency(features.position.z, frequenciesZ);
            [ForceUnroll]
            for(int index = 0; index < kFrequencyCount; ++index)
            {
                result.lanes[index] = frequenciesX[index];
                result.lanes[12 + index] = frequenciesY[index];
                result.lanes[24 + index] = frequenciesZ[index];
            }

            encodeOneBlob4(
                features.viewDirSph.x,
                result.lanes[36],
                result.lanes[37],
                result.lanes[38],
                result.lanes[39]);
            encodeOneBlob4(
                features.viewDirSph.y,
                result.lanes[40],
                result.lanes[41],
                result.lanes[42],
                result.lanes[43]);
            encodeOneBlob4(
                features.normalSph.x,
                result.lanes[44],
                result.lanes[45],
                result.lanes[46],
                result.lanes[47]);
            encodeOneBlob4(
                features.normalSph.y,
                result.lanes[48],
                result.lanes[49],
                result.lanes[50],
                result.lanes[51]);

            float encodedRoughness = 1.0 - exp(-features.roughness);
            encodeOneBlob4(
                encodedRoughness,
                result.lanes[52],
                result.lanes[53],
                result.lanes[54],
                result.lanes[55]);

            result.lanes[56] = features.diffuseAlbedo.x;
            result.lanes[57] = features.diffuseAlbedo.y;
            result.lanes[58] = features.diffuseAlbedo.z;
            result.lanes[59] = features.specularAlbedo.x;
            result.lanes[60] = features.specularAlbedo.y;
            result.lanes[61] = features.specularAlbedo.z;
            result.lanes[62] = 1.0;
            result.lanes[63] = 1.0;

            return result;
        }
    }
}
