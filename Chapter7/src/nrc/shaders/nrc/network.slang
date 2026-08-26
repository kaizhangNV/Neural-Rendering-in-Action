#language slang 2026

module network;

import nrc.types;
import nrc.features;
import MLP;
import Activation;
import CooperativeVectorFunctions;

namespace nrc
{
    // Keep the configuration in one module so inference and training cannot
    // silently drift apart. The six offset entries describe five hidden
    // layers followed by the output layer.
    public static const int kNetworkInputCount = 64;
    public static const int kNetworkHiddenCount = 64;
    public static const int kNetworkOutputCount = 3;
    public static const int kNetworkHiddenLayerCount = 5;
    public static const int kNetworkLayerCount = kNetworkHiddenLayerCount + 1;
    public static const CoopVecMatrixLayout kNetworkMatrixLayout =
        CoopVecMatrixLayout::TrainingOptimal;
    public static const CoopVecComponentType kNetworkComponentType =
        CoopVecComponentType::Float16;

    internal CoopVec<float16_t, kNetworkInputCount> toNetworkInput(
        EncodedNrcFeatures encoded)
    {
        var input = CoopVec<float16_t, kNetworkInputCount>(float16_t(0));
        [ForceUnroll]
        for(int lane = 0; lane < kNetworkInputCount; ++lane)
        {
            input[lane] = float16_t(encoded.getLane(lane));
        }
        return input;
    }

    internal float3 fromNetworkOutput(
        CoopVec<float16_t, kNetworkOutputCount> output)
    {
        return float3(float(output[0]), float(output[1]), float(output[2]));
    }

    // Keeping each RTXNS activation construction in its own function avoids
    // the adjacent-template-constructor parser issue in Slang 2026.5.
    internal rtxns::mlp::ReLUAct<float16_t, kNetworkHiddenCount>
    makeInferenceRelu()
    {
        rtxns::mlp::ReLUAct<float16_t, kNetworkHiddenCount> activation;
        return activation;
    }

    internal rtxns::mlp::LinearAct<float16_t, kNetworkOutputCount>
    makeInferenceLinear()
    {
        rtxns::mlp::LinearAct<float16_t, kNetworkOutputCount> activation =
            rtxns::mlp::LinearAct<float16_t, kNetworkOutputCount>(float16_t(1.0));
        return activation;
    }

    public float3 infer(
        ByteAddressBuffer weights,
        uint matrixOffset[kNetworkLayerCount],
        uint biasOffset[kNetworkLayerCount],
        NrcVertexFeatures features)
    {
        EncodedNrcFeatures encoded = EncodedNrcFeatures::encode(features);
        var input = toNetworkInput(encoded);
        var mlp = rtxns::mlp::InferenceMLP<
            float16_t,
            kNetworkHiddenLayerCount,
            kNetworkInputCount,
            kNetworkHiddenCount,
            kNetworkOutputCount,
            kNetworkMatrixLayout,
            kNetworkComponentType>(weights, matrixOffset, biasOffset);
        var relu = makeInferenceRelu();
        var linear = makeInferenceLinear();
        var output = mlp.forward(input, relu, linear);
        return max(fromNetworkOutput(output), float3(0));
    }
}
