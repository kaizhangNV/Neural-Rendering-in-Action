#language slang 2026

module training;

import nrc.types;
import nrc.features;
import nrc.network;
import MLP;
import Activation;
import CooperativeVectorFunctions;
import CooperativeVectorAutoDiff;

namespace nrc
{
    internal CoopVec<float16_t, kNetworkInputCount> toTrainingInput(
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

    internal float3 fromTrainingOutput(
        CoopVec<float16_t, kNetworkOutputCount> output)
    {
        return float3(float(output[0]), float(output[1]), float(output[2]));
    }

    internal CoopVec<float16_t, kNetworkOutputCount> toTrainingGradient(
        float3 upstreamGradient)
    {
        var gradient = CoopVec<float16_t, kNetworkOutputCount>(float16_t(0));
        gradient[0] = float16_t(upstreamGradient.x);
        gradient[1] = float16_t(upstreamGradient.y);
        gradient[2] = float16_t(upstreamGradient.z);
        return gradient;
    }

    // Keep the factories local to the training module. This avoids exposing
    // RTXNS activation or cooperative-vector types through the public facade.
    internal rtxns::mlp::ReLUAct<float16_t, kNetworkHiddenCount>
    makeTrainingRelu()
    {
        rtxns::mlp::ReLUAct<float16_t, kNetworkHiddenCount> activation;
        return activation;
    }

    internal rtxns::mlp::LinearAct<float16_t, kNetworkOutputCount>
    makeTrainingLinear()
    {
        rtxns::mlp::LinearAct<float16_t, kNetworkOutputCount> activation =
            rtxns::mlp::LinearAct<float16_t, kNetworkOutputCount>(float16_t(1.0));
        return activation;
    }

    public float3 trainForward(
        ByteAddressBuffer weights,
        RWByteAddressBuffer derivatives,
        uint matrixOffset[kNetworkLayerCount],
        uint biasOffset[kNetworkLayerCount],
        NrcVertexFeatures features)
    {
        EncodedNrcFeatures encoded = EncodedNrcFeatures::encode(features);
        var input = toTrainingInput(encoded);
        var mlp = rtxns::mlp::TrainingMLP<
            float16_t,
            kNetworkHiddenLayerCount,
            kNetworkInputCount,
            kNetworkHiddenCount,
            kNetworkOutputCount,
            kNetworkMatrixLayout,
            kNetworkComponentType>(
                weights, derivatives, matrixOffset, biasOffset);
        var relu = makeTrainingRelu();
        var linear = makeTrainingLinear();
        return fromTrainingOutput(mlp.forward(input, relu, linear));
    }

    public void trainBackward(
        ByteAddressBuffer weights,
        RWByteAddressBuffer derivatives,
        uint matrixOffset[kNetworkLayerCount],
        uint biasOffset[kNetworkLayerCount],
        NrcVertexFeatures features,
        float3 upstreamGradient)
    {
        EncodedNrcFeatures encoded = EncodedNrcFeatures::encode(features);
        var input = toTrainingInput(encoded);
        var mlp = rtxns::mlp::TrainingMLP<
            float16_t,
            kNetworkHiddenLayerCount,
            kNetworkInputCount,
            kNetworkHiddenCount,
            kNetworkOutputCount,
            kNetworkMatrixLayout,
            kNetworkComponentType>(
                weights, derivatives, matrixOffset, biasOffset);
        var relu = makeTrainingRelu();
        var linear = makeTrainingLinear();
        var gradient = toTrainingGradient(upstreamGradient);
        mlp.backward(input, relu, linear, gradient);
    }
}
