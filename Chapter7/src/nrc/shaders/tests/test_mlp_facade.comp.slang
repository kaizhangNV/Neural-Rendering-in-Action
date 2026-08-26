// Compile-only sanity check for the NRC Slang modules. This does not run; it
// ensures the semantic types, estimator helpers, and RTXNS facades instantiate
// together under the same Slang compiler used by the production shaders.
//
// Build target: nrc_shader_compile_test in src/nrc/CMakeLists.txt.

import nrc.types;
import nrc.features;
import nrc.estimator;
import nrc.network;
import nrc.network.training;

[[vk::binding(0, 0)]] ByteAddressBuffer   g_weights;
[[vk::binding(1, 0)]] RWByteAddressBuffer g_derivatives;
[[vk::binding(2, 0)]] RWByteAddressBuffer g_image;

// Push-constants for the per-layer offsets.
struct Pc {
    uint matrixOffset[nrc::kNetworkLayerCount];
    uint biasOffset  [nrc::kNetworkLayerCount];
};
[[vk::push_constant]] Pc pc;

[shader("compute")]
[numthreads(32, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    nrc::NrcVertexFeatures features = nrc::makeVertexFeatures(
        float3(tid.x, 1.0, 2.0),
        float3(0.0, 0.0, 1.0),
        float3(0.0, 1.0, 0.0),
        0.5,
        float3(0.5),
        float3(0.04));

    nrc::QueryRecord query = nrc::makeQueryRecord(features, tid.x, float3(1.0));
    nrc::PendingTrainingRecord pending = nrc::makePendingTrainingRecord(
        features, float3(1.0), 0u);
    nrc::TrainingRecord record = nrc::completeTrainingRecord(
        pending, features, float3(1.0), false, false);
    float spread = nrc::spreadContribution(1.0, 0.5, 0.75);

    // Inference path
    float3 radiance = nrc::infer(
        g_weights, pc.matrixOffset, pc.biasOffset, query.getFeatures());

    // Training forward path
    float3 forwardOutput = nrc::trainForward(
        g_weights,
        g_derivatives,
        pc.matrixOffset,
        pc.biasOffset,
        record.getStartFeatures());

    // Synthesize an upstream gradient and backprop it.
    nrc::trainBackward(
        g_weights,
        g_derivatives,
        pc.matrixOffset,
        pc.biasOffset,
        record.getStartFeatures(),
        float3(0.01));

    // Sink module results so they are not dead-code-eliminated.
    g_image.Store<float3>(
        tid.x * 12,
        radiance + forwardOutput * 0.001 + spread * 0.0001);
}
