// Training compute pass (Task 11c).
//
// For each TrainingRecord with a valid target (from Task 11b):
//  1. Run MLP forward with the *primary* weights at v0 features.
//  2. Compute the relative-L2 loss gradient against the target radiance:
//        L = ((pred - target)^2) / (stop_grad(pred)^2 + eps)
//     The output activation is linear.
//     So we provide the gradient w.r.t. the MLP's *output* (pred), and
//     autodiff cascades the chain rule through the linear output, ReLUs,
//     and LinearOps.
//  3. Call nrc::trainBackward(upstreamGradient = dL/d(pred)) to atomically
//     accumulate derivatives into g_gradients.
//
// Descriptor set 0:
//   binding 0 : RWStructuredBuffer<TrainingRecord> g_trainingRecords
//   binding 1 : RWStructuredBuffer<uint>           g_trainingCount
//   binding 2 : RWStructuredBuffer<float4>         g_trainingTargets
//   binding 3 : ByteAddressBuffer                  g_primaryWeights
//   binding 4 : RWByteAddressBuffer                g_gradients

import nrc.types;
import nrc.network;
import nrc.network.training;

[[vk::binding(0, 0)]] RWStructuredBuffer<nrc::TrainingRecord> g_trainingRecords;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint>           g_trainingCount;
[[vk::binding(2, 0)]] RWStructuredBuffer<float4>         g_trainingTargets;
[[vk::binding(3, 0)]] ByteAddressBuffer                  g_primaryWeights;
[[vk::binding(4, 0)]] RWByteAddressBuffer                g_gradients;

// §3 (Task 3): 4 Adam steps/frame, each seeing a disjoint 16384-record slice
// of the 65536-record pool shuffled by the Knuth LCG constant 2654435761u.
// pc.stepIdx is 0..3; pc.recordCount is the actual number of records emitted
// by ray-gen this frame (host reads it back from g_trainingCount[0] one frame
// late — one frame of staleness is acceptable). When recordCount < 65536,
// the modulo wraps and the 4 steps will partially overlap — acceptable per
// spec §3.
struct Pc {
    uint matrixOffset[nrc::kNetworkLayerCount];
    uint biasOffset  [nrc::kNetworkLayerCount];
    uint maxRecords;     // buffer capacity (== trainingRecordsPerFrame == 65536)
    float lossScale;     // scales gradient (acts like inverse learning rate)
    uint stepIdx;        // 0..adamStepsPerFrame-1
    uint recordCount;    // live record count this frame (for LCG modulo)
};
[[vk::push_constant]] Pc pc;

static const uint kNrcRecordsPerBatch = 16384u;
static const uint kNrcLcgMultiplier   = 2654435761u;  // Knuth

[shader("compute")]
[numthreads(128, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
    // Each Adam step dispatches kNrcRecordsPerBatch threads (16384) — thread
    // tid.x in [0, 16384). Early-out on the padding threads in the final
    // workgroup (16384 % 128 == 0, so none today, but guard defensively).
    if (tid.x >= kNrcRecordsPerBatch) return;

    uint nRec = min(g_trainingCount[0], pc.maxRecords);
    if (nRec == 0u) return;

    // Disjoint LCG slice: different stepIdx → different starting offset.
    uint shuffled = ((tid.x + pc.stepIdx * kNrcRecordsPerBatch) * kNrcLcgMultiplier) % nRec;
    if (shuffled >= pc.maxRecords) return;  // buffer-capacity guard

    nrc::TrainingRecord r = g_trainingRecords[shuffled];
    if (!r.isValid()) return;
    uint idx = shuffled;  // for trainingTargets indexing below

    float4 target4 = g_trainingTargets[idx];
    if (target4.w == 0.0) return;  // record had no valid target

    nrc::TrainingSample sample = nrc::makeTrainingSample(
        r.getStartFeatures(), target4.xyz);

    // Forward pass with primary weights.
    float3 pred = nrc::trainForward(
        g_primaryWeights, g_gradients,
        pc.matrixOffset, pc.biasOffset, sample.features);

    // relative-L2 with shared luminance normalizer (paper eq. 5).
    // Paper: L = ||pred - target||^2 / (sg(Y(pred))^2 + eps)
    //   where Y(rgb) = 0.2126*r + 0.7152*g + 0.0722*b  (Rec.709 luminance)
    //   and sg(.) is stop-gradient (treat as constant during backprop).
    // We compute Y(max(pred, 0)) here. That matters for untrained
    // linear-output networks: negative channels should not create a large
    // denominator that weakens the first useful gradient.
    // dL/d(pred_c) = 2 * (pred_c - target_c) / (sg(Y(max(pred,0)))^2 + eps)
    // All channels share the scalar denominator — paper says this is
    // important for photometrically-correct gradient weighting.
    const float kEps = 1e-2;
    float3 predNonNegative = max(pred, float3(0));
    float Ypred = dot(float3(0.299, 0.587, 0.114), predNonNegative);
    float denom = Ypred * Ypred + kEps;
    float3 dLdPred = 2.0 * (pred - sample.target) / denom;

    // Apply loss scale (a common NRC technique — scaling the gradient stably
    // across fp16 dynamic range).
    dLdPred *= pc.lossScale;

    // Clamp gradient to prevent divergence.
    dLdPred = clamp(dLdPred, -1e3, 1e3);

    nrc::trainBackward(
        g_primaryWeights, g_gradients,
        pc.matrixOffset, pc.biasOffset, sample.features, dLdPred);
}
