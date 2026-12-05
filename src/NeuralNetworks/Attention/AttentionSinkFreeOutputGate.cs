using AiDotNet.Tensors.Engines;

namespace AiDotNet.NeuralNetworks.Attention;

/// <summary>
/// The attention-sink-free output gate shared by every attention layer that exposes
/// <c>UseAttentionSinkFreeSigmoidGate</c>.
/// </summary>
/// <remarks>
/// <para>
/// Qiu et al., "Gated Attention for Large Language Models: Non-linearity, Sparsity, and Attention-Sink-Free"
/// (NeurIPS 2025, arXiv:2505.06708) compare gating positions and forms and find the best variant to be G1: an
/// elementwise, head-specific sigmoid gate on the scaled-dot-product-attention output, before the output
/// projection, computed from the layer's (pre-normalized) input hidden state:
/// <code>
///   Y' = Y ⊙ sigmoid(X · W_θ)        Y: [N, H·d_head]   X: [N, D]   W_θ: [D, H·d_head]
/// </code>
/// The gate adds a non-linearity between the value and output projections (which are otherwise a low-rank linear
/// map) and a query-dependent sparse modulation of each head's output, which the paper reports removes the
/// "attention sink" on the first token.
/// </para>
/// <para>
/// Each layer owns its gate weights (their lifetime, lazy allocation and persistence follow that layer's
/// conventions); the gate arithmetic lives only here, so all the layers compute exactly the same function. Every
/// step is an <see cref="IEngine"/> tensor op, so the gradient tape differentiates through it with no manual
/// backward.
/// </para>
/// </remarks>
internal static class AttentionSinkFreeOutputGate
{
    /// <summary>The layer-metadata key under which a layer records that its gate is enabled.</summary>
    internal const string MetadataKey = "UseAttentionSinkFreeSigmoidGate";


    /// <summary>
    /// Returns <c>attentionOutput ⊙ sigmoid(gateInput · gateWeights [+ gateBias])</c>.
    /// </summary>
    /// <param name="engine">The engine that records the ops.</param>
    /// <param name="attentionOutput">The per-head attention read-out, flattened to [N, H·d_head].</param>
    /// <param name="gateInput">The layer's input hidden state X, flattened to [N, D].</param>
    /// <param name="gateWeights">W_θ, [D, H·d_head].</param>
    /// <param name="gateBias">An optional [H·d_head] bias added before the sigmoid.</param>
    /// <returns>The gated read-out, [N, H·d_head]; each element has magnitude at most that of the ungated one.</returns>
    internal static Tensor<T> Apply<T>(
        IEngine engine,
        Tensor<T> attentionOutput,
        Tensor<T> gateInput,
        Tensor<T> gateWeights,
        Tensor<T>? gateBias = null)
    {
        if (engine is null) throw new ArgumentNullException(nameof(engine));
        if (attentionOutput is null) throw new ArgumentNullException(nameof(attentionOutput));
        if (gateInput is null) throw new ArgumentNullException(nameof(gateInput));
        if (gateWeights is null) throw new ArgumentNullException(nameof(gateWeights));
        if (attentionOutput.Rank != 2 || gateInput.Rank != 2 || gateWeights.Rank != 2)
        {
            throw new ArgumentException(
                "The attention output gate expects rank-2 [N, F] read-out, [N, D] input and [D, F] weights.");
        }

        int rows = attentionOutput.Shape[0];
        int width = attentionOutput.Shape[1];
        if (gateInput.Shape[0] != rows || gateWeights.Shape[0] != gateInput.Shape[1] || gateWeights.Shape[1] != width)
        {
            throw new ArgumentException(
                $"Attention output gate shape mismatch: read-out [{rows}, {width}], input "
                + $"[{gateInput.Shape[0]}, {gateInput.Shape[1]}], weights [{gateWeights.Shape[0]}, {gateWeights.Shape[1]}].");
        }

        var logits = engine.TensorMatMul(gateInput, gateWeights);
        if (gateBias is not null)
        {
            if (gateBias.Length != width)
                throw new ArgumentException($"Gate bias has {gateBias.Length} values; expected {width}.", nameof(gateBias));
            var bias = engine.TensorBroadcastTo(engine.Reshape(gateBias, new[] { 1, width }), new[] { rows, width });
            logits = engine.TensorAdd(logits, bias);
        }

        return engine.TensorMultiply(attentionOutput, engine.Sigmoid(logits));
    }
}

/// <summary>
/// Implemented by the attention layers that carry the attention-sink-free output gate, so persistence and cloning
/// can restore the post-construction flag without knowing each layer type.
/// </summary>
internal interface IAttentionSinkFreeGatedLayer
{
    /// <summary>Gets or sets whether the layer applies <see cref="AttentionSinkFreeOutputGate"/>.</summary>
    bool UseAttentionSinkFreeSigmoidGate { get; set; }
}
