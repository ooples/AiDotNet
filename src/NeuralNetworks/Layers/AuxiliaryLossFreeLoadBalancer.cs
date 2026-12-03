using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// The routing-bias arithmetic of auxiliary-loss-free load balancing, shared by mixture-of-experts layers.
/// </summary>
/// <remarks>
/// <para>
/// DeepSeek-AI, "DeepSeek-V3 Technical Report" (arXiv:2412.19437), Section 2.1.2: each expert i has a bias b_i
/// that is added to its affinity score s_i only to pick the top-K experts; the gating values that weight the
/// chosen experts' outputs are still derived from the unbiased s_i. At the end of each training step,
/// <c>b_i ← b_i + γ · sign(meanLoad − load_i)</c>, where load_i is the number of tokens routed to expert i in the
/// step, so overloaded experts are pushed down and underloaded ones pulled up.
/// </para>
/// <para>
/// Both operations are pure <see cref="IEngine"/> tensor ops recorded outside the gradient tape: the selection
/// scores only feed a top-K index choice, and the bias is persistent non-trainable state. The in-place update is
/// GraphMode-aware, so a compiled training step replays it every step, as batch-normalization running statistics
/// are.
/// </para>
/// </remarks>
internal static class AuxiliaryLossFreeLoadBalancer
{
    /// <summary>The routing-bias update speed DeepSeek-V3 trains with (γ = 0.001).</summary>
    internal const double DefaultUpdateRate = 0.001;

    /// <summary>
    /// Returns the scores used only to choose experts: <c>affinity + bias</c>, broadcast over the batch.
    /// </summary>
    /// <param name="engine">The engine.</param>
    /// <param name="affinities">Routing affinities, [batch, numExperts].</param>
    /// <param name="bias">The per-expert routing bias, [numExperts].</param>
    /// <returns>The biased selection scores, [batch, numExperts], detached from the tape.</returns>
    internal static Tensor<T> SelectionScores<T>(IEngine engine, Tensor<T> affinities, Tensor<T> bias)
    {
        if (engine is null) throw new ArgumentNullException(nameof(engine));
        if (affinities is null) throw new ArgumentNullException(nameof(affinities));
        if (bias is null) throw new ArgumentNullException(nameof(bias));
        if (affinities.Rank != 2 || bias.Length != affinities.Shape[1])
        {
            throw new ArgumentException(
                $"Routing bias has {bias.Length} values for affinities of shape [{string.Join(", ", affinities.Shape.ToArray())}].");
        }

        using (new NoGradScope<T>())
        {
            var row = engine.Reshape(bias, new[] { 1, bias.Length });
            return engine.TensorAdd(affinities, engine.TensorBroadcastTo(row, affinities._shape));
        }
    }

    /// <summary>
    /// Applies one bias step from a top-K selection mask: <c>bias_i += rate · sign(meanLoad − load_i)</c>.
    /// </summary>
    /// <param name="engine">The engine.</param>
    /// <param name="bias">The per-expert routing bias, [numExperts], updated in place.</param>
    /// <param name="selectionMask">1 where a token was routed to an expert, else 0, [batch, numExperts].</param>
    /// <param name="rate">The update speed γ (finite, non-negative).</param>
    internal static void UpdateBias<T>(IEngine engine, Tensor<T> bias, Tensor<T> selectionMask, double rate)
    {
        if (engine is null) throw new ArgumentNullException(nameof(engine));
        if (bias is null) throw new ArgumentNullException(nameof(bias));
        if (selectionMask is null) throw new ArgumentNullException(nameof(selectionMask));
        if (double.IsNaN(rate) || double.IsInfinity(rate) || rate < 0)
            throw new ArgumentOutOfRangeException(nameof(rate), rate, "The routing-bias update rate must be finite and non-negative.");
        if (selectionMask.Rank != 2 || selectionMask.Shape[1] != bias.Length)
        {
            throw new ArgumentException(
                $"Selection mask of shape [{string.Join(", ", selectionMask.Shape.ToArray())}] does not match {bias.Length} experts.");
        }

        if (rate == 0) return;

        var numOps = MathHelper.GetNumericOperations<T>();
        int numExperts = bias.Length;
        using (new NoGradScope<T>())
        {
            var load = engine.ReduceSum(selectionMask, new[] { 0 }, keepDims: false);
            var total = engine.ReduceSum(engine.Reshape(load, new[] { 1, numExperts }), new[] { 1 }, keepDims: true);
            var mean = engine.TensorMultiplyScalar(total, numOps.FromDouble(1.0 / numExperts));
            var meanPerExpert = engine.Reshape(
                engine.TensorBroadcastTo(mean, new[] { 1, numExperts }), new[] { numExperts });
            var direction = engine.TensorSign(engine.TensorSubtract(meanPerExpert, load));
            engine.TensorAddInPlace(bias, engine.TensorMultiplyScalar(direction, numOps.FromDouble(rate)));
        }
    }
}
