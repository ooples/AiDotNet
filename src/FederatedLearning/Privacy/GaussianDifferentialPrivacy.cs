using AiDotNet.Attributes;
using AiDotNet.Enums;
namespace AiDotNet.FederatedLearning.Privacy;

using System;
using AiDotNet.Extensions;
using AiDotNet.Tensors.Helpers;

/// <summary>
/// Implements differential privacy using the Gaussian mechanism.
/// </summary>
/// <remarks>
/// <para>
/// The layers are treated as one vector: it is clipped to L2 norm C and gets Gaussian noise for sensitivity 2C, the largest
/// distance between two clipped updates. The noise scale is that of the analytic Gaussian mechanism (Balle and Wang 2018),
/// which holds for every positive epsilon.
/// </para>
/// <para>
/// One call is (epsilon, delta)-differentially private for the whole update: replacing it by any other update barely
/// changes the output distribution. This protects one client's update from whoever reads the noisy version. It says
/// nothing about data that also influenced other releases. Repeated calls add up.
/// </para>
/// <para>
/// <b>For Beginners:</b> Random noise hides what one client contributed. Pass a change (new parameters minus old ones),
/// not the parameters themselves: clipping scales whatever you pass down to length C.
/// <list type="bullet">
/// <item><description>Epsilon: smaller means more privacy and more noise.</description></item>
/// <item><description>Delta: a small failure probability, far below one divided by the number of clients.</description></item>
/// </list>
/// With one update and epsilon 1 the noise is much larger than the update itself. Useful models come from averaging the
/// noisy updates of many clients.
/// </para>
/// <para>
/// References: Dwork and Roth (2014), "The Algorithmic Foundations of Differential Privacy"; Balle and Wang (2018),
/// "Improving the Gaussian Mechanism for Differential Privacy".
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for model parameters (e.g., double, float).</typeparam>
[ComponentType(ComponentType.FederatedAggregator)]
[PipelineStage(PipelineStage.Training)]
public class GaussianDifferentialPrivacy<T> : PrivacyMechanismBase<Dictionary<string, T[]>, T>
{
    private readonly object _sync = new object();
    private double _privacyBudgetConsumed;
    private readonly double _clipNorm;
    private readonly Random _random;

    /// <summary>
    /// Initializes a new instance of the <see cref="GaussianDifferentialPrivacy{T}"/> class.
    /// </summary>
    /// <remarks>
    /// <b>For Beginners:</b> Creates a differential privacy mechanism with a specified
    /// gradient clipping threshold.
    ///
    /// Gradient clipping (clipNorm) is crucial for DP:
    /// - Bounds how far two updates can be apart
    /// - Makes noise calibration possible
    /// - Common values: 0.1 - 10.0 depending on model and data
    ///
    /// Lower clipNorm:
    /// - Less noise for the same epsilon
    /// - More aggressive clipping
    /// - May slow convergence
    ///
    /// Higher clipNorm:
    /// - Less clipping
    /// - Faster convergence
    /// - Requires more noise for same privacy
    ///
    /// Recommendations:
    /// - Start with clipNorm = 1.0
    /// - Monitor gradient norms during training
    /// - Adjust based on typical gradient magnitudes
    /// </remarks>
    /// <param name="clipNorm">The maximum L2 norm for gradient clipping (the sensitivity is twice this).</param>
    /// <param name="randomSeed">Optional random seed for reproducibility.</param>
    public GaussianDifferentialPrivacy(double clipNorm = 1.0, int? randomSeed = null)
    {
        if (!DifferentialPrivacyMath.IsPositiveFinite(clipNorm))
        {
            throw new ArgumentException("Clip norm must be positive and finite.", nameof(clipNorm));
        }

        _clipNorm = clipNorm;
        _privacyBudgetConsumed = 0.0;
        _random = randomSeed.HasValue
            ? RandomHelper.CreateSeededRandom(randomSeed.Value)
            : RandomHelper.CreateSecureRandom();
    }

    /// <summary>
    /// Applies differential privacy to model parameters by adding calibrated Gaussian noise.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The update is clipped to the clip norm C, then every value gets independent noise from N(0, s^2) with
    /// s = 2C * z, where z is the smallest noise multiplier that satisfies (epsilon, delta). For C = 1, epsilon = 1 and
    /// delta = 1e-5, z is 3.73 and s is 7.46.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> Each call spends epsilon, and <see cref="GetPrivacyBudgetConsumed"/> adds the calls up. For
    /// many calls an <see cref="Accounting.RdpPrivacyAccountant"/> proves a smaller total.
    /// </para>
    /// </remarks>
    /// <param name="model">The model parameters to add noise to.</param>
    /// <param name="epsilon">Privacy budget for this operation (smaller = more private).</param>
    /// <param name="delta">Failure probability (typically 1e-5 or smaller).</param>
    /// <returns>The model with differential privacy applied.</returns>
    public override Dictionary<string, T[]> ApplyPrivacy(Dictionary<string, T[]> model, double epsilon, double delta)
    {
        if (model == null || model.Count == 0)
        {
            throw new ArgumentException("Model cannot be null or empty.", nameof(model));
        }

        GaussianMechanism<T>.ValidateBudget(epsilon, delta);

        // All layers form one vector: the clip norm bounds the whole update, not each layer.
        var flat = Vector<T>.Wrap(model.Values.SelectMany(layer => layer).ToArray());
        var clipped = GaussianMechanism<T>.Clip(flat, _clipNorm);
        Vector<T> noisy;
        lock (_sync)
        {
            noisy = GaussianMechanism<T>.AddNoise(
                clipped, GaussianMechanism<T>.ReplacementSensitivity(_clipNorm), epsilon, delta, _random);
            _privacyBudgetConsumed += epsilon;
        }

        var noisyModel = new Dictionary<string, T[]>(model.Count);
        int offset = 0;
        foreach (var layer in model)
        {
            noisyModel[layer.Key] = noisy.AsSpan().Slice(offset, layer.Value.Length).ToArray();
            offset += layer.Value.Length;
        }

        return noisyModel;
    }

    /// <summary>
    /// Gets the total privacy budget consumed so far.
    /// </summary>
    /// <remarks>
    /// <b>For Beginners:</b> Returns how much privacy budget has been used up.
    /// Privacy budget is cumulative - once spent, it's gone.
    ///
    /// For example:
    /// - Round 1: ε = 0.5 consumed, total = 0.5
    /// - Round 2: ε = 0.5 consumed, total = 1.0
    /// - Round 3: ε = 0.5 consumed, total = 1.5
    ///
    /// If you started with total budget 10.0, you have 8.5 remaining.
    ///
    /// This is basic composition: the deltas of the calls add up as well. Rényi accounting proves a smaller total.
    /// </remarks>
    public override double GetPrivacyBudgetConsumed()
    {
        lock (_sync)
        {
            return _privacyBudgetConsumed;
        }
    }

    /// <summary>
    /// Gets the name of the privacy mechanism.
    /// </summary>
    /// <returns>A string describing the mechanism.</returns>
    public override string GetMechanismName()
    {
        return $"Gaussian DP (clip={_clipNorm})";
    }

    /// <summary>
    /// Gets the gradient clipping norm used for sensitivity bounding.
    /// </summary>
    /// <remarks>
    /// <b>For Beginners:</b> Returns the maximum allowed parameter norm.
    /// Parameters larger than this are scaled down before adding noise.
    /// </remarks>
    /// <returns>The clipping norm value.</returns>
    public double GetClipNorm()
    {
        return _clipNorm;
    }

    /// <summary>
    /// Resets the privacy budget counter.
    /// </summary>
    /// <remarks>
    /// <b>For Beginners:</b> Resets the privacy budget tracker to zero.
    ///
    /// WARNING: This should only be used when starting a completely new training run.
    /// Do not reset during active training as it would give false privacy accounting.
    ///
    /// Use cases:
    /// - Starting new experiment with same mechanism instance
    /// - Testing and debugging
    /// - Separate training phases with independent privacy guarantees
    /// </remarks>
    public void ResetPrivacyBudget()
    {
        lock (_sync)
        {
            _privacyBudgetConsumed = 0.0;
        }
    }
}
