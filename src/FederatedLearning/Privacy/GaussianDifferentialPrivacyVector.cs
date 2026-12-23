using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Extensions;
using AiDotNet.Helpers;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.FederatedLearning.Privacy;

/// <summary>
/// Implements Gaussian differential privacy for vector-based model updates.
/// </summary>
/// <remarks>
/// <para>
/// The update is clipped to L2 norm C and gets Gaussian noise for sensitivity 2C, the largest distance between two clipped
/// updates, with the scale of the analytic Gaussian mechanism (Balle and Wang 2018). One call is
/// (epsilon, delta)-differentially private for the whole update: replacing it by any other update barely changes the
/// output distribution. Repeated calls add up; <see cref="GetPrivacyBudgetConsumed"/> is the sum of their epsilons.
/// </para>
/// <para>
/// <b>For Beginners:</b> Pass a change (new parameters minus old ones), not the parameters themselves: clipping scales
/// whatever you pass down to length C. A smaller epsilon adds more noise.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for model parameters (e.g., double, float).</typeparam>
[ComponentType(ComponentType.FederatedAggregator)]
[PipelineStage(PipelineStage.Training)]
public sealed class GaussianDifferentialPrivacyVector<T> : PrivacyMechanismBase<Vector<T>, T>
{
    private readonly object _sync = new object();
    private double _privacyBudgetConsumed;
    private readonly double _clipNorm;
    private readonly Random _random;

    public GaussianDifferentialPrivacyVector(double clipNorm = 1.0, int? randomSeed = null)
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

    /// <inheritdoc />
    public override Vector<T> ApplyPrivacy(Vector<T> model, double epsilon, double delta)
    {
        if (model == null)
        {
            throw new ArgumentNullException(nameof(model));
        }

        GaussianMechanism<T>.ValidateBudget(epsilon, delta);

        var clipped = GaussianMechanism<T>.Clip(model, _clipNorm);
        return AddNoise(clipped, GaussianMechanism<T>.ReplacementSensitivity(_clipNorm), epsilon, delta);
    }

    /// <summary>
    /// Adds noise to a query whose L2 sensitivity the caller has already bounded, such as a mean of clipped updates.
    /// </summary>
    internal Vector<T> AddNoise(Vector<T> values, double sensitivity, double epsilon, double delta)
    {
        lock (_sync)
        {
            var noisy = GaussianMechanism<T>.AddNoise(values, sensitivity, epsilon, delta, _random);
            _privacyBudgetConsumed += epsilon;
            return noisy;
        }
    }

    /// <inheritdoc />
    public override double GetPrivacyBudgetConsumed()
    {
        lock (_sync)
        {
            return _privacyBudgetConsumed;
        }
    }

    /// <inheritdoc />
    public override string GetMechanismName() => "Gaussian Mechanism (Vector)";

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
    /// </remarks>
    public void ResetPrivacyBudget()
    {
        lock (_sync)
        {
            _privacyBudgetConsumed = 0.0;
        }
    }
}
