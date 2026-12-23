using System.Security.Cryptography;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.FederatedLearning.Infrastructure;
using AiDotNet.Models.Options;
using AiDotNet.Tensors;

namespace AiDotNet.FederatedLearning.Vertical;

/// <summary>
/// Protects the labels in vertical federated learning by clipping and noising the label holder's gradients.
/// </summary>
/// <remarks>
/// <para>
/// Every gradient tensor (one batch) is clipped to L2 norm C and gets Gaussian noise for sensitivity 2C, the largest
/// distance between two clipped tensors, with the scale of the analytic Gaussian mechanism (Balle and Wang 2018). A
/// protected loss is limited to [-C, C] and gets Laplace noise of scale 2C / epsilon. Each call is therefore private for
/// the labels of the whole batch.
/// </para>
/// <para>
/// The calls are added up with Rényi accounting (Mironov 2017). <see cref="GetPrivacyBudgetSpent"/> reports the proven
/// epsilon at the given delta. Give a total budget to refuse the call that would exceed it; without one, nothing stops
/// training and the total keeps growing.
/// </para>
/// <para>
/// <b>For Beginners:</b> The label holder (say a hospital that knows patient outcomes) sends gradients to parties that hold
/// other features. Those gradients can reveal the outcomes. The noise limits that. It protects only what passes through
/// this class: a loss or a prediction that is shared without it is not protected.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[ComponentType(ComponentType.FederatedAggregator)]
[PipelineStage(PipelineStage.Training)]
public class LabelDifferentialPrivacy<T> : FederatedLearningComponentBase<T>, ILabelProtector<T>
{
    private readonly double _epsilon;
    private readonly double _delta;
    private readonly double _maxGradientNorm;
    private readonly Random _random;
    private readonly double? _totalEpsilon;
    private readonly Privacy.Accounting.RdpPrivacyAccountant _accountant = new();

    /// <summary>
    /// Initializes a new instance of <see cref="LabelDifferentialPrivacy{T}"/>.
    /// </summary>
    /// <param name="epsilon">The epsilon of each call, not of the whole training (smaller = more private).</param>
    /// <param name="delta">The delta of each gradient call, and the delta the total is reported at (typically 1e-5).</param>
    /// <param name="maxGradientNorm">The maximum gradient norm for clipping. Defaults to 1.0.</param>
    /// <param name="seed">Random seed for reproducibility. Null for cryptographic randomness.</param>
    /// <param name="totalEpsilon">The largest total epsilon allowed at <paramref name="delta"/>. The call that would exceed it
    /// throws before anything is released. Null for no limit.</param>
    public LabelDifferentialPrivacy(double epsilon = 1.0, double delta = 1e-5,
        double maxGradientNorm = 1.0, int? seed = null, double? totalEpsilon = null)
    {
        Privacy.DifferentialPrivacyMath.ValidateEpsilon(epsilon, nameof(epsilon));
        Privacy.DifferentialPrivacyMath.ValidateDelta(delta, nameof(delta));
        if (!Privacy.DifferentialPrivacyMath.IsPositiveFinite(maxGradientNorm))
        {
            throw new ArgumentOutOfRangeException(nameof(maxGradientNorm), "Max gradient norm must be positive and finite.");
        }

        if (totalEpsilon is { } total)
        {
            Privacy.DifferentialPrivacyMath.ValidateEpsilon(total, nameof(totalEpsilon));
        }

        _totalEpsilon = totalEpsilon;
        _epsilon = epsilon;
        _delta = delta;
        _maxGradientNorm = maxGradientNorm;

        _random = seed.HasValue
            ? Tensors.Helpers.RandomHelper.CreateSeededRandom(seed.Value)
            : Tensors.Helpers.RandomHelper.CreateSecureRandom();
    }

    /// <inheritdoc/>
    public Tensor<T> ProtectGradients(Tensor<T> gradients)
    {
        if (gradients is null)
        {
            throw new ArgumentNullException(nameof(gradients));
        }

        RequireBudget(_accountant.EpsilonAfter(1, _epsilon, _delta, _delta));
        var values = Vector<T>.Wrap(gradients.ToArray());
        var clipped = Privacy.GaussianMechanism<T>.Clip(values, _maxGradientNorm);
        var noisy = Privacy.GaussianMechanism<T>.AddNoise(
            clipped, Privacy.GaussianMechanism<T>.ReplacementSensitivity(_maxGradientNorm), _epsilon, _delta, _random);
        _accountant.AddRound(_epsilon, _delta, samplingRate: 1.0);
        return noisy.AsTensor().Reshape(gradients.Shape.ToArray());
    }

    private void RequireBudget(double epsilonAfter)
    {
        if (_totalEpsilon is { } total && epsilonAfter > total)
        {
            throw new InvalidOperationException(
                $"The label privacy budget is used up: another call would bring the total epsilon to {epsilonAfter:G6}, above the limit of {total:G6}. " +
                "Nothing was released. Stop training, or start again with fewer batches or a smaller epsilon per call.");
        }
    }

    /// <inheritdoc/>
    public T ProtectLoss(T loss)
    {
        double value = NumOps.ToDouble(loss);
        if (double.IsNaN(value))
        {
            throw new ArgumentException("The loss must be a number.", nameof(loss));
        }

        RequireBudget(_accountant.EpsilonAfterPure(_epsilon, _delta));

        // The bound makes the noise sufficient: without it one label could move the loss by any amount.
        double bounded = Math.Max(-_maxGradientNorm, Math.Min(_maxGradientNorm, value));
        double noise = SampleLaplace(2.0 * _maxGradientNorm / _epsilon);
        _accountant.AddPureRound(_epsilon);
        return NumOps.FromDouble(bounded + noise);
    }

    /// <inheritdoc/>
    public (double Epsilon, double Delta) GetPrivacyBudgetSpent()
    {
        return (_accountant.GetEpsilonAtDelta(_delta), _delta);
    }

    /// <summary>
    /// Samples from a Laplace distribution.
    /// </summary>
    private double SampleLaplace(double scale)
    {
        double u = _random.NextDouble() - 0.5;
        if (Math.Abs(u) < 1e-15)
        {
            u = 1e-15;
        }

        return -scale * Math.Sign(u) * Math.Log(1.0 - 2.0 * Math.Abs(u));
    }
}
