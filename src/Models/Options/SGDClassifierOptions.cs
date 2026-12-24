using AiDotNet.Enums;

namespace AiDotNet.Models.Options;

/// <summary>
/// Options for <c>SGDClassifier</c>. The defaults are those of scikit-learn's SGDClassifier, except the schedule.
/// </summary>
/// <typeparam name="T">The data type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> Stochastic gradient descent learns from one row at a time, in many small steps. That makes it a
/// good choice for large data sets.</para>
/// </remarks>
public class SGDClassifierOptions<T> : StochasticLinearClassifierOptions<T>
{
    /// <summary>
    /// Gets or sets the loss that is minimized.
    /// </summary>
    /// <value>Default is <see cref="LinearLoss.Hinge"/>, a linear support vector machine.</value>
    public LinearLoss Loss { get; set; } = LinearLoss.Hinge;

    /// <summary>
    /// Gets or sets how the learning rate changes during training.
    /// </summary>
    /// <value>Default is <see cref="SGDLearningRateSchedule.Adaptive"/>.</value>
    /// <remarks>scikit-learn's default is <see cref="SGDLearningRateSchedule.Optimal"/>.</remarks>
    public SGDLearningRateSchedule LearningRateSchedule { get; set; } = SGDLearningRateSchedule.Adaptive;

    /// <summary>
    /// Gets or sets the learning rate the schedule starts from.
    /// </summary>
    /// <value>Positive. Null, the default, means 0.01. Setting it with <see cref="SGDLearningRateSchedule.Optimal"/>, which has
    /// its own rates, is an error.</value>
    public double? LearningRate { get; set; }

    /// <summary>
    /// Gets or sets how fast the learning rate falls, for <see cref="SGDLearningRateSchedule.InverseScaling"/>.
    /// </summary>
    /// <value>Null, the default, means 0.5. Setting it with another schedule is an error.</value>
    public double? PowerT { get; set; }

    /// <summary>
    /// Gets or sets the penalty on large weights.
    /// </summary>
    /// <value>Default is <see cref="LinearPenalty.L2"/>.</value>
    public LinearPenalty Penalty { get; set; } = LinearPenalty.L2;

    /// <summary>
    /// Gets or sets the strength of the penalty.
    /// </summary>
    /// <value>Zero or more. Null, the default, means 0.0001. Setting it without a penalty is an error, except with the
    /// Optimal schedule, which takes its rates from it.</value>
    public double? Alpha { get; set; }

    /// <summary>
    /// Gets or sets the share of the penalty on absolute values, for <see cref="LinearPenalty.ElasticNet"/>.
    /// </summary>
    /// <value>Between 0 (squares only) and 1 (absolute values only). Null, the default, means 0.15. Setting it with another
    /// penalty is an error.</value>
    /// <remarks>
    /// <para>The model minimizes alpha (ratio ||w||_1 + (1 - ratio) / 2 ||w||^2) + mean loss.</para>
    /// <para><b>For Beginners:</b> The elastic net mixes two penalties: L1, which can switch useless features off entirely, and
    /// L2, which keeps every weight small. 0.15 means 15% L1 and 85% L2.</para>
    /// </remarks>
    public double? L1Ratio { get; set; }

    /// <summary>
    /// Gets or sets after how many training steps the model starts to average its weights.
    /// </summary>
    /// <value>At least 1, which averages from the first step. Null, the default, keeps the last weights.</value>
    /// <remarks>The mean of the weights moves less from step to step than the last weights (Polyak and Juditsky 1992).</remarks>
    public int? AverageAfterSamples { get; set; }

    /// <inheritdoc/>
    public override void Validate()
    {
        base.Validate();
        if (!Enum.IsDefined(typeof(LinearLoss), Loss)) throw new InvalidOperationException($"Unknown Loss {Loss}.");
        if (!Enum.IsDefined(typeof(SGDLearningRateSchedule), LearningRateSchedule))
        {
            throw new InvalidOperationException($"Unknown LearningRateSchedule {LearningRateSchedule}.");
        }

        bool optimal = LearningRateSchedule == SGDLearningRateSchedule.Optimal;
        if (LearningRate is { } rate)
        {
            if (optimal) throw new InvalidOperationException("LearningRate has no effect with the Optimal schedule. Leave it null.");
            if (!(rate > 0.0) || double.IsInfinity(rate))
            {
                throw new InvalidOperationException($"LearningRate must be positive and finite, but is {rate}.");
            }
        }

        if (PowerT is { } power)
        {
            if (LearningRateSchedule != SGDLearningRateSchedule.InverseScaling)
            {
                throw new InvalidOperationException("PowerT has no effect unless LearningRateSchedule is InverseScaling.");
            }

            if (double.IsNaN(power) || double.IsInfinity(power)) throw new InvalidOperationException($"PowerT must be finite, but is {power}.");
        }

        ValidatePenalty(Penalty, Alpha, L1Ratio, optimal);
        ValidateAverage(AverageAfterSamples);
    }
}
