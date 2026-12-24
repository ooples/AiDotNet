namespace AiDotNet.Models.Options;

/// <summary>
/// The options of the linear classifiers that learn from one row at a time: SGD, the perceptron and passive-aggressive.
/// </summary>
/// <typeparam name="T">The data type used for calculations.</typeparam>
public abstract class StochasticLinearClassifierOptions<T> : LinearClassifierOptions<T>
{
    /// <summary>
    /// Gets or sets the most passes over the training rows.
    /// </summary>
    /// <value>At least 1. Default is 1000.</value>
    public int MaxIterations { get; set; } = 1000;

    /// <summary>
    /// Gets or sets how much a pass has to improve the training objective to count as progress.
    /// </summary>
    /// <value>Zero or more. Default is 0.001, as in scikit-learn.</value>
    /// <remarks>With <see cref="EarlyStopping"/> it is the improvement of the accuracy on the rows kept back.</remarks>
    public double Tolerance { get; set; } = 1e-3;

    /// <summary>
    /// Gets or sets how many passes in a row may bring no progress before training stops.
    /// </summary>
    /// <value>At least 1. Default is 5.</value>
    public int IterationsWithoutImprovement { get; set; } = 5;

    /// <summary>
    /// Gets or sets whether the rows get a new random order in every pass.
    /// </summary>
    /// <value>Default is true. Set <see cref="ModelOptions.Seed"/> to get the same order every time.</value>
    public bool Shuffle { get; set; } = true;

    /// <summary>
    /// Gets or sets whether training stops when the accuracy on rows that are kept back no longer improves.
    /// </summary>
    /// <value>Default is false: the training objective decides.</value>
    public bool EarlyStopping { get; set; }

    /// <summary>
    /// Gets or sets the share of each class that is kept back for <see cref="EarlyStopping"/>.
    /// </summary>
    /// <value>Between 0 and 1. Null, the default, means 0.1. Setting it without early stopping is an error.</value>
    public double? ValidationFraction { get; set; }

    /// <inheritdoc/>
    public override void Validate()
    {
        base.Validate();
        if (MaxIterations < 1) throw new InvalidOperationException($"MaxIterations must be at least 1, but is {MaxIterations}.");
        if (!(Tolerance >= 0.0) || double.IsInfinity(Tolerance))
        {
            throw new InvalidOperationException($"Tolerance must be zero or more and finite, but is {Tolerance}.");
        }

        if (IterationsWithoutImprovement < 1)
        {
            throw new InvalidOperationException(
                $"IterationsWithoutImprovement must be at least 1, but is {IterationsWithoutImprovement}.");
        }

        if (ValidationFraction is not { } share) return;
        if (!EarlyStopping) throw new InvalidOperationException("ValidationFraction has no effect without EarlyStopping.");
        if (!(share > 0.0 && share < 1.0)) throw new InvalidOperationException($"ValidationFraction must be between 0 and 1, but is {share}.");
    }

    // Shared by the models with a penalty. Under the optimal schedule of SGD the learning rate depends on alpha as well.
    private protected static void ValidatePenalty(LinearPenalty penalty, double? alpha, double? l1Ratio, bool alphaSetsRate)
    {
        if (!Enum.IsDefined(typeof(LinearPenalty), penalty)) throw new InvalidOperationException($"Unknown Penalty {penalty}.");
        if (alpha is { } strength)
        {
            if (penalty == LinearPenalty.None && !alphaSetsRate) throw new InvalidOperationException("Alpha has no effect without a Penalty.");
            if (!(strength >= 0.0) || double.IsInfinity(strength))
            {
                throw new InvalidOperationException($"Alpha must be zero or more and finite, but is {strength}.");
            }

            if (strength == 0.0 && alphaSetsRate) throw new InvalidOperationException("The Optimal schedule divides by Alpha, so it can't be 0.");
        }

        if (l1Ratio is not { } ratio) return;
        if (penalty != LinearPenalty.ElasticNet) throw new InvalidOperationException("L1Ratio has no effect unless Penalty is ElasticNet.");
        if (!(ratio >= 0.0 && ratio <= 1.0)) throw new InvalidOperationException($"L1Ratio must be between 0 and 1, but is {ratio}.");
    }

    private protected static void ValidateAverage(int? steps)
    {
        if (steps < 1) throw new InvalidOperationException($"AverageAfterSamples must be at least 1, but is {steps}.");
    }
}
