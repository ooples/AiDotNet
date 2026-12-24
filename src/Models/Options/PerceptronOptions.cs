namespace AiDotNet.Models.Options;

/// <summary>
/// Options for <c>PerceptronClassifier</c>. The defaults are those of scikit-learn's Perceptron.
/// </summary>
/// <typeparam name="T">The data type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> A perceptron looks at one row at a time and moves its line only when it gets the row wrong.</para>
/// </remarks>
public class PerceptronOptions<T> : StochasticLinearClassifierOptions<T>
{
    /// <summary>
    /// Gets or sets how far a wrongly classified row moves the weights.
    /// </summary>
    /// <value>Positive. Default is 1.</value>
    /// <remarks>Without a penalty it only scales the weights, which changes the probabilities but not the predicted classes.</remarks>
    public double LearningRate { get; set; } = 1.0;

    /// <summary>
    /// Gets or sets the penalty on large weights.
    /// </summary>
    /// <value>Default is <see cref="LinearPenalty.None"/>.</value>
    public LinearPenalty Penalty { get; set; } = LinearPenalty.None;

    /// <summary>
    /// Gets or sets the strength of the penalty.
    /// </summary>
    /// <value>Zero or more. Null, the default, means 0.0001. Setting it without a penalty is an error.</value>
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

    /// <inheritdoc/>
    public override void Validate()
    {
        base.Validate();
        if (!(LearningRate > 0.0) || double.IsInfinity(LearningRate))
        {
            throw new InvalidOperationException($"LearningRate must be positive and finite, but is {LearningRate}.");
        }

        ValidatePenalty(Penalty, Alpha, L1Ratio, alphaSetsRate: false);
    }
}
