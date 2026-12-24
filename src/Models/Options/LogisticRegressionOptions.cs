using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using Newtonsoft.Json;

namespace AiDotNet.Models.Options;

/// <summary>
/// Options for <see cref="AiDotNet.Regression.LogisticRegression{T}"/>. The defaults are scikit-learn's.
/// </summary>
/// <remarks>
/// <para>
/// Training minimizes, for <c>n</c> rows,
/// <c>(sum of log losses + Alpha * L1Ratio * |b|_1 + Alpha * (1 - L1Ratio) / 2 * |b|_2^2) / n</c>, where <c>b</c> are
/// the coefficients. The intercept is not penalized. With sample or class weights each loss is multiplied by its row's
/// weight and <c>n</c> becomes the sum of the weights.
/// </para>
/// <para><b>For Beginners:</b> Logistic regression learns how strongly each feature speaks for or against a class. The
/// most important setting is <see cref="Alpha"/>: raise it when the model does well on the training data but badly on
/// new data.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
public class LogisticRegressionOptions<T> : RegressionOptions<T>, IClassWeightOptions
{
    /// <summary>
    /// Gets or sets the strength of the penalty on the coefficients.
    /// </summary>
    /// <value>Zero or more, defaulting to 1.0. Zero fits without a penalty.</value>
    /// <remarks>
    /// <para>
    /// This is scikit-learn's <c>alpha</c>, the inverse of its former <c>C</c>. The penalty acts on the coefficients as
    /// they apply to your data, so features of very different size are penalized differently; scale them first if that
    /// is not wanted.
    /// </para>
    /// <para><b>For Beginners:</b> A larger value keeps the coefficients smaller, which makes the model simpler and
    /// less likely to memorize noise.
    /// </para>
    /// </remarks>
    public double Alpha { get; set; } = 1.0;

    /// <summary>
    /// Gets or sets the share of the penalty that is L1.
    /// </summary>
    /// <value>Between 0 and 1, defaulting to 0 (a pure L2 penalty). 1 is a pure L1 penalty.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> An L1 penalty sets the coefficients of unhelpful features to exactly zero, so the
    /// model also picks its features. Values between 0 and 1 mix both penalties (elastic net).
    /// </para>
    /// </remarks>
    public double L1Ratio { get; set; }

    /// <summary>
    /// Gets or sets a multiplier for the penalty of each feature, or null (the default) for 1 everywhere.
    /// </summary>
    /// <value>One non-negative number per feature.</value>
    /// <remarks>
    /// <para>
    /// This is glmnet's <c>penalty.factor</c>, except that the factors are used as given and not rescaled.
    /// </para>
    /// <para><b>For Beginners:</b> Use 0 for a feature that must stay in the model, and more than 1 for one you trust
    /// less.
    /// </para>
    /// </remarks>
    public double[]? PenaltyFactors { get; set; }

    /// <summary>
    /// Gets or sets the smallest value of each feature's coefficient, or null (the default) for no limit.
    /// </summary>
    /// <value>One number per feature; <see cref="double.NegativeInfinity"/> for no limit.</value>
    /// <remarks>
    /// <para>With more than two classes the limit applies to the feature's coefficient of every class.</para>
    /// <para><b>For Beginners:</b> A lower limit of 0 makes sure that a feature can only raise the probability of the
    /// second class, never lower it.
    /// </para>
    /// </remarks>
    public double[]? LowerBounds { get; set; }

    /// <summary>
    /// Gets or sets the largest value of each feature's coefficient, or null (the default) for no limit.
    /// </summary>
    /// <value>One number per feature; <see cref="double.PositiveInfinity"/> for no limit.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> An upper bound of zero prevents a feature from increasing a score.
    /// For multiple classes the same bound applies to each class's coefficient for that feature.</para>
    /// </remarks>
    public double[]? UpperBounds { get; set; }

    /// <summary>
    /// Gets or sets how probable the second class must be to be predicted. Used for two classes only.
    /// </summary>
    /// <value>Between 0 and 1, defaulting to 0.5.</value>
    /// <remarks>
    /// <para>
    /// The second class is the larger label. Training with more than two classes throws when this is not 0.5, because
    /// there is then no single probability to compare with it.
    /// </para>
    /// <para><b>For Beginners:</b> Lower it when missing a case of the second class is worse than a false alarm.
    /// </para>
    /// </remarks>
    public double DecisionThreshold { get; set; } = 0.5;

    /// <summary>Gets or sets the rule for weighting the loss of each class.</summary>
    /// <value>The default of <see cref="Enums.ClassWeightMode.None"/> gives every class weight 1.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Choose Balanced to give rare classes more influence, or Custom to
    /// supply your own costs in <see cref="ClassWeights"/>.</para>
    /// </remarks>
    public ClassWeightMode ClassWeightMode { get; set; } = ClassWeightMode.None;

    /// <summary>Gets or sets the cost multiplier for each original class label.</summary>
    /// <value>Null by default. Custom weighting requires a nonempty dictionary. Unlisted labels weigh 1.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> A weight of 2 doubles the contribution of rows with that label.
    /// If you also supply row weights, the two weights multiply.</para>
    /// </remarks>
    public Dictionary<double, double>? ClassWeights { get; set; }

    /// <summary>
    /// Gets or sets the most iterations the solver may take.
    /// </summary>
    /// <value>At least 1, defaulting to 100.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Training normally stops long before this limit. A warning is written to the trace
    /// output when it does not.
    /// </para>
    /// </remarks>
    public int MaxIterations { get; set; } = 100;

    /// <summary>
    /// Gets or sets the step size of <see cref="AiDotNet.Regression.LogisticRegression{T}.CreateGradientDescentSolver"/>.
    /// </summary>
    /// <value>Defaults to 0.01. The built-in solver chooses its own steps and does not use it.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> A smaller step can steady a gradient descent fit. A larger step may
    /// reach the solution sooner but can overshoot it.</para>
    /// </remarks>
    [OptionBehaviourExempt("Only the gradient descent solver LogisticRegression.CreateGradientDescentSolver builds uses it; the built-in solver chooses its own steps.")]
    public double LearningRate { get; set; } = 0.01;

    /// <summary>
    /// Gets or sets how close to the minimum training must get.
    /// </summary>
    /// <value>
    /// The largest violation of the optimality conditions accepted, measured on scaled features. Defaults to 1e-4.
    /// </value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Smaller values give a more exact solution for a little more time.
    /// </para>
    /// </remarks>
    public double Tolerance { get; set; } = 1e-4;

    /// <summary>
    /// Gets or sets which solver finds the coefficients.
    /// </summary>
    /// <value>Defaults to <see cref="LogisticSolverType.Auto"/>, which uses <see cref="Solver"/> when that is set.</value>
    /// <remarks>
    /// <para>
    /// A solver that cannot handle the penalty or the bounds throws in training and names the ones that can.
    /// <see cref="AiDotNet.Regression.LogisticRegression{T}.SolverUsed"/> tells which one ran.
    /// </para>
    /// <para>
    /// Sag and Saga visit the rows in random order. They take the seed from <see cref="ModelOptions.Seed"/>; when it is
    /// null, every training draws a new one, which the model's <c>UsedSeed</c> shows, so that the run can be repeated.
    /// </para>
    /// <para><b>For Beginners:</b> Leave Auto selected for a compatible solver. Choose a specific method
    /// when comparing how quickly different algorithms reach the same fit.
    /// </para>
    /// </remarks>
    [OptionBehaviourExempt("Chooses how the minimum is found; every solver reaches the same minimum, so predictions cannot show it.")]
    public LogisticSolverType SolverType { get; set; } = LogisticSolverType.Auto;

    /// <summary>
    /// Gets or sets a solver of your own.
    /// </summary>
    /// <value>Null by default. A supplied solver takes precedence over automatic selection.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Supply this only to replace the built-in optimization routine.</para>
    /// <para>
    /// It gets the objective on centred and scaled features, together with <see cref="MaxIterations"/> and
    /// <see cref="Tolerance"/>. To be used with an L1 penalty or bounds it must also implement
    /// <see cref="IConstrainedFunctionOptimizer{T}"/>. JSON serialization leaves it out; a loaded model keeps its fitted
    /// coefficients.
    /// </para>
    /// </remarks>
    [JsonIgnore]
    public IFunctionOptimizer<T>? Solver { get; set; }

    /// <summary>
    /// Checks that the options are usable.
    /// </summary>
    /// <exception cref="InvalidOperationException">An option is out of range.</exception>
    public void Validate()
    {
        if (!(Alpha >= 0.0) || double.IsInfinity(Alpha))
            throw new InvalidOperationException($"Alpha must be zero or more and finite, but is {Alpha}.");
        if (!(L1Ratio >= 0.0 && L1Ratio <= 1.0))
            throw new InvalidOperationException($"L1Ratio must be between 0 and 1, but is {L1Ratio}.");
        if (MaxIterations < 1)
            throw new InvalidOperationException($"MaxIterations must be at least 1, but is {MaxIterations}.");
        if (!(Tolerance > 0.0) || double.IsInfinity(Tolerance))
            throw new InvalidOperationException($"Tolerance must be positive and finite, but is {Tolerance}.");
        if (!(LearningRate > 0.0) || double.IsInfinity(LearningRate))
            throw new InvalidOperationException($"LearningRate must be positive and finite, but is {LearningRate}.");
        if (!(DecisionThreshold >= 0.0 && DecisionThreshold <= 1.0))
            throw new InvalidOperationException($"DecisionThreshold must be between 0 and 1, but is {DecisionThreshold}.");
        if (PenaltyFactors is { } factors && factors.Any(f => !(f >= 0.0) || double.IsInfinity(f)))
            throw new InvalidOperationException("PenaltyFactors must be zero or more and finite.");
        if ((LowerBounds ?? Array.Empty<double>()).Concat(UpperBounds ?? Array.Empty<double>()).Any(double.IsNaN)
            || (LowerBounds?.Contains(double.PositiveInfinity) ?? false) || (UpperBounds?.Contains(double.NegativeInfinity) ?? false))
            throw new InvalidOperationException("LowerBounds and UpperBounds must leave room for a finite coefficient.");
        if (LowerBounds is { } lower && UpperBounds is { } upper
            && (lower.Length != upper.Length || lower.Zip(upper, (low, high) => low > high).Any(wrong => wrong)))
            throw new InvalidOperationException("LowerBounds and UpperBounds need one entry per feature, the lower no larger than the upper.");
        if (!Enum.IsDefined(typeof(LogisticSolverType), SolverType))
            throw new InvalidOperationException($"Unknown SolverType {SolverType}.");
        if (SolverType == LogisticSolverType.Custom && Solver is null)
            throw new InvalidOperationException("SolverType.Custom needs a Solver.");
        if (Solver is not null && SolverType is not (LogisticSolverType.Auto or LogisticSolverType.Custom))
            throw new InvalidOperationException(
                $"Solver is set but SolverType is {SolverType}. Set it to Custom or Auto to use your solver, or remove Solver.");
        TrainingWeights.ValidateOptions(this);
    }
}
