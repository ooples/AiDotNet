using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.Models.Parameters;

namespace AiDotNet.Classification.Linear;

/// <summary>
/// Ridge Classifier - converts regression to classification using regularized least squares.
/// </summary>
/// <typeparam name="T">The numeric data type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// Ridge Classifier uses ridge regression (L2 regularized least squares) and then
/// converts the continuous predictions to class labels.
/// </para>
/// <para>
/// <b>For Beginners:</b>
/// Ridge Classifier treats classification as a regression problem:
///
/// How it works:
/// 1. Convert class labels to numbers (-1 and +1 for two classes; with more, one -1/+1 column per class)
/// 2. Fit a ridge regression to these numbers
/// 3. For prediction, output whichever class the regression scores highest
///
/// Any number of classes works: with more than two, each class gets its own set of weights ("one versus
/// all"), all solved together, which is what scikit-learn's RidgeClassifier does.
///
/// Why use Ridge Classifier:
/// - Very fast training (closed-form solution)
/// - Works well when number of features is large
/// - Stable due to regularization
/// - Good baseline classifier
///
/// Trade-offs:
/// - Doesn't optimize classification accuracy directly
/// - May not work as well as logistic regression for probability estimates
/// - Assumes linear relationship between features and class labels
/// </para>
/// </remarks>
/// <para><b>Recommended:</b> Use <c>AiModelBuilder</c> for the simplest entry point.</para>
/// <example>
/// <code>
/// // Create ridge classifier with L2 regularized least squares
/// var options = new RidgeClassifierOptions&lt;double&gt;(); // Alpha = 1.0
///
/// // Prepare training data
/// var features = new Matrix&lt;double&gt;(new double[,] { { 1.0, 1.1 }, { 1.2, 0.9 }, { 0.8, 1.0 }, { 5.0, 5.1 }, { 5.2, 4.9 }, { 4.8, 5.0 } });
/// var labels = new Vector&lt;double&gt;(new double[] { 0, 0, 0, 1, 1, 1 });
///
/// // Train using closed-form ridge regression solution
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new RidgeClassifier&lt;double&gt;(options))
///     .Build(features, labels);
///
/// // Predict class based on closest regression target
/// var newSample = new Matrix&lt;double&gt;(new double[,] { { 1.1, 1.0 } });
/// var prediction = result.Predict(newSample);
/// // Result is available in the returned value
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Linear)]
[ModelCategory(ModelCategory.Regularization)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Ridge Regression: Biased Estimation for Nonorthogonal Problems", "https://doi.org/10.1080/00401706.1970.10488634")]
public partial class RidgeClassifier<T> : LinearClassifierBase<T>
{
    /// <summary>
    /// Creates a ridge classifier.
    /// </summary>
    /// <param name="options">The settings, or null for the defaults, which are scikit-learn's.</param>
    public RidgeClassifier(RidgeClassifierOptions<T>? options = null)
        : base(options ?? new RidgeClassifierOptions<T>())
    {
    }

    private new RidgeClassifierOptions<T> Options => (RidgeClassifierOptions<T>)base.Options;

    /// <inheritdoc/>
    public override bool SupportsSampleWeights => true;

    /// <inheritdoc/>
    public override void Train(Matrix<T> x, Vector<T> y) => TrainWeighted(x, y, null);

    /// <inheritdoc/>
    protected override void TrainWeighted(Matrix<T> x, Vector<T> y, Vector<T>? sampleWeights)
    {
        var data = CheckedRows(x, y, sampleWeights);
        int rows = x.Rows, classes = data.Labels.Length, machines = classes == 2 ? 1 : classes;

        // One machine per class against the rest: 1 for the rows of the class, -1 for all others.
        var targets = new double[machines * rows];
        for (int m = 0; m < machines; m++)
        {
            int positive = classes == 2 ? 1 : m;
            for (int i = 0; i < rows; i++) targets[m * rows + i] = data.ClassOfRow[i] == positive ? 1.0 : -1.0;
        }

        var method = Options.Positive ? RidgeSystem.Method.Positive : Options.Solver switch
        {
            RidgeClassifierSolver.Svd => RidgeSystem.Method.SingularValues,
            RidgeClassifierSolver.ConjugateGradient => RidgeSystem.Method.ConjugateGradient,
            _ => RidgeSystem.Method.Cholesky,
        };
        var fit = RidgeSystem.Solve(
            data.Values, x.Columns, targets, machines, data.Weights, Options.Alpha, Options.FitIntercept, method,
            Options.MaxIterations, Options.Tolerance ?? 1e-4);
        KeepMachines(data, y, x.Columns, fit.Coefficients, fit.Intercepts);
        bool limited = fit.Converged == false;
        KeepReport(
            fit.Steps, fit.Converged is null ? null : limited ? SolverStopReason.IterationLimit : SolverStopReason.Converged,
            limited ? "The solver stopped before the tolerance. Raise MaxIterations, raise Alpha, or scale the features." : string.Empty,
            Array.Empty<double>());
    }

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = base.GetModelMetadata();
        metadata.AdditionalInfo["Alpha"] = Options.Alpha;
        metadata.AdditionalInfo["Solver"] = Options.Solver.ToString();
        metadata.AdditionalInfo["Positive"] = Options.Positive;
        return metadata;
    }

    private protected override void AdaptOlderOptions()
    {
        // Older files hold the limits of the other linear models, which this one did not use.
        (Options.MaxIterations, Options.Tolerance) = (null, null);
    }
}

/// <summary>
/// Options for <see cref="RidgeClassifier{T}"/>. The defaults are those of scikit-learn's RidgeClassifier.
/// </summary>
/// <typeparam name="T">The data type used for calculations.</typeparam>
public class RidgeClassifierOptions<T> : LinearClassifierOptions<T>
{
    /// <summary>
    /// Gets or sets the strength of the penalty on large weights.
    /// </summary>
    /// <value>Zero or more. Default is 1.</value>
    public double Alpha { get; set; } = 1.0;

    /// <summary>
    /// Gets or sets how the equations are solved.
    /// </summary>
    /// <value>Default is <see cref="RidgeClassifierSolver.Auto"/>.</value>
    public RidgeClassifierSolver Solver { get; set; } = RidgeClassifierSolver.Auto;

    /// <summary>
    /// Gets or sets whether no weight may be negative.
    /// </summary>
    /// <value>Default is false.</value>
    /// <remarks>It has a solver of its own, so <see cref="Solver"/> has to stay at Auto. The intercept may be negative.</remarks>
    public bool Positive { get; set; }

    /// <summary>
    /// Gets or sets the most steps for a solver that approaches the solution step by step.
    /// </summary>
    /// <value>Null, the default, means 10 times the smaller of rows and columns for ConjugateGradient, and 10000 with
    /// <see cref="Positive"/>. Setting it with another solver is an error.</value>
    public int? MaxIterations { get; set; }

    /// <summary>
    /// Gets or sets the error at which such a solver stops, relative to the error at the start.
    /// </summary>
    /// <value>Null, the default, means 0.0001. Setting it with another solver is an error.</value>
    public double? Tolerance { get; set; }

    /// <inheritdoc/>
    public override void Validate()
    {
        base.Validate();
        if (!(Alpha >= 0.0) || double.IsInfinity(Alpha)) throw new InvalidOperationException($"Alpha must be zero or more and finite, but is {Alpha}.");
        if (!Enum.IsDefined(typeof(RidgeClassifierSolver), Solver)) throw new InvalidOperationException($"Unknown Solver {Solver}.");
        if (Positive && Solver != RidgeClassifierSolver.Auto)
        {
            throw new InvalidOperationException("Positive has a solver of its own. Leave Solver at Auto.");
        }

        bool steps = Positive || Solver == RidgeClassifierSolver.ConjugateGradient;
        if (MaxIterations is { } limit)
        {
            if (!steps) throw new InvalidOperationException("MaxIterations has no effect unless Solver is ConjugateGradient or Positive is set.");
            if (limit < 1) throw new InvalidOperationException($"MaxIterations must be at least 1, but is {limit}.");
        }

        if (Tolerance is not { } tolerance) return;
        if (!steps) throw new InvalidOperationException("Tolerance has no effect unless Solver is ConjugateGradient or Positive is set.");
        if (!(tolerance > 0.0) || double.IsInfinity(tolerance))
        {
            throw new InvalidOperationException($"Tolerance must be positive and finite, but is {tolerance}.");
        }
    }
}
