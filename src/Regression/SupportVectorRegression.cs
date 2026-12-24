using AiDotNet.Attributes;
using AiDotNet.Classification.SVM;
using AiDotNet.Enums;
using AiDotNet.Solvers.QuadraticProgramming;

namespace AiDotNet.Regression;

/// <summary>
/// Implements Support Vector Regression (SVR), which creates a regression model by finding
/// a hyperplane that lies within a specified margin (epsilon) of the training data.
/// This approach is effective for both linear and nonlinear regression problems.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (typically float or double).</typeparam>
/// <remarks>
/// <para>
/// Support Vector Regression (SVR) works by:
/// - Transforming data into a higher-dimensional space using kernel functions
/// - Finding the optimal hyperplane that fits within an epsilon-width tube around the data
/// - Using only a subset of the training examples (support vectors) to make predictions
/// - Balancing model complexity and training error through the C parameter
/// 
/// Unlike traditional regression methods that minimize squared errors, SVR aims to find
/// a function that deviates from training data by no more than epsilon while remaining as flat as possible.
/// </para>
/// <para><b>For Beginners:</b> Support Vector Regression is like creating a tunnel through your data.
/// 
/// Think of it like this:
/// - You want to draw a line (or curve) through your data points
/// - Instead of drawing the line directly through the points, you create a tunnel of a certain width
/// - You try to include as many points as possible inside this tunnel
/// - Points on its edge or outside are called "support vectors"; they alone define its shape
/// 
/// For example, when predicting house prices, SVR would create a tunnel through the data
/// that captures the general trend while allowing some houses to fall outside the tunnel
/// if they're unusually priced for their features.
/// </para>
/// <para>
/// The model is that of LIBSVM and scikit-learn's SVR: it minimizes 1/2 |w|^2 + C sum_i max(0, |y_i - f(x_i)| - epsilon),
/// where the weight of a row multiplies its C.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a Support Vector Regression with epsilon-tube fitting
/// var options = new SupportVectorRegressionOptions();
///
/// // Prepare training data: 6 samples with 2 features each
/// var features = new Matrix&lt;double&gt;(new double[,] { { 1, 2 }, { 3, 4 }, { 5, 6 }, { 7, 8 }, { 9, 10 }, { 11, 12 } });
/// var targets = new Vector&lt;double&gt;(new double[] { 3.0, 7.1, 11.0, 15.2, 19.0, 23.1 });
///
/// // Train with kernel-based epsilon-insensitive loss
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new SupportVectorRegression&lt;double&gt;(options))
///     .Build(features, targets);
///
/// // Predict for a new sample
/// var newSample = new Matrix&lt;double&gt;(new double[,] { { 13, 14 } });
/// var prediction = result.Predict(newSample);
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.SVM)]
[ModelCategory(ModelCategory.Kernel)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("A Tutorial on Support Vector Regression", "https://doi.org/10.1023/B:STCO.0000035301.49549.88", Year = 2004, Authors = "Alex J. Smola, Bernhard Scholkopf")]
public partial class SupportVectorRegression<T> : NonLinearRegressionBase<T>, IFitReport<T>, ITrainingEpochReporter<T>
{
    // What prediction needs from the options. It is saved with the model, so changing an option does not change a trained model.
    private int _fitKernel;
    private double _fitGamma;
    private double _fitCoef0;
    private int _fitDegree;

    // With a precomputed kernel, the support vectors as columns of the kernel matrix.
    private int[] _supportRows = Array.Empty<int>();

    // Turns the state of an older file into this version's; set while such a file is read.
    private Action? _restoreOlder;

    private int _iterationCount = -1;
    private int _stopReason = -1;
    private string _stopMessage = string.Empty;
    private Vector<T> _objectiveHistory = new Vector<T>(0);

    /// <summary>
    /// Creates a support vector regression.
    /// </summary>
    /// <param name="options">The options, or null for scikit-learn's defaults.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> Start with the defaults and scale your features to similar ranges. If the predictions are too
    /// flat, raise C; if they follow the noise, lower it or raise Epsilon.</para>
    /// </remarks>
    public SupportVectorRegression(SupportVectorRegressionOptions? options = null)
        : base(options ?? new SupportVectorRegressionOptions())
    {
    }

    private new SupportVectorRegressionOptions Options => (SupportVectorRegressionOptions)base.Options;

    /// <inheritdoc/>
    public override ModelOptions GetOptions() => Options;

    /// <inheritdoc/>
    /// <remarks>False: training starts from zero, so there is nothing to initialize.</remarks>
    public override bool SupportsParameterInitialization => false;

    /// <inheritdoc/>
    public override bool SupportsSampleWeights => true;

    /// <summary>
    /// Gets how many steps the solver took, or null before training. A step changes two multipliers.
    /// </summary>
    public int? IterationCount => _iterationCount < 0 ? null : _iterationCount;

    /// <summary>
    /// Gets whether training met <see cref="NonLinearRegressionOptions.Tolerance"/>, or null before training.
    /// </summary>
    public bool? Converged => _stopReason < 0 ? null : _stopReason == (int)SolverStopReason.Converged;

    /// <summary>Gets why training stopped, or null before training.</summary>
    public SolverStopReason? StopReason => _stopReason < 0 ? null : (SolverStopReason)_stopReason;

    /// <summary>Gets what went wrong in training, or null when nothing did.</summary>
    public string? StopMessage => _stopMessage.Length == 0 ? null : _stopMessage;

    /// <summary>
    /// Gets the dual objective, which training minimizes, or null before training: at the start and after every round of up
    /// to 1,000 solver steps.
    /// </summary>
    public Vector<T>? ObjectiveHistory => _objectiveHistory.Length == 0 ? null : _objectiveHistory.Clone();

    /// <inheritdoc/>
    /// <remarks>
    /// It is called after every round of up to 1,000 solver steps with the dual objective. Returning false ends the
    /// search; the model can still predict.
    /// </remarks>
    [Newtonsoft.Json.JsonIgnore]
    public Func<TrainingProgress<T>, bool>? TrainingEpochCallback { get; set; }

    private bool IsPrecomputed => _fitKernel == (int)KernelType.Precomputed;

    /// <inheritdoc/>
    public override void Train(Matrix<T> x, Vector<T> y) => TrainWeighted(x, y, null);

    /// <inheritdoc/>
    protected override void OptimizeModel(Matrix<T> x, Vector<T> y) => TrainWeighted(x, y, null);

    /// <inheritdoc/>
    protected override void TrainWeighted(Matrix<T> x, Vector<T> y, Vector<T>? sampleWeights)
    {
        Options.Validate();
        ValidationHelper<T>.ValidateInputData(x, y);
        bool precomputed = Options.KernelType == KernelType.Precomputed;
        if (precomputed && x.Rows != x.Columns)
        {
            throw new ArgumentException(
                $"A precomputed kernel must be a square matrix of the training rows, but is {x.Rows} by {x.Columns}.", nameof(x));
        }

        double[] values = SvmTrainingRows.Finite(x, nameof(x)), targets = DoubleArrays.From(y);
        if (targets.Any(value => double.IsNaN(value) || double.IsInfinity(value)))
        {
            throw new ArgumentException("The targets must not be NaN or infinite.", nameof(y));
        }

        double[]? weights = sampleWeights is null ? null : TrainingWeights.Validate(sampleWeights, x.Rows, allowNegative: false);
        int[] rows = Enumerable.Range(0, x.Rows).Where(i => weights is null || weights[i] > 0.0).ToArray();
        if (rows.Length == 0) throw new ArgumentException("Every row has weight zero.", nameof(sampleWeights));

        double gamma = Options.Gamma > 0.0 ? Options.Gamma : KernelMap.ChooseGamma(Options.GammaMode, values, x.Columns);
        var kernel = new KernelMap(Options.KernelType, gamma, Options.Coef0, Options.PolynomialDegree);

        // Two multipliers per row, one for each side of the tube (Smola and Scholkopf, equation 10):
        // minimize 1/2 (a - b)'K(a - b) + epsilon sum(a + b) - y'(a - b) with sum(a - b) = 0 and 0 <= a, b <= C.
        int count = rows.Length;
        var problem = new KernelDualProblem
        {
            Signs = new double[2 * count], Linear = new double[2 * count], Upper = new double[2 * count],
        };
        for (int i = 0; i < count; i++)
        {
            (problem.Signs[i], problem.Signs[count + i]) = (1.0, -1.0);
            problem.Linear[i] = Options.Epsilon - targets[rows[i]];
            problem.Linear[count + i] = Options.Epsilon + targets[rows[i]];
            problem.Upper[i] = problem.Upper[count + i] = Options.C * (weights is null ? 1.0 : weights[rows[i]]);
        }

        var solution = new KernelDualSolver(values, x.Columns, rows, kernel, Options.CacheSize)
            .Solve(problem, Options.Tolerance, Options.MaxIterations, Options.Shrinking, ProgressReporter());

        var coefficients = Enumerable.Range(0, count).Select(i => solution.Alphas[i] - solution.Alphas[count + i]).ToArray();
        int[] support = Enumerable.Range(0, count).Where(i => coefficients[i] != 0.0).ToArray();
        _supportRows = precomputed ? Array.ConvertAll(support, i => rows[i]) : Array.Empty<int>();
        SupportVectors = precomputed || support.Length == 0
            ? new Matrix<T>(0, x.Columns)
            : x.GetRows(Array.ConvertAll(support, i => rows[i]));
        Alphas = DoubleArrays.ToVector<T>(Array.ConvertAll(support, i => coefficients[i]));
        B = NumOps.FromDouble(solution.Bias[0]);
        _fitKernel = (int)Options.KernelType;
        _fitGamma = gamma;
        _fitCoef0 = Options.Coef0;
        _fitDegree = Options.PolynomialDegree;
        _iterationCount = solution.Steps;
        _stopReason = (int)solution.StopReason;
        _objectiveHistory = DoubleArrays.ToVector<T>(solution.History);
        _stopMessage = solution.StopReason switch
        {
            SolverStopReason.IterationLimit =>
                $"Training reached MaxIterations ({Options.MaxIterations} steps) before the tolerance. Raise it, or scale the features.",
            SolverStopReason.NoProgress =>
                "Rounding errors kept the solution above the tolerance. Raise Tolerance, or scale the features.",
            _ => string.Empty,
        };
        if (_stopMessage.Length > 0) System.Diagnostics.Trace.TraceWarning($"[AiDotNet] Warning: {TrainingWeights.NameOf(this)}: {_stopMessage}");
    }

    private Func<int, double, bool>? ProgressReporter()
    {
        if (TrainingEpochCallback is not { } callback) return null;
        var watch = System.Diagnostics.Stopwatch.StartNew();
        // The number of rounds is not known in advance.
        return (round, objective) => callback(new TrainingProgress<T>(
            round, 0, NumOps.FromDouble(objective), metrics: null, elapsed: watch.Elapsed));
    }

    /// <summary>
    /// Predicts the target of every row: the sum of the coefficients times the kernel with the support vectors, plus a constant.
    /// </summary>
    /// <param name="input">The rows. For a precomputed kernel, their kernel with the training rows.</param>
    /// <returns>One prediction per row.</returns>
    public override Vector<T> Predict(Matrix<T> input)
    {
        if (SupportVectors.Columns == 0) throw new InvalidOperationException("Model must be trained before prediction.");
        if (input.Columns != SupportVectors.Columns)
        {
            throw new ArgumentException(
                $"The input has {input.Columns} columns but the model was trained on {SupportVectors.Columns}.", nameof(input));
        }

        var kernel = new KernelMap((KernelType)_fitKernel, _fitGamma, _fitCoef0, _fitDegree);
        var support = IsPrecomputed
            ? kernel.Points(Array.Empty<double>(), input.Columns, _supportRows)
            : kernel.Points(DoubleArrays.From(SupportVectors), input.Columns, Enumerable.Range(0, SupportVectors.Rows).ToArray());
        if (Alphas.Length != support.Count)
        {
            throw new InvalidOperationException($"The model has {support.Count} support vectors but {Alphas.Length} coefficients.");
        }

        return DoubleArrays.ToVector<T>(KernelClassifierFit.Decide(
            SvmTrainingRows.Finite(input, nameof(input)), input.Rows, input.Columns, support, kernel,
            DoubleArrays.From(Alphas), new[] { NumOps.ToDouble(B) }));
    }

    /// <inheritdoc/>
    protected override T PredictSingle(Vector<T> input) => Predict(RegressionEngineOps2.AsRowMatrix(input))[0];

    /// <inheritdoc/>
    /// <remarks>With a precomputed kernel these are the training rows that are support vectors.</remarks>
    public override IEnumerable<int> GetActiveFeatureIndices() => IsPrecomputed ? _supportRows.ToArray() : base.GetActiveFeatureIndices();

    /// <inheritdoc/>
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);

        // Older versions kept two copies of the options, and some saved a linear least-squares fit in place of a machine.
        var fitOptions = new SupportVectorRegressionOptions();
        bool linear = false, scalesGamma = false;
        Vector<T>? coefficients = null;
        T intercept = NumOps.Zero;
        state.DeclareOptions("SupportVectorRegression._options", () => fitOptions);
        state.DeclareBoolean("SupportVectorRegression._useOLS", () => linear, value => linear = value);
        state.DeclareBoolean("SupportVectorRegression._scaleGamma", () => scalesGamma, value => scalesGamma = value);
        state.Declare("SupportVectorRegression._olsCoefficients", () => coefficients, (Vector<T>? value) => coefficients = value);
        state.DeclareScalar("SupportVectorRegression._olsIntercept", () => intercept, value => intercept = value);
        foreach (string field in new[] { "_options", "_useOLS", "_scaleGamma", "_olsCoefficients", "_olsIntercept" })
        {
            state.ReadOnlyFromLegacyPayloads($"SupportVectorRegression.{field}");
        }

        state.DeclareLayoutVersion("SupportVectorRegression.$layout", 1, saved =>
        {
            // The options and support vectors are read after the state, so the change has to wait for them.
            var (older, isLinear, isScaled, weights, constant) = (fitOptions, linear, scalesGamma, coefficients, intercept);
            _restoreOlder = saved == 0 ? () => RestoreOlderLayout(older, isLinear ? weights : null, constant, isScaled) : null;
            (fitOptions, linear, scalesGamma, coefficients) = (new SupportVectorRegressionOptions(), false, false, null);
        });
    }

    private protected override void AfterDeserialize()
    {
        _restoreOlder?.Invoke();
        _restoreOlder = null;
    }

    private void RestoreOlderLayout(SupportVectorRegressionOptions fitOptions, Vector<T>? linearFit, T intercept, bool scalesGamma)
    {
        // The base class holds the options the prediction used, in some versions without those of the fit.
        var used = base.Options;
        var options = used as SupportVectorRegressionOptions ?? new SupportVectorRegressionOptions
        {
            C = fitOptions.C, Epsilon = fitOptions.Epsilon, Tolerance = fitOptions.Tolerance, Seed = fitOptions.Seed,
            KernelType = used.KernelType, Coef0 = used.Coef0, PolynomialDegree = used.PolynomialDegree, Gamma = used.Gamma,
        };
        base.Options = options;

        // Those versions limited passes over the data, not solver steps.
        options.MaxIterations = -1;
        _supportRows = Array.Empty<int>();
        _iterationCount = -1;
        _stopReason = -1;
        _stopMessage = string.Empty;
        _objectiveHistory = new Vector<T>(0);
        _fitKernel = (int)options.KernelType;
        _fitGamma = options.Gamma;
        _fitCoef0 = options.Coef0;
        _fitDegree = options.PolynomialDegree;

        // The gamma chosen from the data was written over the setting.
        if (scalesGamma) options.Gamma = 0.0;
        if (linearFit is null) return;

        // A linear fit is a linear kernel with the coefficients as its one support vector.
        _fitKernel = (int)KernelType.Linear;
        SupportVectors = RegressionEngineOps2.AsRowMatrix(linearFit);
        Alphas = Engine.Fill(1, NumOps.One);
        B = intercept;
    }

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = base.GetModelMetadata();
        metadata.AdditionalInfo["Epsilon"] = Options.Epsilon;
        metadata.AdditionalInfo["C"] = Options.C;
        metadata.AdditionalInfo["Gamma"] = Options.Gamma > 0.0 ? Options.Gamma : Options.GammaMode.ToString().ToLowerInvariant();
        metadata.AdditionalInfo["SupportVectorsCount"] = Alphas.Length;
        return metadata;
    }

    /// <inheritdoc/>
    protected override IFullModel<T, Matrix<T>, Vector<T>> CreateInstance() => new SupportVectorRegression<T>(Options);
}
