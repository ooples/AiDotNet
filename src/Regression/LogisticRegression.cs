using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Parameters;
using AiDotNet.Models.Results;
using AiDotNet.Optimizers;

namespace AiDotNet.Regression;

/// <summary>
/// Logistic regression: a linear classifier for two or more classes, with an L2, L1 or elastic net penalty.
/// </summary>
/// <remarks>
/// <para>
/// Two classes share one set of coefficients; more classes have one set each and are fitted together (the multinomial
/// or softmax model). Objective, defaults and results match scikit-learn's <c>LogisticRegression</c>.
/// </para>
/// <para><b>For Beginners:</b> Logistic regression decides which category something belongs to.
///
/// Think of deciding whether an email is spam:
/// - Each feature, such as a word in the email, gets a number that says how strongly it points to "spam"
/// - The numbers of an email are added up and turned into a probability between 0 and 1
/// - The most likely category is the prediction
///
/// <see cref="Predict"/> returns that category, using the labels you trained with. Call
/// <see cref="PredictProbabilities"/> when you need to know how sure the model is.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var features = new Matrix&lt;double&gt;(new double[,] { { 1.0, 1.1 }, { 1.2, 0.9 }, { 0.8, 1.0 }, { 5.0, 5.1 }, { 5.2, 4.9 }, { 4.8, 5.0 } });
/// var targets = new Vector&lt;double&gt;(new double[] { 0, 0, 0, 1, 1, 1 });
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new LogisticRegression&lt;double&gt;())
///     .Build(features, targets);
/// var prediction = result.Predict(new Matrix&lt;double&gt;(new double[,] { { 3.0, 3.0 } }));
/// </code>
/// </example>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Linear)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Applied Logistic Regression", "https://doi.org/10.1002/0471722146")]
public partial class LogisticRegression<T> : RegressionBase<T>, IFitReport<T>, ITrainingEpochReporter<T>
{
    private readonly LogisticRegressionOptions<T> _options;

    /// <summary>
    /// The coefficients of a fit on more than two classes, [classes, features + 1] with the intercept last; null for
    /// two classes, whose fit is <see cref="RegressionBase{T}.Coefficients"/> and
    /// <see cref="RegressionBase{T}.Intercept"/>.
    /// </summary>
    [FittedParameter(Availability = ParameterAvailability.Conditional)]
    private Matrix<T>? _multinomialWeights;

    private List<T> _classLabels = new List<T>();

    /// <summary>
    /// The number of classes of the fit. A file without it is converted or refused, see <see cref="RegisterState"/>.
    /// </summary>
    private int _fittedClasses;

    private int _solverUsed;
    private bool _converged;

    // -1 when the solver did not report it.
    private int _iterationCount = -1;
    private int _stopReason = -1;
    private string _stopMessage = string.Empty;
    private Vector<T> _objectiveHistory = new Vector<T>(0);

    /// <inheritdoc/>
    public override ModelOptions GetOptions() => _options;

    /// <summary>
    /// Creates the model.
    /// </summary>
    /// <param name="options">The options, or null for the defaults.</param>
    /// <param name="regularization">
    /// An L1, L2 or elastic net regularizer. When given, its strength and ratio are used instead of
    /// <see cref="LogisticRegressionOptions{T}.Alpha"/> and <see cref="LogisticRegressionOptions{T}.L1Ratio"/>.
    /// </param>
    public LogisticRegression(LogisticRegressionOptions<T>? options = null, IRegularization<T, Matrix<T>, Vector<T>>? regularization = null)
        : base(options ??= new LogisticRegressionOptions<T>(), regularization)
    {
        _options = options;
    }

    /// <summary>
    /// Always false: the fit is direct, so an optimizer must not start it from random parameters.
    /// </summary>
    public override bool SupportsParameterInitialization => false;

    /// <inheritdoc/>
    public override bool SupportsSampleWeights => true;

    /// <summary>
    /// Gets the class labels seen in training, in ascending order. Columns of
    /// <see cref="PredictProbabilities"/> follow this order.
    /// </summary>
    public IReadOnlyList<T> ClassLabels => _classLabels;

    /// <summary>
    /// Gets the solver that ran in training. It is never <see cref="LogisticSolverType.Auto"/> after training.
    /// </summary>
    public LogisticSolverType SolverUsed => (LogisticSolverType)_solverUsed;

    /// <summary>
    /// Gets how many iterations training took: passes over the data for Sag and Saga, steps for the other solvers. Null
    /// when a solver of your own does not report it, and before training.
    /// </summary>
    public int? IterationCount => _iterationCount < 0 ? null : _iterationCount;

    /// <summary>
    /// Gets whether training reached <see cref="LogisticRegressionOptions{T}.Tolerance"/>.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The model checks this itself on the coefficients it was given, also after a solver of your own. It is false when
    /// your solver reports that it did not converge. Null before training.
    /// </para>
    /// </remarks>
    public bool? Converged => _fittedClasses == 0 || SolverUsed == LogisticSolverType.Auto ? null : _converged;

    /// <summary>
    /// Gets why the solver stopped. Null when a solver of your own does not report it, and before training.
    /// </summary>
    public SolverStopReason? StopReason => _stopReason < 0 ? null : (SolverStopReason)_stopReason;

    /// <summary>Gets what a solver of your own said about why it stopped, or null.</summary>
    public string? StopMessage => _stopMessage.Length == 0 ? null : _stopMessage;

    /// <summary>
    /// Gets the training objective, the mean log loss plus the penalty, at the start and after every iteration. Null when
    /// a solver of your own does not report it, and before training.
    /// </summary>
    public Vector<T>? ObjectiveHistory => _objectiveHistory.Length == 0 ? null : _objectiveHistory.Clone();

    /// <summary>
    /// Gets or sets a function that is called after every iteration with the training objective. When it returns false,
    /// training stops there and the model keeps the coefficients found so far.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The builder sets this for its training callbacks, monitor, stopping criterion and cancellation. It is not saved.
    /// A solver of your own takes part when it implements <see cref="IConstrainedFunctionOptimizer{T}"/> and calls the
    /// function it is given.
    /// </para>
    /// </remarks>
    [Newtonsoft.Json.JsonIgnore]
    public Func<TrainingProgress<T>, bool>? TrainingEpochCallback { get; set; }

    /// <summary>
    /// Gets the coefficients, one row per class: [1, features] for two classes, where a positive value speaks for the
    /// second class, and [classes, features] for more.
    /// </summary>
    public Matrix<T> ClassCoefficients
    {
        get
        {
            RequireTrained();
            if (_multinomialWeights is { } weights) return weights.GetSubMatrix(0, 0, weights.Rows, weights.Columns - 1);
            return DoubleArrays.ToMatrix<T>(DoubleArrays.From(Coefficients), 1, Coefficients.Length);
        }
    }

    /// <summary>
    /// Gets the intercepts, one per row of <see cref="ClassCoefficients"/>.
    /// </summary>
    public Vector<T> ClassIntercepts
    {
        get
        {
            RequireTrained();
            return _multinomialWeights is { } weights
                ? weights.GetColumn(weights.Columns - 1)
                : new Vector<T>(new[] { Intercept });
        }
    }

    /// <summary>
    /// Fits the model.
    /// </summary>
    /// <param name="x">The features, one row per sample.</param>
    /// <param name="y">The class label of every row. Any two or more distinct values are accepted.</param>
    /// <exception cref="ArgumentException">
    /// The target is continuous or has a single class, or the lengths differ.
    /// </exception>
    public override void Train(Matrix<T> x, Vector<T> y) => TrainWeighted(x, y, null);

    /// <inheritdoc/>
    protected override void TrainWeighted(Matrix<T> x, Vector<T> y, Vector<T>? sampleWeights)
    {
        ValidationHelper<T>.ValidateInputData(x, y);
        RegressionTrainingRows.Validate(x, y);
        _options.Validate();
        var (encoded, labels) = ValidationHelper<T>.EncodeMulticlassTarget(y, nameof(LogisticRegression<T>));
        int classes = labels.Count;
        int features = x.Columns;
        int[] classOfRow = Array.ConvertAll(DoubleArrays.From(encoded), value => (int)value);
        double[]? given = sampleWeights is null ? null : DoubleArrays.From(sampleWeights);
        // Only the optional custom class-weight dictionary uses double keys. Preserve the
        // trained labels themselves in T for predictions and gradient matching.
        var weightKeys = DoubleArrays.From(new Vector<T>(labels));
        if (_options.ClassWeightMode == ClassWeightMode.Custom && weightKeys.Distinct().Count() != labels.Count)
            throw new ArgumentException("Custom class weights cannot distinguish these labels as double keys.", nameof(y));
        double[] classWeights = TrainingWeights.ForClasses(_options, weightKeys, classOfRow, given);
        double[]? weights = TrainingWeights.ForRows(given, classWeights, classOfRow, allowNegative: false);

        var (l1, l2) = GetPenalty();
        double alpha = l1 + l2;
        double l1Ratio = alpha > 0.0 ? l1 / alpha : 0.0;
        if (Regularization is NoRegularization<T, Matrix<T>, Vector<T>>)
        {
            alpha = _options.Alpha;
            l1Ratio = _options.L1Ratio;
        }

        RequirePerFeature(_options.PenaltyFactors, features, nameof(_options.PenaltyFactors));
        RequirePerFeature(_options.LowerBounds, features, nameof(_options.LowerBounds));
        RequirePerFeature(_options.UpperBounds, features, nameof(_options.UpperBounds));
        if (classes > 2 && _options.DecisionThreshold != 0.5)
        {
            throw new InvalidOperationException(
                $"DecisionThreshold applies to two classes, but the target has {classes}. Leave it at 0.5.");
        }

        var solver = _options.Solver is null ? _options.SolverType : LogisticSolverType.Custom;
        var constrained = _options.Solver as IConstrainedFunctionOptimizer<T>;
        int? usedSeed = null;
        Random StartSampling()
        {
            var random = FitSeed.Start(_options.Seed, out int seed);
            usedSeed = seed;
            return random;
        }

        var fit = LogisticFit.Fit(DoubleArrays.From(x), x.Rows, features, classOfRow, classes, weights, new LogisticFitSettings
        {
            Alpha = alpha,
            L1Ratio = l1Ratio,
            PenaltyFactors = _options.PenaltyFactors,
            LowerBounds = _options.LowerBounds,
            UpperBounds = _options.UpperBounds,
            Intercept = _options.UseIntercept,
            Tolerance = _options.Tolerance,
            MaxIterations = _options.MaxIterations,
            Solver = solver,
            CustomSolver = _options.Solver is null ? null : RunCustomSolver,
            CustomHandlesL1 = constrained?.SupportsL1Penalty ?? false,
            CustomHandlesBounds = constrained?.SupportsBounds ?? false,
            StartSampling = StartSampling,
            OnIteration = ProgressReporter(),
        });
        var search = fit.Search;
        if (!search.Converged && search.StopReason != SolverStopReason.StoppedByCallback)
        {
            System.Diagnostics.Trace.TraceWarning(
                $"[AiDotNet] Warning: LogisticRegression did not reach its tolerance. Solver: {fit.Solver}, iterations: " +
                $"{search.Iterations?.ToString() ?? "not reported"}, stop reason: {search.StopReason?.ToString() ?? "not reported"}. " +
                "Raise MaxIterations, scale the features or use a stronger penalty.");
        }

        _classLabels = labels;
        _fittedClasses = classes;
        _solverUsed = (int)fit.Solver;
        UsedSeed = usedSeed;
        _converged = search.Converged;
        _iterationCount = search.Iterations ?? -1;
        _stopReason = search.StopReason is { } reason ? (int)reason : -1;
        _stopMessage = search.StopMessage ?? string.Empty;
        _objectiveHistory = DoubleArrays.ToVector<T>(search.History ?? Array.Empty<double>());
        TrainingFeatureCount = features;
        if (classes == 2)
        {
            _multinomialWeights = null;
            Coefficients = DoubleArrays.ToVector<T>(fit.Coefficients);
            Intercept = NumOps.FromDouble(fit.Intercepts[0]);
            return;
        }

        // Each class has its own coefficients. The single vector of the base class reports how much a feature is used:
        // the mean absolute coefficient over the classes, zero exactly when no class uses the feature.
        var perClass = new double[classes * (features + 1)];
        var usage = new double[features];
        for (int c = 0; c < classes; c++)
        {
            int row = c * (features + 1);
            for (int j = 0; j < features; j++)
            {
                double value = fit.Coefficients[c * features + j];
                perClass[row + j] = value;
                usage[j] += Math.Abs(value) / classes;
            }

            perClass[row + features] = fit.Intercepts[c];
        }

        _multinomialWeights = DoubleArrays.ToMatrix<T>(perClass, classes, features + 1);
        Coefficients = DoubleArrays.ToVector<T>(usage);
        Intercept = NumOps.Zero;
    }

    // Turns iterations into the progress snapshots of the library's training callbacks.
    private Func<int, double, bool>? ProgressReporter()
    {
        if (TrainingEpochCallback is not { } callback) return null;
        var watch = System.Diagnostics.Stopwatch.StartNew();
        return (iteration, objective) => callback(new TrainingProgress<T>(
            iteration, _options.MaxIterations, NumOps.FromDouble(objective), metrics: null, elapsed: watch.Elapsed));
    }

    private static void RequirePerFeature(double[]? values, int features, string name)
    {
        if (values is not null && values.Length != features)
        {
            throw new ArgumentException($"{name} has {values.Length} entries for {features} features; give one per feature.");
        }
    }

    // Runs the caller's solver on the objective, in the model's numeric type.
    private LogisticCustomSolution RunCustomSolver(
        double[] start, Func<double[], (double Value, double[] Gradient)> objective, double[]? l1, double[]? lower, double[]? upper,
        Func<int, double, bool>? progress)
    {
        var solver = _options.Solver ?? throw new InvalidOperationException("No solver is configured.");
        var tolerance = NumOps.FromDouble(_options.Tolerance);
        var initial = DoubleArrays.ToVector<T>(start);
        (T objective, Vector<T> gradient) Evaluate(Vector<T> point)
        {
            var (value, gradient) = objective(DoubleArrays.From(point));
            return (NumOps.FromDouble(value), DoubleArrays.ToVector<T>(gradient));
        }

        // LogisticFit has already refused a penalty or bounds that the solver does not support.
        if (solver is not IConstrainedFunctionOptimizer<T> constrained)
        {
            return new LogisticCustomSolution
            {
                Parameters = DoubleArrays.From(solver.Minimize(initial, Evaluate, _options.MaxIterations, tolerance)),
            };
        }

        var result = constrained.Minimize(
            initial, Evaluate, DoubleArrays.ToVector<T>(l1 ?? new double[start.Length]),
            lower is null ? null : DoubleArrays.ToVector<T>(lower), upper is null ? null : DoubleArrays.ToVector<T>(upper),
            _options.MaxIterations, tolerance,
            progress is null ? null : (iteration, objective) => progress(iteration, NumOps.ToDouble(objective)));
        return new LogisticCustomSolution
        {
            Parameters = DoubleArrays.From(result.Parameters),
            Iterations = result.Iterations,
            Converged = result.Converged,
            StopReason = result.StopReason,
            StopMessage = result.StopMessage,
            History = result.ObjectiveHistory is { } history ? DoubleArrays.From(history) : null,
        };
    }

    /// <summary>
    /// Creates a gradient descent solver with <see cref="LogisticRegressionOptions{T}.LearningRate"/>, for
    /// <see cref="LogisticRegressionOptions{T}.Solver"/>.
    /// </summary>
    /// <returns>The solver.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> Gradient descent takes many small steps. It reaches the same answer as the built-in
    /// solver, only slower, and is here for comparison and teaching.
    /// </para>
    /// </remarks>
    public IFunctionOptimizer<T> CreateGradientDescentSolver()
        => GradientDescentOptimizer<T, Matrix<T>, Vector<T>>.CreateForFunction(
            new GradientDescentOptimizerOptions<T, Matrix<T>, Vector<T>>
            {
                InitialLearningRate = _options.LearningRate,
                EnableGradientClipping = false,
            });

    /// <summary>
    /// Computes the linear score of every row, before it is turned into a probability.
    /// </summary>
    /// <param name="x">The features, one row per sample.</param>
    /// <returns>[rows, 1] for two classes, where a positive score means the second class, and [rows, classes] for more.</returns>
    public Matrix<T> DecisionFunction(Matrix<T> x)
    {
        var (scores, columns) = Scores(x);
        return DoubleArrays.ToMatrix<T>(scores, x.Rows, columns);
    }

    // The scores, row-major: one column for two classes, one per class for more.
    private (double[] Values, int Columns) Scores(Matrix<T> x)
    {
        RequireTrained();
        if (x is null) throw new ArgumentNullException(nameof(x));
        if (x.Columns != Coefficients.Length)
        {
            throw new ArgumentException(
                $"The input has {x.Columns} features but the model was trained on {Coefficients.Length}.", nameof(x));
        }

        int rows = x.Rows;
        if (_multinomialWeights is not { } weights)
        {
            if (rows == 0) return (Array.Empty<double>(), 1);
            double intercept = NumOps.ToDouble(Intercept);
            double[] scores = DoubleArrays.From(x.Multiply(Coefficients));
            for (int i = 0; i < scores.Length; i++) scores[i] += intercept;
            return (scores, 1);
        }

        int classes = weights.Rows;
        if (rows == 0) return (Array.Empty<double>(), classes);
        int features = weights.Columns - 1;
        double[] weightValues = DoubleArrays.From(weights);
        var intercepts = new double[classes];
        int stride = features + 1;
        for (int c = 0; c < classes; c++) intercepts[c] = weightValues[c * stride + features];

        var transposedWeights = new Matrix<T>(features, classes);
        var dstSpan = transposedWeights.AsWritableSpan();
        var srcSpan = weights.AsSpan();
        for (int c = 0; c < classes; c++)
        {
            int srcOffset = c * stride;
            for (int j = 0; j < features; j++) dstSpan[j * classes + c] = srcSpan[srcOffset + j];
        }

        double[] multiScores = DoubleArrays.From(x.Multiply(transposedWeights));
        for (int i = 0; i < rows; i++)
        {
            int offset = i * classes;
            for (int c = 0; c < classes; c++) multiScores[offset + c] += intercepts[c];
        }

        return (multiScores, classes);
    }

    /// <summary>
    /// Computes the probability of every class for every row.
    /// </summary>
    /// <param name="x">The features, one row per sample.</param>
    /// <returns>[rows, classes], with columns in the order of <see cref="ClassLabels"/>. Each row sums to one.
    /// If the largest score overflows, the classes tied at that maximum share the probability equally.</returns>
    public Matrix<T> PredictProbabilities(Matrix<T> x)
    {
        if (typeof(T) == typeof(double))
        {
            var (scores, columns) = Scores(x);
            int rows = x.Rows;
            int classes = _fittedClasses;
            var result = new Matrix<T>(rows, classes);
            if (result is Matrix<double> resultD)
            {
                var dst = resultD.AsWritableSpan();
                for (int i = 0; i < rows; i++)
                {
                    int row = i * classes;
                    if (columns == 1)
                    {
                        double tail = Math.Exp(-Math.Abs(scores[i]));
                        int best = scores[i] > 0.0 ? 1 : 0;
                        double denom = 1.0 + tail;
                        dst[row + best] = 1.0 / denom;
                        dst[row + 1 - best] = tail / denom;
                        continue;
                    }

                    double largest = double.NegativeInfinity;
                    for (int c = 0; c < classes; c++) largest = Math.Max(largest, scores[row + c]);
                    if (double.IsInfinity(largest))
                    {
                        int ties = 0;
                        for (int c = 0; c < classes; c++) if (scores[row + c] == largest) ties++;
                        double share = 1.0 / ties;
                        for (int c = 0; c < classes; c++)
                            if (scores[row + c] == largest) dst[row + c] = share;
                        continue;
                    }

                    double total = 0.0;
                    for (int c = 0; c < classes; c++) total += dst[row + c] = Math.Exp(scores[row + c] - largest);
                    double invTotal = 1.0 / total;
                    for (int c = 0; c < classes; c++) dst[row + c] *= invTotal;
                }

                return result;
            }
        }

        return DoubleArrays.ToMatrix<T>(Probabilities(x), x.Rows, _fittedClasses);
    }

    private double[] Probabilities(Matrix<T> x)
    {
        var (scores, columns) = Scores(x);
        int classes = _fittedClasses;
        var probabilities = new double[x.Rows * classes];
        for (int i = 0; i < x.Rows; i++)
        {
            int row = i * classes;

            if (columns == 1)
            {
                // Use the non-positive exponent for both tails, including infinite margins.
                double tail = Math.Exp(-Math.Abs(scores[i]));
                int best = scores[i] > 0.0 ? 1 : 0;
                probabilities[row + best] = 1.0 / (1.0 + tail);
                probabilities[row + 1 - best] = tail / (1.0 + tail);
                continue;
            }

            double largest = double.NegativeInfinity;
            for (int c = 0; c < classes; c++) largest = Math.Max(largest, scores[row + c]);
            if (double.IsInfinity(largest))
            {
                int ties = 0;
                for (int c = 0; c < classes; c++) if (scores[row + c] == largest) ties++;
                for (int c = 0; c < classes; c++)
                    if (scores[row + c] == largest) probabilities[row + c] = 1.0 / ties;
                continue;
            }

            double total = 0.0;
            for (int c = 0; c < classes; c++) total += probabilities[row + c] = Math.Exp(scores[row + c] - largest);
            for (int c = 0; c < classes; c++) probabilities[row + c] /= total;
        }

        return probabilities;
    }

    /// <summary>
    /// Predicts the class label of every row.
    /// </summary>
    /// <param name="x">The features, one row per sample.</param>
    /// <returns>
    /// The most likely label of each row, as it was given in training. For two classes
    /// <see cref="LogisticRegressionOptions{T}.DecisionThreshold"/> can move the boundary.
    /// </returns>
    public override Vector<T> Predict(Matrix<T> x)
    {
        if (_fittedClasses == 2 && _options.DecisionThreshold != 0.5) return PredictAtThreshold(x);
        var (scores, columns) = Scores(x);
        var predictions = new T[x.Rows];
        for (int i = 0; i < predictions.Length; i++)
        {
            int best = 0;
            if (columns == 1)
            {
                best = scores[i] > 0.0 ? 1 : 0;
            }
            else
            {
                for (int c = 1; c < columns; c++)
                {
                    if (scores[i * columns + c] > scores[i * columns + best]) best = c;
                }
            }

            predictions[i] = _classLabels[best];
        }

        return new Vector<T>(predictions);
    }

    private Vector<T> PredictAtThreshold(Matrix<T> x)
    {
        double[] probabilities = Probabilities(x);
        var predictions = new T[x.Rows];
        for (int i = 0; i < predictions.Length; i++)
        {
            predictions[i] = _classLabels[probabilities[2 * i + 1] >= _options.DecisionThreshold ? 1 : 0];
        }

        return new Vector<T>(predictions);
    }

    /// <summary>
    /// Computes the gradient of the mean log loss with respect to <see cref="RegressionBase{T}.GetParameters"/>,
    /// without the penalty.
    /// </summary>
    /// <param name="input">The features, one row per sample.</param>
    /// <param name="target">The class label of every row.</param>
    /// <param name="lossFunction">Not supported: the model has its own loss.</param>
    /// <returns>The gradient.</returns>
    public override Vector<T> ComputeGradients(Matrix<T> input, Vector<T> target, ILossFunction<T>? lossFunction = null)
    {
        if (lossFunction is not null)
        {
            throw new NotSupportedException("LogisticRegression is defined by its log loss and cannot use another loss function.");
        }

        double[] probabilities = Probabilities(input);
        double[] rows = DoubleArrays.From(input);
        var truths = target.ToArray();
        if (input.Rows != target.Length)
        {
            throw new ArgumentException($"There are {target.Length} labels for {input.Rows} rows.", nameof(target));
        }

        int features = input.Columns;
        int outputs = _multinomialWeights is null ? 1 : _fittedClasses;
        var sums = new double[outputs * (features + 1)];
        for (int i = 0; i < input.Rows; i++)
        {
            int truth = _classLabels.IndexOf(truths[i]);
            if (truth < 0) throw new ArgumentException($"Label {truths[i]} was not seen in training.", nameof(target));
            for (int c = 0; c < outputs; c++)
            {
                int column = outputs == 1 ? 1 : c;
                double residual = probabilities[i * _fittedClasses + column] - (truth == column ? 1.0 : 0.0);
                int start = c * (features + 1);
                for (int j = 0; j < features; j++) sums[start + j] += residual * rows[i * features + j];
                sums[start + features] += residual;
            }
        }

        // Two classes: the coefficients, then the intercept if there is one. More classes: the vector and intercept of
        // the base class only summarize the fit and do not affect predictions, then one row per class.
        int summary = outputs == 1 ? 0 : features + (HasIntercept ? 1 : 0);
        int own = outputs == 1 && !HasIntercept ? features : sums.Length;
        var gradient = new double[summary + own];
        for (int u = 0; u < own; u++)
        {
            bool unusedIntercept = !HasIntercept && u % (features + 1) == features;
            gradient[summary + u] = unusedIntercept ? 0.0 : sums[u] / input.Rows;
        }

        return DoubleArrays.ToVector<T>(gradient);
    }

    /// <inheritdoc/>
    public override IFullModel<T, Matrix<T>, Vector<T>> WithParameters(Vector<T> parameters)
    {
        // The class labels are not parameters, so the copy starts from the fitted model.
        var copy = (LogisticRegression<T>)Clone();
        copy.SetParameters(parameters);
        return copy;
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Two kinds of earlier files hold the same model and load: two-class files with a seed entry, and files of the
    /// multinomial model that this class replaced, whose weights have the same layout. The releases through 0.237.1 wrote
    /// no seed entry; their coefficients come from another fit, so their files are refused.
    /// </remarks>
    protected override void RegisterState(ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        const string removed = "MultinomialLogisticRegression.";
        state.DeclareObject<List<T>>(removed + "_classLabels", () => null, labels => _classLabels = labels ?? new List<T>());
        state.Declare(removed + "_coefficients", () => (Matrix<T>?)null, weights => _multinomialWeights = weights);
        state.DeclareInt32(removed + "_numClasses", () => 0, classes => _fittedClasses = classes);
        foreach (string name in new[] { "_classLabels", "_coefficients", "_numClasses" })
            state.ReadOnlyFromLegacyPayloads(removed + name);

        state.StageWhenAbsent("LogisticRegression._fittedClasses", keys =>
        {
            bool Holds(params string[] names) => keys is not null && names.All(name => keys.Contains(name));
            // The files converted below never say which solver ran. A file that does was written by this version and lost its
            // class count: taking it for one of two classes would misread a fit on more.
            if (Holds("LogisticRegression._solverUsed"))
            {
                throw new System.IO.InvalidDataException(
                    "This file does not say how many classes its logistic regression was fitted on, so it cannot be " +
                    "restored. Train a new model with LogisticRegression and save it.");
            }

            bool multinomial = Holds(removed + "_classLabels", removed + "_coefficients", removed + "_numClasses");
            if (!Holds(nameof(UsedSeed)) || !(multinomial || Holds("LogisticRegression._classLabels")))
            {
                throw new System.IO.InvalidDataException(
                    "This file was saved by a version whose logistic regression was fitted differently, and it cannot be " +
                    "converted. Train a new model with LogisticRegression and save it.");
            }

            // Runs before the entries of the file are installed. Those files do not say how the solver ended.
            return () =>
            {
                _fittedClasses = 2;
                _multinomialWeights = null;
                _solverUsed = 0;
                _converged = false;
                _iterationCount = -1;
                _stopReason = -1;
                _stopMessage = string.Empty;
                _objectiveHistory = new Vector<T>(0);
            };
        });
    }

    private void RequireTrained()
    {
        if (_fittedClasses == 0) throw new InvalidOperationException("The model must be trained first. Call Train.");
    }
}
