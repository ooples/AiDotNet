using AiDotNet.Attributes;
using AiDotNet.Classification;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Models.Parameters;
using AiDotNet.Solvers.QuadraticProgramming;

namespace AiDotNet.Classification.SVM;

/// <summary>
/// Base class for Support Vector Machine classifiers.
/// </summary>
/// <typeparam name="T">The numeric data type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// Support Vector Machines (SVMs) are powerful classifiers that find the optimal
/// hyperplane separating classes with maximum margin. This base class provides
/// common functionality for SVM implementations.
/// </para>
/// <para><b>Saved model compatibility.</b> SVC and NuSVC now store support-vector coefficients.
/// Readers through 0.238.0 expect the original training rows and multipliers. Keep the runtime version
/// and its matching model artifact together during deployment and rollback. Verify a prediction on a
/// known input after restoring the pair because an older reader can load a file without restoring the fit.</para>
/// <para>
/// <b>For Beginners:</b>
/// SVMs are like finding the best possible line (or curve) to separate different groups.
/// Unlike other methods that just find "a" line that works, SVMs find "the best" line
/// by maximizing the gap (margin) between the line and the nearest points from each class.
///
/// Key SVM concepts:
/// - Margin: The gap between the decision boundary and the nearest training points
/// - Support Vectors: The training points closest to the decision boundary
/// - Kernel Trick: A way to handle non-linear boundaries without explicitly computing new features
/// </para>
/// </remarks>
public abstract partial class SVMBase<T> : ProbabilisticClassifierBase<T>, IDecisionFunctionClassifier<T>,
    IParameterizable<T, Matrix<T>, Vector<T>>, IFitReport<T>, ITrainingEpochReporter<T>
{
    /// <summary>
    /// Gets the SVM specific options.
    /// </summary>
    protected new SVMOptions<T> Options => (SVMOptions<T>)base.Options;

    /// <summary>
    /// The support vectors learned during training, ordered by class. Null for a precomputed kernel.
    /// </summary>
    protected Matrix<T>? _supportVectors;

    /// <summary>
    /// The dual coefficients: one row per two-class machine, one column per support vector.
    /// </summary>
    [FittedParameter(Availability = ParameterAvailability.Conditional)]
    protected Matrix<T>? _dualCoef;

    /// <summary>
    /// The bias terms for each classifier.
    /// </summary>
    [FittedParameter]
    protected Vector<T>? _intercept;

    // The support vectors as row numbers of the training data; a precomputed kernel needs nothing else.
    private int[] _supportRows = Array.Empty<int>();

    // Zero before training.
    private int _machines;

    // What prediction needs from the options. It is saved with the model, so a loaded model predicts the same.
    private int _fitKernel;
    private bool _fitCustomKernel;
    [NonSerialized] private IKernelFunction<T>? _trainedCustomKernel;
    private double _fitGamma;
    private double _fitCoef0;
    private int _fitDegree;
    private bool _fitOneVsRest;
    private bool _fitBreakTies;
    private double _fitThreshold = 0.5;

    // Per machine, the sigmoid that turns decisions into probabilities; empty without SVMOptions.Probability.
    private Vector<double> _slopes = new Vector<double>(0);
    private Vector<double> _offsets = new Vector<double>(0);

    // Cached prediction-time double views to avoid copying support vectors, dual coefficients, and intercepts on every Predict call.
    [NonSerialized] private KernelMap? _cachedKernel;
    [NonSerialized] private KernelPoints? _cachedSupportPoints;
    [NonSerialized] private double[]? _cachedDualCoef;
    [NonSerialized] private double[]? _cachedIntercept;
    [NonSerialized] private Matrix<T>? _cachedDualCoefSource;
    [NonSerialized] private Vector<T>? _cachedInterceptSource;
    [NonSerialized] private Matrix<T>? _cachedSupportVectorsSource;
    [NonSerialized] private int[]? _cachedSupportRowsSource;

    private int _iterationCount = -1;
    private int _stopReason = -1;
    private string _stopMessage = string.Empty;
    private Vector<T> _objectiveHistory = new Vector<T>(0);

    /// <inheritdoc/>
    /// <remarks>Null for a precomputed kernel, where the training rows themselves are unknown.</remarks>
    public Matrix<T>? SupportVectors => _supportVectors;

    /// <inheritdoc/>
    public int NSupportVectors => _machines > 0 ? _supportRows.Length : _supportVectors?.Rows ?? 0;

    /// <summary>
    /// Gets how many steps the solver took, summed over the two-class machines, or null before training. A step changes
    /// two multipliers. The steps of the probability calibration are not counted.
    /// </summary>
    public int? IterationCount => _iterationCount < 0 ? null : _iterationCount;

    /// <summary>
    /// Gets whether every machine met <see cref="SVMOptions{T}.Tolerance"/>, or null before training.
    /// </summary>
    public bool? Converged => _stopReason < 0 ? null : _stopReason == (int)SolverStopReason.Converged;

    /// <summary>Gets why training stopped, or null before training.</summary>
    public SolverStopReason? StopReason => _stopReason < 0 ? null : (SolverStopReason)_stopReason;

    /// <summary>Gets what went wrong in training, or null when nothing did.</summary>
    public string? StopMessage => _stopMessage.Length == 0 ? null : _stopMessage;

    /// <summary>
    /// Gets the dual objective, which training minimizes, or null before training.
    /// </summary>
    /// <remarks>
    /// The first value is the one at the start; one more follows for every round of up to 1,000 solver steps. With more
    /// than two classes the machines are solved one after another and the objective is summed over them.
    /// </remarks>
    public Vector<T>? ObjectiveHistory => _objectiveHistory.Length == 0 ? null : _objectiveHistory.Clone();

    /// <inheritdoc/>
    /// <remarks>
    /// It is called after every round of up to 1,000 solver steps with the dual objective. Returning false ends the
    /// search. Calibration rounds also report their fold objective after the decision
    /// machines finish. A stopped fit can still predict, without partial probabilities.
    /// </remarks>
    [Newtonsoft.Json.JsonIgnore]
    public Func<TrainingProgress<T>, bool>? TrainingEpochCallback { get; set; }

    /// <summary>
    /// Initializes a new instance of the SVMBase class.
    /// </summary>
    /// <param name="options">Configuration options for the SVM.</param>
    protected SVMBase(SVMOptions<T>? options = null)
        : base(options ?? new SVMOptions<T>(), null, new HingeLoss<T>())
    {
    }

    /// <inheritdoc/>
    public abstract Matrix<T> DecisionFunction(Matrix<T> input);

    /// <inheritdoc/>
    internal override bool GivesProbabilities => _machines > 0 ? _slopes.Length > 0 : Options.Probability;

    /// <summary>
    /// Trains the two-class machines.
    /// </summary>
    /// <param name="x">The training rows, or their kernel matrix for a precomputed kernel.</param>
    /// <param name="y">The labels.</param>
    /// <param name="sampleWeights">A weight per row, or null.</param>
    /// <param name="nu">The nu of the nu formulation, or null for the C formulation.</param>
    private protected void TrainKernelMachines(Matrix<T> x, Vector<T> y, Vector<T>? sampleWeights, double? nu)
    {
        Options.Validate();
        // Training callbacks may edit the options for a later run. The current
        // solution and its prediction path must keep the same kernel and layout.
        var kernelType = Options.Kernel;
        var custom = Options.CustomKernel;
        double coef0 = Options.Coef0, threshold = Options.DecisionThreshold;
        int degree = Options.Degree, maxSteps = Options.MaxIterations;
        bool oneVsRest = Options.OneVsRest, breakTies = Options.BreakTies, probability = Options.Probability;
        bool precomputed = custom is null && kernelType == KernelType.Precomputed;
        if (precomputed && x.Rows != x.Columns)
        {
            throw new ArgumentException(
                $"A precomputed kernel must be a square matrix of the training rows, but is {x.Rows} by {x.Columns}.", nameof(x));
        }

        var data = SvmTrainingRows<T>.Create(x, y, sampleWeights, Options, balanceBySampleWeight: false);
        int classes = data.Labels.Length;
        if (classes > 2 && threshold != 0.5)
        {
            throw new InvalidOperationException(
                $"DecisionThreshold applies to two classes, but the target has {classes}. Leave it at 0.5.");
        }

        int usedSeed = 0;
        var random = probability ? FitSeed.Start(Options.Seed, out usedSeed) : null;

        double gamma = Options.Gamma ?? KernelMap.ScaleGamma(data.Values, x.Columns);
        var fit = KernelClassifierFit.Fit(
            data.Values, x.Columns, data.ClassOfRow, classes, data.Weights,
            new KernelMap(kernelType, gamma, coef0, degree, CustomKernel(custom)),
            new KernelClassifierSettings
            {
                C = Options.C,
                Nu = nu,
                Tolerance = Options.Tolerance,
                MaxSteps = maxSteps,
                Shrinking = Options.Shrinking,
                CacheMegabytes = Options.CacheSize,
                OneVsRest = oneVsRest,
                CalibrationFolds = probability ? Options.CalibrationFolds : 0,
                Random = random,
                OnRound = ProgressReporter(),
            });

        NumFeatures = x.Columns;
        ClassLabels = new Vector<T>(data.Labels);
        NumClasses = classes;
        TaskType = InferTaskType(y);
        UsedSeed = probability ? usedSeed : null;
        _fitKernel = (int)kernelType;
        _fitCustomKernel = custom is not null;
        _trainedCustomKernel = custom;
        _fitGamma = gamma;
        _fitCoef0 = coef0;
        _fitDegree = degree;
        _fitOneVsRest = oneVsRest;
        _fitBreakTies = breakTies;
        // A probability threshold has no meaning if calibration was interrupted.
        _fitThreshold = fit.Slopes is null ? 0.5 : threshold;
        _supportRows = fit.SupportRows;
        _supportVectors = precomputed || fit.SupportRows.Length == 0 ? null : x.GetRows(fit.SupportRows);
        _dualCoef = DoubleArrays.ToMatrix<T>(fit.Coefficients, fit.Intercepts.Length, fit.SupportRows.Length);
        _intercept = DoubleArrays.ToVector<T>(fit.Intercepts);
        _cachedKernel = null;
        _cachedSupportPoints = null;
        _cachedDualCoef = fit.Coefficients;
        _cachedIntercept = fit.Intercepts;
        _cachedDualCoefSource = _dualCoef;
        _cachedInterceptSource = _intercept;
        _cachedSupportVectorsSource = _supportVectors;
        _cachedSupportRowsSource = _supportRows;
        _slopes = new Vector<double>(fit.Slopes ?? Array.Empty<double>());
        _offsets = new Vector<double>(fit.Offsets ?? Array.Empty<double>());
        _machines = fit.Intercepts.Length;
        _iterationCount = fit.Steps;
        _stopReason = (int)fit.StopReason;
        _objectiveHistory = DoubleArrays.ToVector<T>(fit.History);
        _stopMessage = fit.StopReason switch
        {
            SolverStopReason.StoppedByCallback when probability =>
                "Training stopped before probability calibration finished. Decisions and predictions are available without probabilities.",
            SolverStopReason.IterationLimit =>
                $"A machine reached MaxIterations ({maxSteps} steps) before the tolerance. Raise it, or scale the features.",
            SolverStopReason.NoProgress =>
                "Rounding errors kept a machine above the tolerance. Raise Tolerance, or scale the features.",
            _ => fit.NoMargin
                ? "The margin is zero to within the tolerance, so the decision values mean little. Raise nu, or use a kernel " +
                  "that separates the classes."
                : string.Empty,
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

    private Func<double[], double[], double>? CustomKernel(IKernelFunction<T>? kernel)
    {
        if (kernel is null) return null;
        var ops = NumOps;
        return (a, b) => ops.ToDouble(kernel.Calculate(
            new Vector<T>(Array.ConvertAll(a, ops.FromDouble)), new Vector<T>(Array.ConvertAll(b, ops.FromDouble))));
    }

    // The decision of every machine for every row.
    private double[] MachineDecisions(Matrix<T> input)
    {
        if (_machines == 0 || _dualCoef is null || _intercept is null)
        {
            throw new InvalidOperationException("Model must be trained before prediction.");
        }

        if (input.Columns != NumFeatures)
        {
            throw new ArgumentException(
                $"The input has {input.Columns} columns but the model was trained on {NumFeatures}.", nameof(input));
        }

        var custom = _trainedCustomKernel ?? Options.CustomKernel;
        if (_fitCustomKernel && custom is null)
        {
            throw new InvalidOperationException(
                "This model was trained with a kernel of your own, which is not saved with it. Set CustomKernel in the options.");
        }

        KernelMap kernel;
        KernelPoints support;
        double[] dualCoef;
        double[] intercept;
        if (!_fitCustomKernel && _cachedKernel is not null && _cachedSupportPoints is not null
            && _cachedDualCoef is not null && _cachedIntercept is not null
            && ReferenceEquals(_cachedDualCoefSource, _dualCoef)
            && ReferenceEquals(_cachedInterceptSource, _intercept)
            && ReferenceEquals(_cachedSupportVectorsSource, _supportVectors)
            && ReferenceEquals(_cachedSupportRowsSource, _supportRows))
        {
            kernel = _cachedKernel;
            support = _cachedSupportPoints;
            dualCoef = _cachedDualCoef;
            intercept = _cachedIntercept;
        }
        else
        {
            kernel = new KernelMap(
                (KernelType)_fitKernel, _fitGamma, _fitCoef0, _fitDegree, _fitCustomKernel ? CustomKernel(custom) : null);
            int size = _supportRows.Length;
            if (_supportVectors is { } vectors)
            {
                var rowIndices = new int[size];
                for (int i = 0; i < size; i++) rowIndices[i] = i;
                support = kernel.Points(DoubleArrays.From(vectors), NumFeatures, rowIndices);
            }
            else
            {
                support = kernel.Points(Array.Empty<double>(), NumFeatures, _supportRows);
            }

            dualCoef = ReferenceEquals(_cachedDualCoefSource, _dualCoef) && _cachedDualCoef is not null
                ? _cachedDualCoef
                : DoubleArrays.From(_dualCoef);
            intercept = ReferenceEquals(_cachedInterceptSource, _intercept) && _cachedIntercept is not null
                ? _cachedIntercept
                : DoubleArrays.From(_intercept);
            if (!_fitCustomKernel)
            {
                _cachedKernel = kernel;
                _cachedSupportPoints = support;
                _cachedDualCoef = dualCoef;
                _cachedIntercept = intercept;
                _cachedDualCoefSource = _dualCoef;
                _cachedInterceptSource = _intercept;
                _cachedSupportVectorsSource = _supportVectors;
                _cachedSupportRowsSource = _supportRows;
            }
        }

        return KernelClassifierFit.Decide(
            SvmTrainingRows<T>.Finite(input, nameof(input)), input.Rows, NumFeatures, support, kernel,
            dualCoef, intercept);
    }

    // One column for two classes, else one score per class.
    private protected Matrix<T> KernelDecisionFunction(Matrix<T> input)
    {
        double[] decisions = MachineDecisions(input);
        if (NumClasses == 2) return DoubleArrays.ToMatrix<T>(decisions, input.Rows, 1);
        return DoubleArrays.ToMatrix<T>(
            _fitOneVsRest ? decisions : KernelClassifierFit.PairwiseScores(decisions, input.Rows, NumClasses), input.Rows, NumClasses);
    }

    private protected Vector<T> KernelPredict(Matrix<T> input)
    {
        double[] decisions = MachineDecisions(input);
        int rows = input.Rows, classes = NumClasses;
        int[] winners;
        if (classes == 2)
        {
            bool atThreshold = _fitThreshold != 0.5;
            if (atThreshold) decisions = SecondClassProbabilities(decisions, rows);
            winners = Array.ConvertAll(decisions, value => value >= (atThreshold ? _fitThreshold : 0.0) ? 1 : 0);
        }
        else if (_fitOneVsRest || _fitBreakTies)
        {
            double[] scores = _fitOneVsRest ? decisions : KernelClassifierFit.PairwiseScores(decisions, rows, classes);
            winners = new int[rows];
            for (int i = 0; i < rows; i++)
            {
                for (int c = 1; c < classes; c++)
                {
                    if (scores[i * classes + c] > scores[i * classes + winners[i]]) winners[i] = c;
                }
            }
        }
        else
        {
            winners = KernelClassifierFit.PairwiseVotes(decisions, rows, classes);
        }

        var labels = ClassLabels?.ToArray() ?? throw new InvalidOperationException("Missing fitted class labels.");
        return new Vector<T>(Array.ConvertAll(winners, winner => labels[winner]));
    }

    private protected Matrix<T> KernelProbabilities(Matrix<T> input)
    {
        double[] decisions = MachineDecisions(input);
        RequireProbabilities();
        return DoubleArrays.ToMatrix<T>(Probabilities(decisions, input.Rows), input.Rows, NumClasses);
    }

    private double[] SecondClassProbabilities(double[] decisions, int rows)
    {
        RequireProbabilities();
        double[] probabilities = Probabilities(decisions, rows);
        return Enumerable.Range(0, rows).Select(i => probabilities[2 * i + 1]).ToArray();
    }

    private double[] Probabilities(double[] decisions, int rows) => KernelClassifierFit.Probabilities(
        decisions, rows, NumClasses, _fitOneVsRest, _slopes.ToArray(), _offsets.ToArray());

    private void RequireProbabilities()
    {
        if (_slopes.Length > 0) return;
        if (_iterationCount < 0)
        {
            throw new InvalidOperationException(
                "This model was saved by a version whose probabilities were not fitted to data, so only its predictions and " +
                "decision values can be restored. For probabilities, train again with SVMOptions.Probability set to true.");
        }

        throw new InvalidOperationException(
            "This model was trained without probabilities. Set SVMOptions.Probability to true before training, or wrap the " +
            "model in a CalibratedClassifier. DecisionFunction works without them.");
    }

    /// <summary>
    /// Computes the configured kernel between two rows.
    /// </summary>
    /// <param name="x">First vector.</param>
    /// <param name="y">Second vector.</param>
    /// <returns>The kernel value.</returns>
    protected T ComputeKernel(Vector<T> x, Vector<T> y) => Evaluate(Options.Kernel, CustomKernel(Options.CustomKernel), x, y);

    /// <summary>
    /// Computes the linear kernel: K(x, y) = x . y
    /// </summary>
    protected T ComputeLinearKernel(Vector<T> x, Vector<T> y) => Evaluate(KernelType.Linear, null, x, y);

    /// <summary>
    /// Computes the polynomial kernel: K(x, y) = (gamma * x . y + coef0)^degree
    /// </summary>
    protected T ComputePolynomialKernel(Vector<T> x, Vector<T> y) => Evaluate(KernelType.Polynomial, null, x, y);

    /// <summary>
    /// Computes the RBF (Gaussian) kernel: K(x, y) = exp(-gamma * ||x - y||^2)
    /// </summary>
    protected T ComputeRBFKernel(Vector<T> x, Vector<T> y) => Evaluate(KernelType.RBF, null, x, y);

    /// <summary>
    /// Computes the RBF (Gaussian) kernel of two rows given as arrays.
    /// </summary>
    protected T ComputeRBFKernelArrays(T[] x, T[] y) => Evaluate(KernelType.RBF, null, new Vector<T>(x), new Vector<T>(y));

    /// <summary>
    /// Computes the sigmoid kernel: K(x, y) = tanh(gamma * x . y + coef0)
    /// </summary>
    protected T ComputeSigmoidKernel(Vector<T> x, Vector<T> y) => Evaluate(KernelType.Sigmoid, null, x, y);

    /// <summary>
    /// Computes the Laplacian kernel: K(x, y) = exp(-gamma * ||x - y||_1)
    /// </summary>
    protected T ComputeLaplacianKernel(Vector<T> x, Vector<T> y) => Evaluate(KernelType.Laplacian, null, x, y);

    private T Evaluate(KernelType type, Func<double[], double[], double>? custom, Vector<T> x, Vector<T> y)
    {
        if (x.Length != y.Length) throw new ArgumentException($"The vectors have {x.Length} and {y.Length} entries.", nameof(y));
        if (custom is null && type == KernelType.Precomputed)
        {
            throw new InvalidOperationException("A precomputed kernel is a matrix, so it cannot be computed from two rows.");
        }

        var kernel = new KernelMap(type, NumOps.ToDouble(GetGamma()), Options.Coef0, Options.Degree, custom);
        var result = new double[1];
        kernel.Row(DoubleArrays.From(x), 0, kernel.Points(DoubleArrays.From(y), y.Length, new[] { 0 }), result, parallel: false);
        return NumOps.FromDouble(result[0]);
    }

    /// <summary>
    /// Gets the gamma of the kernel: the configured one, else the one chosen in training, else 1 / features.
    /// </summary>
    /// <returns>The gamma value.</returns>
    protected T GetGamma()
        => NumOps.FromDouble(Options.Gamma ?? (_fitGamma > 0.0 ? _fitGamma : 1.0 / Math.Max(1, NumFeatures)));

    /// <summary>
    /// Gets a row from a matrix as a vector.
    /// </summary>
    protected Vector<T> GetRow(Matrix<T> matrix, int row) => matrix.GetRow(row);

    /// <summary>
    /// Gets a row from a matrix as a raw array.
    /// </summary>
    protected T[] GetRowArray(Matrix<T> matrix, int row) => matrix.GetRow(row).ToArray();

    /// <inheritdoc/>
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);

        // Up to 0.238.0 a kernel machine stored training rows, their targets and multipliers instead of coefficients.
        Matrix<T>? rows = null;
        Vector<T>? targets = null;
        Vector<T>? multipliers = null;
        foreach (string owner in new[] { "SupportVectorClassifier", "NuSupportVectorClassifier" })
        {
            state.Declare($"{owner}._xTrain", () => rows, (Matrix<T>? value) => rows = value);
            state.Declare($"{owner}._yTrain", () => targets, (Vector<T>? value) => targets = value);
            state.Declare($"{owner}._alphas", () => multipliers, (Vector<T>? value) => multipliers = value);
            foreach (string field in new[] { "_xTrain", "_yTrain", "_alphas" }) state.ReadOnlyFromLegacyPayloads($"{owner}.{field}");
        }

        state.ResetWhenAbsent("SVMBase._fitGamma", () => _fitGamma = 0.0);
        state.ResetWhenAbsent("SVMBase._fitOneVsRest", () => _fitOneVsRest = false);
        state.DeclareLayoutVersion("SVMBase.$layout", 1, saved =>
        {
            _trainedCustomKernel = null;
            if (saved == 0) RestoreOlderLayout(rows, targets, multipliers);
            (rows, targets, multipliers) = (null, null, null);
        });
    }

    // Turns the older layout into support vectors and coefficients that give the same decisions.
    private void RestoreOlderLayout(Matrix<T>? rows, Vector<T>? targets, Vector<T>? multipliers)
    {
        _machines = 0;
        _supportRows = Array.Empty<int>();
        _slopes = new Vector<double>(0);
        _offsets = new Vector<double>(0);
        _iterationCount = -1;
        _stopReason = -1;
        _stopMessage = string.Empty;
        _objectiveHistory = new Vector<T>(0);
        if (NumClasses == 0) return;

        if (rows is null || targets is null || multipliers is null || _intercept is null || ClassLabels is null)
        {
            throw new InvalidDataException(
                "This file holds no support vectors or coefficients, so the model cannot be restored. Train it again.");
        }

        double[] labels = DoubleArrays.From(ClassLabels), target = DoubleArrays.From(targets), alpha = DoubleArrays.From(multipliers);
        int classes = labels.Length, machines = _intercept.Length;
        int expected = classes == 2 ? 1 : _fitOneVsRest ? classes : classes * (classes - 1) / 2;
        if (classes < 2 || machines != expected)
        {
            throw new InvalidDataException(
                $"This file holds {machines} trained machine(s), but {classes} classes need {Math.Max(1, expected)}. Up to 0.237.0 a fit on " +
                "three or more classes trained only one, which tells the last class from the rest, so the predictions of that " +
                "model were wrong as well. Train it again with this version.");
        }

        if (target.Length != rows.Rows || alpha.Length != rows.Rows * machines || rows.Columns != NumFeatures)
        {
            throw new InvalidDataException("The training rows, targets and multipliers in this file do not match in size.");
        }

        var coefficients = new double[alpha.Length];
        for (int i = 0; i < target.Length; i++)
        {
            int at = i * machines;
            if (classes == 2)
            {
                // Targets of two classes were stored as -1 and 1.
                coefficients[at] = alpha[at] * target[i];
                continue;
            }

            for (int first = 0; first < classes; first++)
            {
                if (_fitOneVsRest)
                {
                    coefficients[at + first] = target[i] == labels[first] ? alpha[at + first] : -alpha[at + first];
                    continue;
                }

                for (int second = first + 1; second < classes; second++, at++)
                {
                    coefficients[at] = target[i] == labels[first] ? alpha[at] : target[i] == labels[second] ? -alpha[at] : 0.0;
                }
            }
        }

        int[] kept = Enumerable.Range(0, target.Length)
            .Where(i => Enumerable.Range(i * machines, machines).Any(at => coefficients[at] != 0.0)).ToArray();
        var byMachine = new double[machines * kept.Length];
        for (int m = 0; m < machines; m++)
        {
            for (int s = 0; s < kept.Length; s++) byMachine[m * kept.Length + s] = coefficients[kept[s] * machines + m];
        }

        _supportRows = kept;
        _supportVectors = kept.Length == 0 ? null : rows.GetRows(kept);
        _dualCoef = DoubleArrays.ToMatrix<T>(byMachine, machines, kept.Length);
        _machines = machines;

        // Those versions computed a precomputed kernel as a linear one, broke ties by the sum of the decisions, and
        // ignored the decision threshold.
        _fitKernel = (int)(Options.Kernel == KernelType.Precomputed ? KernelType.Linear : Options.Kernel);
        _fitCustomKernel = false;
        _fitGamma = Options.Gamma ?? (_fitGamma > 0.0 ? _fitGamma : 1.0 / Math.Max(1, NumFeatures));
        _fitCoef0 = Options.Coef0;
        _fitDegree = Options.Degree;
        _fitBreakTies = true;
        _fitThreshold = 0.5;

        // Their iteration limit counted passes over the data, so it is not a limit for the solver of this version.
        Options.MaxIterations = -1;
    }

    /// <inheritdoc/>
    public override IFullModel<T, Matrix<T>, Vector<T>> DeepCopy()
    {
        var copy = (SVMBase<T>)base.DeepCopy();
        // The saved format omits user kernels. In memory, preserve the kernel used to fit
        // the coefficients even if the caller has since changed the options for a future fit.
        copy._trainedCustomKernel = _trainedCustomKernel;
        return copy;
    }

    /// <inheritdoc/>
    public override IFullModel<T, Matrix<T>, Vector<T>> WithParameters(Vector<T> parameters)
    {
        var newModel = Clone();
        if (newModel is SVMBase<T> svm) svm.SetParameters(parameters);
        return newModel;
    }

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = base.GetModelMetadata();
        var custom = _machines == 0 ? Options.CustomKernel : _fitCustomKernel ? _trainedCustomKernel ?? Options.CustomKernel : null;
        metadata.AdditionalInfo["Kernel"] = custom?.GetType().Name ?? (_machines == 0 ? Options.Kernel : (KernelType)_fitKernel).ToString();
        metadata.AdditionalInfo["C"] = Options.C;
        metadata.AdditionalInfo["Gamma"] = Options.Gamma?.ToString(System.Globalization.CultureInfo.InvariantCulture) ?? "scale";
        metadata.AdditionalInfo["NSupportVectors"] = NSupportVectors;
        return metadata;
    }
}
