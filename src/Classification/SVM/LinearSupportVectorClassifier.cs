using AiDotNet.Attributes;
using AiDotNet.Classification;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;

namespace AiDotNet.Classification.SVM;

/// <summary>
/// A linear support vector classifier: it separates classes with straight boundaries that keep the largest possible distance
/// to the rows.
/// </summary>
/// <typeparam name="T">The numeric data type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// It finds the weights of the features directly instead of comparing rows through a kernel, so it suits many rows. With the
/// same options it reaches the weights of scikit-learn's LinearSVC. The intercept is the weight of a constant feature and is
/// penalized with the others, which is why the model differs a little from <see cref="SupportVectorClassifier{T}"/> with a
/// linear kernel.
/// </para>
/// <para>
/// The model has no probabilities. <see cref="DecisionFunction"/> says how far a row is from the boundary. For probabilities
/// wrap it in a <c>CalibratedClassifier</c>.
/// </para>
/// <para>
/// <b>For Beginners:</b> Use it when straight boundaries are good enough, for example on text with one feature per word.
/// Scale the features to similar ranges first. For curved boundaries use <see cref="SupportVectorClassifier{T}"/>.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Six rows with two features, in two groups
/// var features = new Matrix&lt;double&gt;(new double[,]
/// {
///     { 1.0, 1.1 }, { 1.2, 0.9 }, { 0.8, 1.0 }, { 5.0, 5.1 }, { 5.2, 4.9 }, { 4.8, 5.0 }
/// });
/// var labels = new Vector&lt;double&gt;(new double[] { 0, 0, 0, 1, 1, 1 });
///
/// var options = new LinearSupportVectorClassifierOptions&lt;double&gt; { C = 1.0 };
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new LinearSupportVectorClassifier&lt;double&gt;(options))
///     .Build(features, labels);
///
/// var prediction = result.Predict(new Matrix&lt;double&gt;(new double[,] { { 1.1, 1.0 } }));
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.SVM)]
[ModelCategory(ModelCategory.Linear)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("LIBLINEAR: A Library for Large Linear Classification", "https://www.jmlr.org/papers/v9/fan08a.html", Year = 2008, Authors = "Rong-En Fan, Kai-Wei Chang, Cho-Jui Hsieh, Xiang-Rui Wang, Chih-Jen Lin")]
public partial class LinearSupportVectorClassifier<T> : ClassifierBase<T>, IDecisionFunctionClassifier<T>, IFitReport<T>,
    ITrainingEpochReporter<T>
{
    // One row per machine and one column per feature.
    [FittedParameter]
    private Matrix<T>? _coefficients;

    [FittedParameter]
    private Vector<T>? _intercepts;

    private int _iterationCount = -1;
    private int _stopReason = -1;
    private string _stopMessage = string.Empty;
    private Vector<T> _objectiveHistory = new Vector<T>(0);

    /// <summary>
    /// Creates a linear support vector classifier.
    /// </summary>
    /// <param name="options">The settings, or null for the defaults.</param>
    public LinearSupportVectorClassifier(LinearSupportVectorClassifierOptions<T>? options = null)
        : base(options ?? new LinearSupportVectorClassifierOptions<T>(), null, new HingeLoss<T>())
    {
    }

    private new LinearSupportVectorClassifierOptions<T> Options => (LinearSupportVectorClassifierOptions<T>)base.Options;

    /// <inheritdoc/>
    public override bool SupportsSampleWeights => true;

    /// <summary>
    /// Gets the rounds of training over all machines, or null before training.
    /// </summary>
    /// <remarks>
    /// A round is one Newton step, or one pass over the rows for <see cref="LinearSvmMultiClass.CrammerSinger"/>. A model
    /// from a file of version 0.238.0 or older has no report.
    /// </remarks>
    public int? IterationCount => _iterationCount < 0 ? null : _iterationCount;

    /// <summary>Gets whether every machine reached the tolerance, or null before training.</summary>
    public bool? Converged => _stopReason < 0 ? null : _stopReason == (int)SolverStopReason.Converged;

    /// <summary>Gets why training stopped, or null before training.</summary>
    public SolverStopReason? StopReason => _stopReason < 0 ? null : (SolverStopReason)_stopReason;

    /// <summary>Gets what to do when training did not converge, else null.</summary>
    public string? StopMessage => _stopMessage.Length == 0 ? null : _stopMessage;

    /// <summary>
    /// Gets the objective before every round, or null before training.
    /// </summary>
    /// <remarks>
    /// Machines are trained one after another, and each value includes the finished ones, so it grows from one machine to the
    /// next.
    /// </remarks>
    public Vector<T>? ObjectiveHistory => _objectiveHistory.Length == 0 ? null : _objectiveHistory.Clone();

    /// <inheritdoc/>
    [Newtonsoft.Json.JsonIgnore]
    public Func<TrainingProgress<T>, bool>? TrainingEpochCallback { get; set; }

    // The model keeps weights and no training rows.
    Matrix<T>? IDecisionFunctionClassifier<T>.SupportVectors => null;

    int IDecisionFunctionClassifier<T>.NSupportVectors => 0;

    /// <inheritdoc/>
    public override void Train(Matrix<T> x, Vector<T> y) => TrainWeighted(x, y, null);

    /// <inheritdoc/>
    protected override void TrainWeighted(Matrix<T> x, Vector<T> y, Vector<T>? sampleWeights)
    {
        Options.Validate();
        // A training callback can edit the options. Keep the feature layout fixed through extraction.
        bool useIntercept = Options.UseIntercept;
        double interceptScaling = Options.InterceptScaling;
        int maxIterations = Options.MaxIterations;
        var data = SvmTrainingRows<T>.Create(x, y, sampleWeights, Options, balanceBySampleWeight: true);
        int rows = x.Rows, features = x.Columns, columns = features + (useIntercept ? 1 : 0);
        double[] values = data.Values;
        if (useIntercept)
        {
            values = new double[rows * columns];
            for (int i = 0; i < rows; i++)
            {
                Array.Copy(data.Values, i * features, values, i * columns, features);
                values[i * columns + features] = interceptScaling;
            }
        }

        bool together = Options.MultiClass == LinearSvmMultiClass.CrammerSinger;
        if (together) Options.Seed ??= RandomHelper.CreateSecureRandom().Next();
        var costs = new double[rows];
        for (int i = 0; i < rows; i++) costs[i] = Options.C * (data.Weights is { } weights ? weights[i] : 1.0);
        var fit = LinearSvmFit.Fit(values, columns, data.ClassOfRow, data.Labels.Length, costs, new LinearSvmSettings
        {
            Hinge = Options.Loss == LinearSvmLoss.Hinge,
            L1Ratio = Options.L1Ratio,
            CrammerSinger = together,
            Tolerance = Options.Tolerance,
            MaxRounds = maxIterations,
            Random = together && Options.Seed is { } seed ? RandomHelper.CreateSeededRandom(seed) : null,
            OnRound = ProgressReporter(),
        });

        var coefficients = new double[fit.Machines * features];
        var intercepts = new double[fit.Machines];
        for (int m = 0; m < fit.Machines; m++)
        {
            Array.Copy(fit.Weights, m * columns, coefficients, m * features, features);
            if (useIntercept) intercepts[m] = interceptScaling * fit.Weights[m * columns + features];
        }

        NumFeatures = features;
        ClassLabels = new Vector<T>(data.Labels);
        NumClasses = data.Labels.Length;
        TaskType = InferTaskType(y);
        _coefficients = DoubleArrays.ToMatrix<T>(coefficients, fit.Machines, features);
        _intercepts = DoubleArrays.ToVector<T>(intercepts);
        _iterationCount = fit.Rounds;
        _stopReason = (int)fit.StopReason;
        _objectiveHistory = DoubleArrays.ToVector<T>(fit.History);
        _stopMessage = fit.StopReason switch
        {
            SolverStopReason.IterationLimit =>
                $"A machine reached MaxIterations ({maxIterations}) before the tolerance. Raise it, lower C, or scale the features.",
            SolverStopReason.NoProgress =>
                "Rounding errors kept a machine above the tolerance. Raise Tolerance, or scale the features.",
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

    // One value per row and machine.
    private double[] Decisions(Matrix<T> input)
    {
        if (_coefficients is null || _intercepts is null) throw new InvalidOperationException("Model must be trained before prediction.");
        if (input.Columns != NumFeatures)
        {
            throw new ArgumentException(
                $"The input has {input.Columns} columns but the model was trained on {NumFeatures}.", nameof(input));
        }

        if (input.Rows == 0) return Array.Empty<double>();
        double[] decisions = DoubleArrays.From(Engine.MatrixMultiply(input, Engine.MatrixTranspose(_coefficients)));
        double[] intercepts = DoubleArrays.From(_intercepts);
        bool finite = true;
        for (int i = 0; i < decisions.Length; i++)
        {
            decisions[i] += intercepts[i % intercepts.Length];
            finite &= !double.IsNaN(decisions[i]) && !double.IsInfinity(decisions[i]);
        }

        if (!finite)
        {
            // Retain the argument error for invalid inputs. Finite features can still overflow the product.
            SvmTrainingRows<T>.Finite(input, nameof(input));
            throw new ArithmeticException("The linear SVM decision is not finite. Scale the input features before prediction.");
        }

        return decisions;
    }

    /// <summary>
    /// Computes how far each row is from the boundary, and on which side.
    /// </summary>
    /// <param name="input">The rows.</param>
    /// <returns>
    /// One column for two classes, positive for the second class. One column per class for more; the largest is predicted.
    /// </returns>
    public Matrix<T> DecisionFunction(Matrix<T> input)
    {
        double[] decisions = Decisions(input);
        return DoubleArrays.ToMatrix<T>(decisions, input.Rows, NumClasses == 2 ? 1 : NumClasses);
    }

    /// <inheritdoc/>
    public override Vector<T> Predict(Matrix<T> input)
    {
        double[] decisions = Decisions(input);
        var labels = ClassLabels?.ToArray() ?? throw new InvalidOperationException("Missing fitted class labels.");
        var predicted = new T[input.Rows];
        for (int i = 0; i < predicted.Length; i++)
        {
            int best = 0;
            if (NumClasses == 2) best = decisions[i] > 0.0 ? 1 : 0;
            for (int c = 1; c < NumClasses && NumClasses > 2; c++)
            {
                if (decisions[i * NumClasses + c] > decisions[i * NumClasses + best]) best = c;
            }

            predicted[i] = labels[best];
        }

        return new Vector<T>(predicted);
    }

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = base.GetModelMetadata();
        metadata.AdditionalInfo["C"] = Options.C;
        metadata.AdditionalInfo["Loss"] = Options.Loss.ToString();
        metadata.AdditionalInfo["L1Ratio"] = Options.L1Ratio;
        metadata.AdditionalInfo["MultiClass"] = Options.MultiClass.ToString();
        return metadata;
    }

    /// <inheritdoc/>
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);

        // Up to 0.238.0 the weights were one vector, with an intercept for two classes and a vector of them for more.
        Vector<T>? weights = null, intercepts = null;
        T intercept = NumOps.Zero;
        const string Weights = "LinearSupportVectorClassifier._weights";
        const string Intercept = "LinearSupportVectorClassifier._bias";
        const string Intercepts = "SVMBase._intercept";
        state.Declare(Weights, () => weights, (Vector<T>? value) => weights = value);
        state.DeclareScalar(Intercept, () => intercept, value => intercept = value);
        state.Declare(Intercepts, () => intercepts, (Vector<T>? value) => intercepts = value);
        foreach (string name in new[] { Weights, Intercept, Intercepts }) state.ReadOnlyFromLegacyPayloads(name);
        state.DeclareLayoutVersion("LinearSupportVectorClassifier.$layout", 1, saved =>
        {
            if (saved == 0) RestoreOlderLayout(weights, NumClasses == 2 ? new Vector<T>(new[] { intercept }) : intercepts);
            (weights, intercepts, intercept) = (null, null, NumOps.Zero);
        });
    }

    private void RestoreOlderLayout(Vector<T>? weights, Vector<T>? intercepts)
    {
        (_coefficients, _intercepts, _iterationCount, _stopReason) = (null, null, -1, -1);
        (_stopMessage, _objectiveHistory) = (string.Empty, new Vector<T>(0));
        if (NumClasses == 0) return;
        if (weights is null || intercepts is null)
        {
            throw new InvalidDataException("This file holds no weights, so the model cannot be restored. Train it again.");
        }

        int machines = NumClasses == 2 ? 1 : NumClasses;
        if (NumClasses < 2 || weights.Length != machines * NumFeatures || intercepts.Length != machines)
        {
            throw new InvalidDataException(
                $"This file holds {weights.Length} weights, but {NumClasses} classes and {NumFeatures} features need " +
                $"{machines * NumFeatures}. Up to 0.237.0 a fit on three or more classes trained only one machine, which tells the " +
                "last class from the rest, so the predictions of that model were wrong as well. Train it again with this version.");
        }

        // The old order was feature by feature.
        double[] old = DoubleArrays.From(weights);
        var coefficients = new double[old.Length];
        for (int m = 0; m < machines; m++)
        {
            for (int j = 0; j < NumFeatures; j++) coefficients[m * NumFeatures + j] = old[j * machines + m];
        }

        _coefficients = DoubleArrays.ToMatrix<T>(coefficients, machines, NumFeatures);
        _intercepts = intercepts;
        if (Options.MaxIterations < 1) Options.MaxIterations = new LinearSupportVectorClassifierOptions<T>().MaxIterations;
    }
}
