using System.Text;
using AiDotNet.Attributes;
using AiDotNet.Classification;
using AiDotNet.Enums;
using AiDotNet.Models.Parameters;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.Helpers;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;

namespace AiDotNet.Classification.SVM;

/// <summary>
/// Support Vector Classifier using kernel methods for non-linear classification.
/// </summary>
/// <typeparam name="T">The numeric data type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// This implementation uses a simplified Sequential Minimal Optimization (SMO) algorithm
/// to find the optimal separating hyperplane in the kernel-induced feature space.
/// </para>
/// <para>
/// <b>For Beginners:</b>
/// The Support Vector Classifier (SVC) finds the best boundary between classes by:
///
/// 1. Looking at all training points
/// 2. Finding the points closest to the decision boundary (support vectors)
/// 3. Drawing a boundary that maximizes the margin to these support vectors
/// 4. Using a kernel trick to handle non-linear boundaries
///
/// Common use cases:
/// - Text classification (spam detection, sentiment analysis)
/// - Image classification
/// - Bioinformatics (protein classification)
/// - Any problem with clear separation between classes
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var labels = new Vector&lt;double&gt;(new double[] { 0.0, 1.0, 0.0, 1.0 });
/// var newSample = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 3.0, 4.0 }, { 5.0, 6.0 }, { 7.0, 8.0 } });
/// var features = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 3.0, 4.0 }, { 5.0, 6.0 }, { 7.0, 8.0 } });
/// // Use AiModelBuilder facade for supportvectorclassifier classification
/// var builder = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new SupportVectorClassifier&lt;double&gt;(
///         new SVMOptions&lt;double&gt;()));
///
/// var result = builder.Build(features, labels);
/// var prediction = result.Predict(newSample);
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.SVM)]
[ModelCategory(ModelCategory.Kernel)]
[ModelTask(ModelTask.Classification)]
[ModelTask(ModelTask.BinaryClassification)]
[ModelTask(ModelTask.MultiClassClassification)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("A Training Algorithm for Optimal Margin Classifiers", "https://doi.org/10.1145/130385.130401", Year = 1992, Authors = "Bernhard E. Boser, Isabelle M. Guyon, Vladimir N. Vapnik")]
public partial class SupportVectorClassifier<T> : SVMBase<T>
{
    /// <summary>
    /// Stored training features.
    /// </summary>
    [Buffer(Availability = ParameterAvailability.Fit)]
    private Matrix<T>? _xTrain;

    /// <summary>
    /// Stored training labels (converted to +1/-1 for binary).
    /// </summary>
    [Buffer(Availability = ParameterAvailability.Fit)]
    private Vector<T>? _yTrain;

    /// <summary>
    /// Alpha coefficients from SMO algorithm.
    /// </summary>
    [FittedParameter]
    private Vector<T>? _alphas;

    /// <summary>
    /// Cached training rows as raw arrays. Populated once at the start of
    /// <see cref="TrainSMO"/> and reused across the SMO inner loop so the
    /// kernel/decision evaluation does not have to re-extract a Vector{T}
    /// per inner iteration. The Vector{T} indexer's deferred-materializer
    /// monitor was the dominant cost per the PR #1184 trace.
    /// </summary>
    private T[][]? _xTrainRows;

    /// <summary>
    /// Cached training labels as a raw array (same rationale as
    /// <see cref="_xTrainRows"/>).
    /// </summary>
    private T[]? _yTrainArr;

    /// <summary>
    /// Cached alpha coefficients as a raw array, refreshed alongside
    /// <see cref="_alphas"/> after each SMO inner-loop update.
    /// </summary>
    private T[]? _alphasArr;

    /// <summary>
    /// Random number generator for SMO.
    /// </summary>
    private Random? _random;

    /// <summary>
    /// Dual coefficients alpha_i * y_i of every binary machine of a multi-class model, one row per machine
    /// and one column per training row (zero for rows a machine was not trained on). Null for two classes.
    /// </summary>
    /// <remarks>
    /// One-vs-one (the default, as in scikit-learn's SVC) trains one machine per class pair (a, b), a &lt; b,
    /// in lexicographic order, with class b as the positive side. One-vs-rest trains machine k with class k
    /// as the positive side against every other class.
    /// </remarks>
    [FittedParameter]
    private Matrix<T>? _machineCoefficients;

    /// <summary>
    /// Bias of every binary machine of a multi-class model, in the same order as the coefficient rows.
    /// </summary>
    [FittedParameter]
    private Vector<T>? _machineIntercepts;

    /// <summary>
    /// Returns the maximum of two values.
    /// </summary>
    private T Max(T a, T b)
    {
        return NumOps.Compare(a, b) >= 0 ? a : b;
    }

    /// <summary>
    /// Returns the minimum of two values.
    /// </summary>
    private T Min(T a, T b)
    {
        return NumOps.Compare(a, b) <= 0 ? a : b;
    }

    /// <summary>
    /// Initializes a new instance of the SupportVectorClassifier class.
    /// </summary>
    /// <param name="options">Configuration options for the SVC.</param>
    /// <param name="regularization">Optional regularization strategy.</param>
    public SupportVectorClassifier(SVMOptions<T>? options = null,
        IRegularization<T, Matrix<T>, Vector<T>>? regularization = null)
        : base(options, regularization)
    {
    }

    /// <summary>
    /// Returns the model type identifier for this classifier.
    /// </summary>

    /// <summary>
    /// Trains the SVC on the provided data.
    /// </summary>
    public override void Train(Matrix<T> x, Vector<T> y)
    {
        if (x.Rows != y.Length)
        {
            throw new ArgumentException("Number of samples in X must match length of y.");
        }

        NumFeatures = x.Columns;
        ClassLabels = ExtractClassLabels(y);
        NumClasses = ClassLabels.Length;
        TaskType = InferTaskType(y);

        _random = Options.Seed.HasValue
            ? RandomHelper.CreateSeededRandom(Options.Seed.Value)
            : RandomHelper.CreateSeededRandom(42);

        // Store training data
        _xTrain = x.Clone();
        _machineCoefficients = null;
        _machineIntercepts = null;

        if (NumClasses > 2)
        {
            TrainMulticlass(y);
            return;
        }

        // Convert labels to +1/-1 for binary classification
        _yTrain = SignedTargets(y);

        TrainSMO();
    }

    /// <summary>
    /// Trains the binary machines of a multi-class model: one per class pair (one-vs-one, the default)
    /// or one per class (one-vs-rest, when <see cref="SVMOptions{T}.OneVsRest"/> is set).
    /// </summary>
    private void TrainMulticlass(Vector<T> y)
    {
        if (_xTrain is null || ClassLabels is null)
        {
            throw new InvalidOperationException("Training data has not been initialized.");
        }

        int n = _xTrain.Rows;
        _xTrainRows = new T[n][];
        for (int i = 0; i < n; i++)
            _xTrainRows[i] = GetRowArray(_xTrain, i);

        var classOf = GetClassIndicesFromLabels(y);
        var machines = MachineClasses();
        var coefficients = new double[machines.Length * n];
        var intercepts = new double[machines.Length];
        for (int m = 0; m < machines.Length; m++)
        {
            var (negative, positive) = machines[m];
            var members = Enumerable.Range(0, n)
                .Where(i => classOf[i] == positive || (negative < 0 ? classOf[i] >= 0 : classOf[i] == negative))
                .ToArray();
            intercepts[m] = TrainMachine(members, members.Select(i => classOf[i] == positive ? 1.0 : -1.0).ToArray(),
                coefficients, m * n);
        }

        _machineCoefficients = ToMatrix(coefficients, machines.Length, n);
        _machineIntercepts = ToVector(intercepts);
        _yTrain = null;
        _alphas = null;
        _alphasArr = null;
        _yTrainArr = null;
        _intercept = new Vector<T>(1);

        // Support vectors are the training rows any machine relies on
        var supportIndices = Enumerable.Range(0, n)
            .Where(i => Enumerable.Range(0, machines.Length).Any(m => Math.Abs(coefficients[m * n + i]) > 1e-7))
            .ToArray();
        _supportVectors = _xTrain.GetRows(supportIndices);
        var dualCoef = new double[machines.Length * supportIndices.Length];
        for (int m = 0; m < machines.Length; m++)
        {
            for (int s = 0; s < supportIndices.Length; s++)
            {
                dualCoef[m * supportIndices.Length + s] = coefficients[m * n + supportIndices[s]];
            }
        }

        _dualCoef = ToMatrix(dualCoef, machines.Length, supportIndices.Length);
    }

    /// <summary>
    /// Solves one binary machine over the given training rows and writes alpha_i * y_i into
    /// <paramref name="coefficients"/> at <paramref name="offset"/> + row. Returns the machine's bias.
    /// </summary>
    private double TrainMachine(int[] members, double[] signs, double[] coefficients, int offset)
    {
        var rows = _xTrainRows ?? throw new InvalidOperationException("Training data has not been initialized.");
        var (alphas, bias) = SolveDual(
            (i, j) => ComputeKernelFromArrays(rows[members[i]], rows[members[j]]), ToVector(signs));
        var alphaValues = alphas.AsTensor().Cast<double>().ToArray();
        for (int s = 0; s < members.Length; s++)
        {
            coefficients[offset + members[s]] = alphaValues[s] * signs[s];
        }

        return NumOps.ToDouble(bias);
    }

    private static Vector<T> ToVector(double[] values)
        => new Tensor<double>(new[] { values.Length }, new Vector<double>(values)).Cast<T>().ToVector();

    private static Matrix<T> ToMatrix(double[] values, int rows, int columns)
        => new Tensor<double>(new[] { rows, columns }, new Vector<double>(values)).Cast<T>().ToMatrix();

    /// <summary>
    /// The class indices each binary machine separates, as (negative, positive). One-vs-rest machines have
    /// negative = -1, meaning every other class.
    /// </summary>
    private (int Negative, int Positive)[] MachineClasses()
    {
        var machines = new List<(int, int)>();
        if (Options.OneVsRest)
        {
            for (int k = 0; k < NumClasses; k++)
            {
                machines.Add((-1, k));
            }
        }
        else
        {
            for (int a = 0; a < NumClasses; a++)
            {
                for (int b = a + 1; b < NumClasses; b++)
                {
                    machines.Add((a, b));
                }
            }
        }

        return machines.ToArray();
    }

    /// <summary>
    /// Solves the SVM dual for one binary problem with the shared SMO solver.
    /// </summary>
    private (Vector<T> Alphas, T Bias) SolveDual(Func<int, int, T> kernel, Vector<T> labels)
    {
        int n = labels.Length;
        var linear = FilledVector(n, NumOps.Negate(NumOps.One));
        var upperBounds = FilledVector(n, NumOps.FromDouble(Options.C));
        int solverIterationBudget = Options.MaxIterations <= 0
            ? 1_000_000
            : (int)Math.Min((long)Options.MaxIterations * n, int.MaxValue);

        var solver = new AiDotNet.Solvers.QuadraticProgramming.SequentialMinimalOptimizationSolver<T>(
            new SequentialMinimalOptimizationOptions
            {
                MaxIterations = solverIterationBudget,
                Tolerance = Options.Tolerance,
            });

        var (alphas, bias, _) = solver.Solve(kernel, labels, linear, upperBounds);
        return (alphas, bias);
    }

    /// <summary>
    /// Decision value of every binary machine of a multi-class model: one column per machine.
    /// </summary>
    private double[,] MachineDecisions(Matrix<T> input)
    {
        if (_xTrain is null || _machineCoefficients is null || _machineIntercepts is null)
        {
            throw new InvalidOperationException("Model has not been trained.");
        }

        int machines = _machineIntercepts.Length;
        var kernel = ComputeKernelMatrix(input, _xTrain);
        var sums = Engine.TensorMatMul(kernel, Engine.TensorTranspose(Tensor<T>.FromMatrix(_machineCoefficients)))
            .Cast<double>().ToArray();
        var intercepts = _machineIntercepts.AsTensor().Cast<double>().ToArray();
        var decisions = new double[input.Rows, machines];
        for (int i = 0; i < input.Rows; i++)
        {
            for (int m = 0; m < machines; m++)
            {
                decisions[i, m] = sums[i * machines + m] + intercepts[m];
            }
        }

        return decisions;
    }

    /// <summary>
    /// One score per class from the binary machines, in scikit-learn's <c>decision_function_shape='ovr'</c> form.
    /// </summary>
    /// <remarks>
    /// One-vs-rest scores are the machines' own decision values. One-vs-one scores are the number of pairwise
    /// votes each class won plus its summed pairwise confidence squashed into (-1/3, 1/3), so votes decide
    /// and confidence only breaks ties -- the same transformation scikit-learn applies.
    /// </remarks>
    private double[,] ClassScores(double[,] decisions)
    {
        int rows = decisions.GetLength(0);
        var scores = new double[rows, NumClasses];
        if (Options.OneVsRest)
        {
            return decisions;
        }

        var machines = MachineClasses();
        for (int i = 0; i < rows; i++)
        {
            var votes = new double[NumClasses];
            var confidence = new double[NumClasses];
            for (int m = 0; m < machines.Length; m++)
            {
                var (a, b) = machines[m];
                double d = decisions[i, m];
                confidence[b] += d;
                confidence[a] -= d;
                votes[d > 0 ? b : a] += 1;
            }

            for (int k = 0; k < NumClasses; k++)
            {
                scores[i, k] = votes[k] + confidence[k] / (3 * (Math.Abs(confidence[k]) + 1));
            }
        }

        return scores;
    }

    private static double[] Flatten(double[,] values)
    {
        int rows = values.GetLength(0);
        int columns = values.GetLength(1);
        var flat = new double[rows * columns];
        for (int i = 0; i < rows; i++)
        {
            for (int j = 0; j < columns; j++)
            {
                flat[i * columns + j] = values[i, j];
            }
        }

        return flat;
    }

    /// <summary>
    /// Class probabilities from one-vs-one machines by pairwise coupling (Wu, Lin and Weng 2004, method 2,
    /// the method LIBSVM uses), with each pair's probability the sigmoid of its decision value.
    /// </summary>
    private double[] CoupledProbabilities(double[,] decisions, int row, (int Negative, int Positive)[] machines)
    {
        int k = NumClasses;
        var r = new double[k, k];
        for (int m = 0; m < machines.Length; m++)
        {
            var (a, b) = machines[m];
            double pb = 1.0 / (1.0 + Math.Exp(-decisions[row, m]));
            pb = Math.Min(Math.Max(pb, 1e-7), 1 - 1e-7);
            r[b, a] = pb;
            r[a, b] = 1 - pb;
        }

        var q = new double[k, k];
        for (int t = 0; t < k; t++)
        {
            for (int j = 0; j < k; j++)
            {
                if (j == t) continue;
                q[t, t] += r[j, t] * r[j, t];
                q[t, j] = -r[j, t] * r[t, j];
            }
        }

        var p = Enumerable.Repeat(1.0 / k, k).ToArray();
        var qp = new double[k];
        double epsilon = 0.005 / k;
        for (int iteration = 0; iteration < Math.Max(100, k); iteration++)
        {
            double pqp = 0;
            for (int t = 0; t < k; t++)
            {
                qp[t] = 0;
                for (int j = 0; j < k; j++) qp[t] += q[t, j] * p[j];
                pqp += p[t] * qp[t];
            }

            double maxError = 0;
            for (int t = 0; t < k; t++) maxError = Math.Max(maxError, Math.Abs(qp[t] - pqp));
            if (maxError < epsilon) break;

            for (int t = 0; t < k; t++)
            {
                double diff = (-qp[t] + pqp) / q[t, t];
                p[t] += diff;
                pqp = (pqp + diff * (diff * q[t, t] + 2 * qp[t])) / (1 + diff) / (1 + diff);
                for (int j = 0; j < k; j++)
                {
                    qp[j] = (qp[j] + diff * q[t, j]) / (1 + diff);
                    p[j] /= 1 + diff;
                }
            }
        }

        return p;
    }

    /// <summary>
    /// Simplified SMO algorithm for training.
    /// </summary>
    private void TrainSMO()
    {
        if (_xTrain is null || _yTrain is null)
        {
            throw new InvalidOperationException("Training data has not been initialized.");
        }

        int n = _xTrain.Rows;
        _intercept = new Vector<T>(1);

        // Materialise the training matrix and labels into raw arrays once. The kernel evaluations
        // dominate training, and each one previously hammered the Vector{T} indexer through the
        // deferred-materializer monitor (~99% of train wall-clock per the PR #1184 trace).
        _xTrainRows = new T[n][];
        for (int i = 0; i < n; i++)
            _xTrainRows[i] = GetRowArray(_xTrain, i);
        _yTrainArr = _yTrain.ToArray();

        // The SVM dual is
        //     minimize  ½·alphaᵀQ·alpha − 1ᵀalpha   subject to  yᵀalpha = 0,  0 ≤ alpha_i ≤ C
        // with Q_ij = y_i·y_j·K(x_i, x_j). It is solved by the library's shared Sequential Minimal
        // Optimization solver, which implements Platt's full algorithm: second-choice heuristic,
        // error cache, and alternation between non-bound and full sweeps.
        //
        // This replaces an inlined SIMPLIFIED SMO that chose the partner multiplier at RANDOM (the
        // CS229 teaching variant). Random pairing converges far more slowly and can stall on
        // problems the full heuristic handles, and the same simplified loop was duplicated across
        // the SVM family — one correct implementation now serves all of them.
        var (alphas, bias) = SolveDual(ComputeKernelCached, _yTrain);

        _alphas = alphas;
        _alphasArr = alphas.ToArray();
        _intercept[0] = bias;

        // Extract support vectors
        ExtractSupportVectors();
    }

    /// <summary>
    /// Computes the prediction error for sample i.
    /// </summary>
    private T ComputeError(int i)
    {
        if (_xTrainRows is null || _yTrainArr is null)
        {
            throw new InvalidOperationException("Model has not been trained.");
        }
        // Reuse the cached row array for sample i and route through the
        // array-based decision path so the inner kernel loop stays on plain
        // memory access — see TrainSMO for why.
        T prediction = ComputeDecisionFromArray(_xTrainRows[i]);
        return NumOps.Subtract(prediction, _yTrainArr[i]);
    }

    /// <summary>
    /// Computes the decision value for a sample (Vector overload — used by
    /// Predict on user-supplied inputs).
    /// </summary>
    private T ComputeDecision(Vector<T> x)
    {
        if (_xTrain is null || _yTrain is null || _alphas is null || _intercept is null)
        {
            throw new InvalidOperationException("Model has not been trained.");
        }
        // Materialise the query vector once; cached rows already exist when
        // _xTrainRows is populated (post-Train), otherwise fall back to the
        // direct Vector<T> path. The fast path matters because Predict on
        // a test set runs ComputeDecision per sample.
        if (_xTrainRows is not null && _yTrainArr is not null && _alphasArr is not null)
        {
            return ComputeDecisionFromArray(x.ToArray());
        }

        return ActiveDecisions(x.AsTensor().Reshape(1, x.Length).ToMatrix()).ToArray()[0];
    }

    /// <summary>
    /// bias + sum over samples with alpha &gt; 0 of alpha_i * y_i * kernel(x_i, x) for every row.
    /// </summary>
    private Vector<T> ActiveDecisions(Matrix<T> input)
    {
        if (_xTrain is null || _yTrain is null || _alphas is null || _intercept is null)
        {
            throw new InvalidOperationException("Model has not been trained.");
        }

        var active = IndicesAbove(_alphas, NumOps.Zero);
        var coefficients = Engine.Multiply(SelectElements(_alphas, active), SelectElements(_yTrain, active));
        var train = active.Length == 0 ? new Matrix<T>(0, _xTrain.Columns) : _xTrain.GetRows(active);
        return KernelDecisions(input, train, coefficients, _intercept.ToArray()[0]).GetColumn(0);
    }

    /// <summary>
    /// Array-typed decision evaluation. Walks the cached training rows and
    /// the cached alpha/label arrays so no per-iteration Vector{T} indexer
    /// hits the deferred-materializer monitor.
    /// </summary>
    private T ComputeDecisionFromArray(T[] x)
    {
        if (_xTrainRows is null || _yTrainArr is null || _alphasArr is null || _intercept is null)
        {
            throw new InvalidOperationException("Model has not been trained.");
        }
        return ActiveDecisions(Vector<T>.Wrap(x).AsTensor().Reshape(1, x.Length).ToMatrix()).ToArray()[0];
    }

    /// <summary>
    /// Dispatches the configured kernel to its array overload. Currently the
    /// hot SVC training path only exercises RBF; other kernels fall back via
    /// allocating Vector{T} wrappers (one alloc per call instead of one per
    /// element).
    /// </summary>
    private T ComputeKernelFromArrays(T[] x, T[] y)
    {
        return Options.Kernel switch
        {
            KernelType.RBF => ComputeRBFKernelArrays(x, y),
            _ => ComputeKernel(new Vector<T>(x), new Vector<T>(y))
        };
    }

    /// <summary>
    /// Computes kernel value with caching support.
    /// </summary>
    private T ComputeKernelCached(int i, int j)
    {
        if (_xTrainRows is null)
        {
            throw new InvalidOperationException("Model has not been trained.");
        }
        return ComputeKernelFromArrays(_xTrainRows[i], _xTrainRows[j]);
    }

    /// <summary>
    /// Selects the second alpha for SMO.
    /// </summary>
    private int SelectSecondAlpha(int i, int n)
    {
        if (_random is null)
        {
            throw new InvalidOperationException("Random number generator not initialized.");
        }
        int j = _random.Next(n - 1);
        if (j >= i) j++;
        return j;
    }

    /// <summary>
    /// Clips alpha to bounds [L, H].
    /// </summary>
    private T ClipAlpha(T alpha, T L, T H)
    {
        if (NumOps.Compare(alpha, H) > 0) return H;
        if (NumOps.Compare(alpha, L) < 0) return L;
        return alpha;
    }

    /// <summary>
    /// Updates the intercept after alpha update.
    /// </summary>
    private void UpdateIntercept(int i, int j, T Ei, T Ej,
        T alphaINew, T alphaJNew, T alphaIOld, T alphaJOld, T C)
    {
        if (_yTrain is null || _intercept is null)
        {
            throw new InvalidOperationException("Model has not been trained.");
        }

        T yi = _yTrain[i];
        T yj = _yTrain[j];
        T Kii = ComputeKernelCached(i, i);
        T Kjj = ComputeKernelCached(j, j);
        T Kij = ComputeKernelCached(i, j);

        T b1 = NumOps.Subtract(_intercept[0],
            NumOps.Add(Ei,
                NumOps.Add(
                    NumOps.Multiply(NumOps.Multiply(yi, NumOps.Subtract(alphaINew, alphaIOld)), Kii),
                    NumOps.Multiply(NumOps.Multiply(yj, NumOps.Subtract(alphaJNew, alphaJOld)), Kij)
                )
            )
        );

        T b2 = NumOps.Subtract(_intercept[0],
            NumOps.Add(Ej,
                NumOps.Add(
                    NumOps.Multiply(NumOps.Multiply(yi, NumOps.Subtract(alphaINew, alphaIOld)), Kij),
                    NumOps.Multiply(NumOps.Multiply(yj, NumOps.Subtract(alphaJNew, alphaJOld)), Kjj)
                )
            )
        );

        if (NumOps.Compare(alphaINew, NumOps.Zero) > 0 && NumOps.Compare(alphaINew, C) < 0)
        {
            _intercept[0] = b1;
        }
        else if (NumOps.Compare(alphaJNew, NumOps.Zero) > 0 && NumOps.Compare(alphaJNew, C) < 0)
        {
            _intercept[0] = b2;
        }
        else
        {
            _intercept[0] = NumOps.Divide(NumOps.Add(b1, b2), NumOps.FromDouble(2.0));
        }
    }

    /// <summary>
    /// Extracts support vectors from training data.
    /// </summary>
    private void ExtractSupportVectors()
    {
        if (_alphas is null || _xTrain is null || _yTrain is null)
        {
            throw new InvalidOperationException("Model has not been trained.");
        }

        var svIndices = IndicesAbove(_alphas, NumOps.FromDouble(1e-7));
        if (svIndices.Length > 0)
        {
            var supportVectors = _xTrain.GetRows(svIndices);
            _supportVectors = supportVectors.Columns == NumFeatures
                ? supportVectors
                : SelectColumns(supportVectors, Enumerable.Range(0, NumFeatures).ToArray());
            var dualCoef = Engine.Multiply(SelectElements(_alphas, svIndices), SelectElements(_yTrain, svIndices));
            _dualCoef = dualCoef.AsTensor().Reshape(1, svIndices.Length).ToMatrix();
        }
    }

    /// <inheritdoc/>
    public override Matrix<T> DecisionFunction(Matrix<T> input)
    {
        if (_machineCoefficients is not null)
        {
            if (input.Rows == 0)
            {
                return new Matrix<T>(0, NumClasses);
            }

            return ToMatrix(Flatten(ClassScores(MachineDecisions(input))), input.Rows, NumClasses);
        }

        if (_xTrain == null || _alphas == null)
        {
            throw new InvalidOperationException("Model must be trained before prediction.");
        }

        if (input.Rows == 0)
        {
            return new Matrix<T>(0, 1);
        }

        var decisions = ActiveDecisions(input);
        return decisions.AsTensor().Reshape(input.Rows, 1).ToMatrix();
    }

    /// <inheritdoc/>
    /// <summary>
    /// Predicts class labels. A multi-class model predicts the class with the highest one-vs-one vote
    /// (or one-vs-rest decision value), as scikit-learn's SVC does, rather than the most probable class.
    /// </summary>
    public override Vector<T> Predict(Matrix<T> input)
    {
        if (_machineCoefficients is null)
        {
            return base.Predict(input);
        }

        return input.Rows == 0
            ? new Vector<T>(0)
            : ClassIndicesToValues(ArgMaxRows(DecisionFunction(input)), NumClasses);
    }

    public override Matrix<T> PredictProbabilities(Matrix<T> input)
    {
        if (_machineCoefficients is not null)
        {
            if (input.Rows == 0)
            {
                return new Matrix<T>(0, NumClasses);
            }

            var flat = new double[input.Rows * NumClasses];
            var decisions = MachineDecisions(input);
            var machines = MachineClasses();
            for (int i = 0; i < input.Rows; i++)
            {
                double[] p;
                if (Options.OneVsRest)
                {
                    // Each machine's sigmoid, normalized across classes
                    p = new double[NumClasses];
                    for (int c = 0; c < NumClasses; c++) p[c] = 1.0 / (1.0 + Math.Exp(-decisions[i, c]));
                    double total = p.Sum();
                    for (int c = 0; c < NumClasses; c++) p[c] /= total;
                }
                else
                {
                    p = CoupledProbabilities(decisions, i, machines);
                }

                Array.Copy(p, 0, flat, i * NumClasses, NumClasses);
            }

            return ToMatrix(flat, input.Rows, NumClasses);
        }

        var binaryDecisions = DecisionFunction(input);
        if (input.Rows == 0 || NumClasses == 0)
        {
            return new Matrix<T>(input.Rows, NumClasses);
        }

        // Convert decision values to probabilities using sigmoid (Platt scaling approximation)
        var engine = Engine;
        var ones = new Tensor<T>(new[] { input.Rows, 1 });
        engine.TensorFill(ones, NumOps.One);
        var prob = engine.TensorDivide(ones,
            engine.TensorAddScalar(engine.TensorExp(engine.TensorNegate(Tensor<T>.FromMatrix(binaryDecisions))), NumOps.One));
        var rest = engine.ScalarMinusTensor(NumOps.One, prob);

        // More than two classes never reach here: they are handled by the multi-class branch above
        return NumClasses == 2
            ? engine.TensorConcatenate(new[] { rest, prob }, 1).ToMatrix()
            : prob.ToMatrix();
    }

    private void SerializeMatrix(Dictionary<string, object> data, string name, Matrix<T>? matrix)
    {
        SerializeMatrixValues(data, name, matrix);
    }

    private Matrix<T>? DeserializeMatrix(JObject obj, string name)
    {
        return DeserializeMatrixValues(obj, name);
    }

    private void SerializeVector(Dictionary<string, object> data, string name, Vector<T>? vector)
    {
        SerializeVectorValues(data, name, vector);
    }

    private Vector<T>? DeserializeVector(JObject obj, string name)
    {
        return DeserializeVectorValues(obj, name);
    }
}
