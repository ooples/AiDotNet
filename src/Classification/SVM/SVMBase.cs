using AiDotNet.Classification;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Models.Options;

using AiDotNet.Interfaces;
using AiDotNet.Models.Parameters;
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
    IParameterizable<T, Matrix<T>, Vector<T>>
{

    /// <summary>
    /// Gets the SVM specific options.
    /// </summary>
    protected new SVMOptions<T> Options => (SVMOptions<T>)base.Options;

    /// <summary>
    /// The support vectors learned during training.
    /// </summary>
    protected Matrix<T>? _supportVectors;

    /// <summary>
    /// The dual coefficients for the support vectors.
    /// </summary>
    protected Matrix<T>? _dualCoef;

    /// <summary>
    /// The bias terms for each classifier.
    /// </summary>
    [FittedParameter]
    protected Vector<T>? _intercept;

    /// <inheritdoc/>
    public Matrix<T>? SupportVectors => _supportVectors;

    /// <inheritdoc/>
    public int NSupportVectors => _supportVectors?.Rows ?? 0;

    /// <summary>
    /// Initializes a new instance of the SVMBase class.
    /// </summary>
    /// <param name="options">Configuration options for the SVM.</param>
    /// <param name="regularization">Optional regularization strategy.</param>
    protected SVMBase(SVMOptions<T>? options = null,
        IRegularization<T, Matrix<T>, Vector<T>>? regularization = null)
        : base(options ?? new SVMOptions<T>(), regularization, new HingeLoss<T>())
    {
    }

    /// <inheritdoc/>
    public abstract Matrix<T> DecisionFunction(Matrix<T> input);

    /// <summary>
    /// Computes the kernel between two vectors.
    /// </summary>
    /// <param name="x">First vector.</param>
    /// <param name="y">Second vector.</param>
    /// <returns>The kernel value K(x, y).</returns>
    protected T ComputeKernel(Vector<T> x, Vector<T> y)
    {
        return Options.Kernel switch
        {
            KernelType.Linear => ComputeLinearKernel(x, y),
            KernelType.Polynomial => ComputePolynomialKernel(x, y),
            KernelType.RBF => ComputeRBFKernel(x, y),
            KernelType.Sigmoid => ComputeSigmoidKernel(x, y),
            KernelType.Laplacian => ComputeLaplacianKernel(x, y),
            _ => ComputeLinearKernel(x, y)
        };
    }

    /// <summary>
    /// Computes linear kernel: K(x, y) = x · y
    /// </summary>
    protected T ComputeLinearKernel(Vector<T> x, Vector<T> y)
    {
        // Use Engine for hardware-accelerated dot product (SIMD/vectorized)
        return Engine.DotProduct(x, y);
    }

    /// <summary>
    /// Computes polynomial kernel: K(x, y) = (gamma * x · y + coef0)^degree
    /// </summary>
    protected T ComputePolynomialKernel(Vector<T> x, Vector<T> y)
    {
        T dot = ComputeLinearKernel(x, y);
        T gamma = GetGamma();
        T result = NumOps.Add(
            NumOps.Multiply(gamma, dot),
            NumOps.FromDouble(Options.Coef0)
        );
        return NumOps.Power(result, NumOps.FromDouble(Options.Degree));
    }

    /// <summary>
    /// Computes RBF kernel: K(x, y) = exp(-gamma * ||x - y||^2)
    /// </summary>
    protected T ComputeRBFKernel(Vector<T> x, Vector<T> y)
    {
        // Hot path inside SMO training: each sample's ComputeError calls
        // ComputeDecision, which loops the full training set evaluating this
        // kernel — at default opts that's tens of millions of element-level
        // hits per Train(). Profiling on PR #1184 showed every Vector<T>[i]
        // here acquired the deferred-materializer monitor, putting 99% of
        // SVC train wall-clock in Monitor.Enter_Slowpath. Materialising the
        // backing arrays once via .ToArray() and then indexing them keeps
        // the inner loop on plain memory access.
        var xArr = x.ToArray();
        var yArr = y.ToArray();
        return ComputeRBFKernelArrays(xArr, yArr);
    }

    /// <summary>
    /// Array-typed RBF kernel for callers that already have backing arrays
    /// (e.g. <see cref="SupportVectorClassifier{T}"/>'s SMO loop, which
    /// pre-extracts <c>_xTrain</c> rows once and reuses them across every
    /// inner iteration).
    /// </summary>
    protected T ComputeRBFKernelArrays(T[] x, T[] y)
    {
        // exp(-||sqrt(gamma) (x - y)||^2): scaling before squaring means the sum of squares only
        // overflows (Half: past 65504) where the kernel is 0 anyway
        T gamma = GetGamma();

        // The solver evaluates this O(n^2) times, so for double and float it is a plain loop over the two rows:
        // the same scale-then-square, with no vectors allocated per call (two per call made the kernel 87% of an
        // RBF fit, #2952).
        if ((object)x is double[] xd && (object)y is double[] yd)
        {
            double root = Math.Sqrt(NumOps.ToDouble(gamma));
            double sum = 0.0;
            for (int k = 0; k < xd.Length; k++)
            {
                double scaled = (xd[k] - yd[k]) * root;
                sum += scaled * scaled;
            }

            return NumOps.FromDouble(Math.Exp(-sum));
        }

        if ((object)x is float[] xf && (object)y is float[] yf)
        {
            float root = (float)Math.Sqrt(NumOps.ToDouble(gamma));
            float sum = 0.0f;
            for (int k = 0; k < xf.Length; k++)
            {
                float scaled = (xf[k] - yf[k]) * root;
                sum += scaled * scaled;
            }

            return NumOps.FromDouble((float)Math.Exp(-sum));
        }

        var diff = Engine.Multiply(Engine.Subtract(Vector<T>.Wrap(x), Vector<T>.Wrap(y)), NumOps.Sqrt(gamma));
        return NumOps.Exp(NumOps.Negate(Engine.DotProduct(diff, diff)));
    }

    /// <summary>
    /// The [a.Rows, b.Rows] kernel matrix K[i, j] = kernel(a_i, b_j) for the configured kernel.
    /// </summary>
    /// <param name="a">The first set of samples (rows).</param>
    /// <param name="b">The second set of samples (rows).</param>
    /// <returns>The kernel matrix.</returns>
    private protected Tensor<T> ComputeKernelMatrix(Matrix<T> a, Matrix<T> b)
    {
        var engine = Engine;
        int n = a.Rows;
        int m = b.Rows;
        if (n == 0 || m == 0)
        {
            return new Tensor<T>(new[] { n, m });
        }

        var left = Tensor<T>.FromMatrix(a);
        var right = Tensor<T>.FromMatrix(b);
        T gamma = GetGamma();
        T coef0 = NumOps.FromDouble(Options.Coef0);

        switch (Options.Kernel)
        {
            case KernelType.Polynomial:
                return engine.TensorPower(
                    engine.TensorAddScalar(engine.TensorMultiplyScalar(LinearKernelMatrix(left, right), gamma), coef0),
                    NumOps.FromDouble(Options.Degree));
            case KernelType.RBF:
            {
                // exp(-||sqrt(gamma) a - sqrt(gamma) b||^2): scaling before squaring means the sums of
                // squares only overflow (Half: past 65504) where the kernel is 0 anyway
                T rootGamma = NumOps.Sqrt(gamma);
                var squared = PairwiseReduction(engine.TensorMultiplyScalar(left, rootGamma), engine.TensorMultiplyScalar(right, rootGamma), squared: true);
                return engine.TensorExp(engine.TensorNegate(squared));
            }
            case KernelType.Sigmoid:
            {
                // tanh(x) = (exp(2x) - 1) / (exp(2x) + 1)
                var result = engine.TensorAddScalar(engine.TensorMultiplyScalar(LinearKernelMatrix(left, right), gamma), coef0);
                var exp2x = engine.TensorExp(engine.TensorMultiplyScalar(result, NumOps.FromDouble(2.0)));
                return engine.TensorDivide(engine.TensorSubtractScalar(exp2x, NumOps.One), engine.TensorAddScalar(exp2x, NumOps.One));
            }
            case KernelType.Laplacian:
                return engine.TensorExp(engine.TensorMultiplyScalar(PairwiseReduction(left, right, squared: false), NumOps.Negate(gamma)));
            default:
                return LinearKernelMatrix(left, right);
        }
    }

    /// <summary>
    /// a * b^T.
    /// </summary>
    private Tensor<T> LinearKernelMatrix(Tensor<T> a, Tensor<T> b)
    {
        return Engine.TensorMatMul(a, Engine.TensorTranspose(b));
    }

    /// <summary>
    /// sum_k (a_ik - b_jk)^2 (or sum_k |a_ik - b_jk|) for every pair, computed exactly in row blocks.
    /// </summary>
    private Tensor<T> PairwiseReduction(Tensor<T> a, Tensor<T> b, bool squared)
    {
        var engine = Engine;
        int n = a.Shape[0];
        int m = b.Shape[0];
        int d = a.Shape[1];
        var right = b.Reshape(1, m, d);
        int batch = Math.Max(1, (1 << 22) / Math.Max(1, m * Math.Max(1, d)));
        var blocks = new List<Tensor<T>>();
        for (int start = 0; start < n; start += batch)
        {
            int rows = Math.Min(batch, n - start);
            var diff = engine.TensorSubtract(a.Slice(0, start, start + rows).Reshape(rows, 1, d), right);
            var terms = squared ? engine.TensorMultiply(diff, diff) : engine.TensorAbs(diff);
            blocks.Add(engine.ReduceSum(terms, new[] { 2 }, false));
        }

        return blocks.Count == 1 ? blocks[0] : engine.TensorConcatenate(blocks.ToArray(), 0);
    }

    /// <summary>
    /// Computes sigmoid kernel: K(x, y) = tanh(gamma * x · y + coef0)
    /// </summary>
    protected T ComputeSigmoidKernel(Vector<T> x, Vector<T> y)
    {
        T dot = ComputeLinearKernel(x, y);
        T gamma = GetGamma();
        T result = NumOps.Add(
            NumOps.Multiply(gamma, dot),
            NumOps.FromDouble(Options.Coef0)
        );
        // tanh(x) = (exp(2x) - 1) / (exp(2x) + 1)
        T exp2x = NumOps.Exp(NumOps.Multiply(NumOps.FromDouble(2.0), result));
        return NumOps.Divide(
            NumOps.Subtract(exp2x, NumOps.One),
            NumOps.Add(exp2x, NumOps.One)
        );
    }

    /// <summary>
    /// Computes Laplacian kernel: K(x, y) = exp(-gamma * ||x - y||_1)
    /// </summary>
    protected T ComputeLaplacianKernel(Vector<T> x, Vector<T> y)
    {
        // exp(-gamma * ||x - y||_1)
        T manhattanNorm = x.Length == 0 ? NumOps.Zero : Engine.TensorSum(Engine.TensorAbs(Engine.Subtract(x, y).AsTensor()));
        T gamma = GetGamma();
        return NumOps.Exp(NumOps.Negate(NumOps.Multiply(gamma, manhattanNorm)));
    }

    /// <summary>
    /// +1 for the positive class (the last class label) and -1 for every other label.
    /// </summary>
    // The "scale" kernel coefficient of the last fit, 1 / (n_features * variance of the training values); zero
    // before a fit and when the options give a coefficient.
    private double _fitGamma;

    // How a fit on more than two classes was decomposed: one machine per class against the rest, or (false) one
    // per pair of classes.
    private protected bool _fitOneVsRest;

    /// <summary>
    /// Learns the "scale" kernel coefficient the options document as the default: 1 / (n_features * variance of
    /// every training value), and 1 when the data has no variance.
    /// </summary>
    private protected void FitGamma(Matrix<T> x)
    {
        _fitGamma = 0.0;
        if (Options.Gamma.HasValue || x.Rows == 0 || x.Columns == 0)
        {
            return;
        }

        double[] values = Tensor<T>.FromMatrix(x).Contiguous().Cast<double>().ToArray();
        double mean = 0.0;
        foreach (double value in values) mean += value;
        mean /= values.Length;
        double variance = 0.0;
        foreach (double value in values) variance += (value - mean) * (value - mean);
        variance /= values.Length;
        _fitGamma = variance > 0.0 ? 1.0 / (x.Columns * variance) : 1.0;
    }

    /// <summary>The training rows of each class, in class-label order.</summary>
    private protected int[][] RowsByClass(Vector<T> y)
    {
        if (ClassLabels is null)
        {
            throw new InvalidOperationException("Model has not been trained.");
        }

        T[] labels = ClassLabels.ToArray();
        var rows = new int[labels.Length][];
        var targets = y.AsTensor();
        T zero = NumOps.Zero;
        for (int c = 0; c < labels.Length; c++)
        {
            rows[c] = y.Length == 0
                ? Array.Empty<int>()
                : IndicesAbove(Engine.TensorEquals(targets, labels[c]).ToVector(), zero);
        }

        return rows;
    }

    /// <summary>
    /// The binary machines of a multi-class fit, each as the rows it calls positive and the rows it calls
    /// negative: class against class for every pair in (first, second) order, or class against the rest.
    /// </summary>
    private protected List<(int[] Positive, int[] Negative)> Machines(int[][] rowsByClass)
    {
        var machines = new List<(int[] Positive, int[] Negative)>();
        int classes = rowsByClass.Length;
        if (_fitOneVsRest)
        {
            for (int c = 0; c < classes; c++)
            {
                var rest = new List<int>();
                for (int other = 0; other < classes; other++)
                {
                    if (other != c) rest.AddRange(rowsByClass[other]);
                }

                machines.Add((rowsByClass[c], rest.ToArray()));
            }

            return machines;
        }

        for (int first = 0; first < classes; first++)
        {
            for (int second = first + 1; second < classes; second++)
            {
                machines.Add((rowsByClass[first], rowsByClass[second]));
            }
        }

        return machines;
    }

    /// <summary>
    /// Fits every binary machine of a multi-class problem. <paramref name="solve"/> is given a machine's training
    /// rows and their +1/-1 targets and returns its multipliers (one per row given) and its intercept.
    /// </summary>
    /// <returns>
    /// The multipliers as a [training rows, machines] table in row-major order (zero where a row is not in a
    /// machine), and one intercept per machine.
    /// </returns>
    private protected (Vector<T> Alphas, Vector<T> Intercepts) FitMachines(
        Vector<T> y, Func<int[], Vector<T>, (Vector<T> Alphas, T Bias)> solve)
    {
        int n = y.Length;
        var machines = Machines(RowsByClass(y));
        int count = machines.Count;
        T[] table = FilledVector(n * count, NumOps.Zero).ToArray();
        var intercepts = new T[count];
        T one = NumOps.One;
        T minusOne = NumOps.Negate(NumOps.One);
        for (int m = 0; m < count; m++)
        {
            var (positive, negative) = machines[m];
            var rows = new int[positive.Length + negative.Length];
            positive.CopyTo(rows, 0);
            negative.CopyTo(rows, positive.Length);
            var targets = Vector<T>.Concatenate(FilledVector(positive.Length, one), FilledVector(negative.Length, minusOne));

            var (alphas, bias) = solve(rows, targets);
            T[] solved = alphas.ToArray();
            for (int i = 0; i < rows.Length; i++) table[rows[i] * count + m] = solved[i];
            intercepts[m] = bias;
        }

        return (new Vector<T>(table), new Vector<T>(intercepts));
    }

    /// <summary>
    /// The signed coefficient (multiplier times target) of every training row in every machine, as a
    /// [training rows, machines] tensor.
    /// </summary>
    private protected Tensor<T> MachineCoefficients(Vector<T> trainLabels, Vector<T> alphas)
    {
        int n = trainLabels.Length;
        var machines = Machines(RowsByClass(trainLabels));
        int count = machines.Count;
        if (alphas.Length != n * count)
        {
            throw new InvalidOperationException(
                $"The fitted multipliers hold {alphas.Length} values where {n} training rows and {count} machines need {n * count}.");
        }

        T[] signs = FilledVector(n * count, NumOps.Zero).ToArray();
        T one = NumOps.One;
        T minusOne = NumOps.Negate(NumOps.One);
        for (int m = 0; m < count; m++)
        {
            foreach (int row in machines[m].Positive) signs[row * count + m] = one;
            foreach (int row in machines[m].Negative) signs[row * count + m] = minusOne;
        }

        return Engine.Multiply(alphas, new Vector<T>(signs)).AsTensor().Reshape(n, count);
    }

    /// <summary>The decision value of every machine for every input row, row-major [rows, machines].</summary>
    private protected double[] KernelMachineDecisions(
        Matrix<T> input, Matrix<T> train, Vector<T> trainLabels, Vector<T> alphas, Vector<T> intercepts)
    {
        if (train.Rows == 0)
        {
            // No row supports any machine: every decision is its intercept.
            return AddIntercepts(new Tensor<T>(new[] { input.Rows, intercepts.Length }), intercepts, input.Rows);
        }

        var coefficients = MachineCoefficients(trainLabels, alphas);
        var sums = Engine.TensorMatMul(ComputeKernelMatrix(input, train), coefficients);
        return AddIntercepts(sums, intercepts, input.Rows);
    }

    /// <summary>
    /// Drops the training rows whose multiplier is zero in every machine, with their labels and multipliers.
    /// </summary>
    /// <remarks>
    /// They add nothing to any decision, and a saved model would pass them on. Only exact zeros go: the thresholds
    /// that decide which rows are reported as support vectors would change the decisions.
    /// </remarks>
    private protected void KeepSupportingRows(ref Matrix<T>? train, ref Vector<T>? trainLabels, ref Vector<T>? alphas)
    {
        if (train is null || trainLabels is null || alphas is null || train.Rows == 0) return;

        int rows = train.Rows;
        int machines = alphas.Length / rows;
        double[] multipliers = alphas.AsTensor().Contiguous().Cast<double>().ToArray();
        int[] kept = Enumerable.Range(0, rows)
            .Where(row => Enumerable.Range(row * machines, machines).Any(i => multipliers[i] != 0.0)).ToArray();
        if (kept.Length == rows) return;

        alphas = SelectElements(alphas,
            kept.SelectMany(row => Enumerable.Range(row * machines, machines)).ToArray());
        trainLabels = SelectElements(trainLabels, kept);
        train = kept.Length == 0 ? new Matrix<T>(0, train.Columns) : train.GetRows(kept);
    }

    private protected static double[] AddIntercepts(Tensor<T> sums, Vector<T> intercepts, int rows)
    {
        double[] decisions = sums.Contiguous().Cast<double>().ToArray();
        double[] bias = intercepts.AsTensor().Contiguous().Cast<double>().ToArray();
        int count = bias.Length;
        for (int i = 0; i < rows; i++)
        {
            for (int m = 0; m < count; m++) decisions[i * count + m] += bias[m];
        }

        return decisions;
    }

    /// <summary>
    /// One score per class from the machines' decision values, row-major [rows, classes]. One-vs-rest decisions
    /// are the scores. Pairwise decisions are turned into each class's votes plus a confidence term kept inside
    /// (-1/3, 1/3), so it orders classes with equal votes and never outweighs a vote.
    /// </summary>
    private protected double[] ClassScores(double[] decisions, int rows)
    {
        int classes = NumClasses;
        if (_fitOneVsRest)
        {
            return decisions;
        }

        int count = classes * (classes - 1) / 2;
        var scores = new double[rows * classes];
        var confidence = new double[classes];
        var votes = new double[classes];
        for (int i = 0; i < rows; i++)
        {
            Array.Clear(confidence, 0, classes);
            Array.Clear(votes, 0, classes);
            int m = 0;
            for (int first = 0; first < classes; first++)
            {
                for (int second = first + 1; second < classes; second++, m++)
                {
                    double decision = decisions[i * count + m];
                    confidence[first] += decision;
                    confidence[second] -= decision;
                    if (decision < 0.0) votes[second] += 1.0;
                    else votes[first] += 1.0;
                }
            }

            for (int c = 0; c < classes; c++)
            {
                scores[i * classes + c] = votes[c] + confidence[c] / (3.0 * (Math.Abs(confidence[c]) + 1.0));
            }
        }

        return scores;
    }

    /// <summary>The scores as probabilities: a softmax over each row, so the likeliest class is the predicted one.</summary>
    private protected static double[] SoftmaxRows(double[] scores, int rows, int classes)
    {
        var probabilities = new double[scores.Length];
        for (int i = 0; i < rows; i++)
        {
            double largest = double.NegativeInfinity;
            for (int c = 0; c < classes; c++) largest = Math.Max(largest, scores[i * classes + c]);
            double total = 0.0;
            for (int c = 0; c < classes; c++)
            {
                probabilities[i * classes + c] = Math.Exp(scores[i * classes + c] - largest);
                total += probabilities[i * classes + c];
            }

            for (int c = 0; c < classes; c++) probabilities[i * classes + c] /= total;
        }

        return probabilities;
    }

    private protected static Matrix<T> ToMatrix(double[] values, int rows, int columns)
    {
        return rows == 0 || columns == 0
            ? new Matrix<T>(rows, columns)
            : new Vector<double>(values).AsTensor().Cast<T>().Reshape(rows, columns).ToMatrix();
    }

    /// <summary>The class label of the largest score in each row.</summary>
    private protected Vector<T> LabelsOfLargest(Matrix<T> scores)
    {
        if (ClassLabels is null)
        {
            throw new InvalidOperationException("Model has not been trained.");
        }

        if (scores.Rows == 0)
        {
            return new Vector<T>(0);
        }

        var indices = ArgMaxRows(scores);
        return Engine.TensorGather(ClassLabels.AsTensor(), indices.Reshape(indices.Length), 0).AsVector();
    }

    /// <summary>
    /// Records the support vectors of a multi-class fit: the training rows with a multiplier in any machine, and
    /// their signed coefficients as [machines, support vectors].
    /// </summary>
    private protected void SetMachineSupportVectors(Matrix<T> train, Vector<T> trainLabels, Vector<T> alphas, double threshold)
    {
        int n = train.Rows;
        var coefficients = MachineCoefficients(trainLabels, alphas);
        int count = n == 0 ? 0 : coefficients.Length / n;
        double[] values = coefficients.Contiguous().Cast<double>().ToArray();
        var support = new List<int>();
        for (int row = 0; row < n; row++)
        {
            for (int m = 0; m < count; m++)
            {
                if (Math.Abs(values[row * count + m]) > threshold)
                {
                    support.Add(row);
                    break;
                }
            }
        }

        _supportVectors = null;
        _dualCoef = null;
        if (support.Count == 0)
        {
            return;
        }

        _supportVectors = train.GetRows(support.ToArray());
        var dual = new double[count * support.Count];
        for (int m = 0; m < count; m++)
        {
            for (int k = 0; k < support.Count; k++) dual[m * support.Count + k] = values[support[k] * count + m];
        }

        _dualCoef = ToMatrix(dual, count, support.Count);
    }

    private protected Vector<T> SignedTargets(Vector<T> y)
    {
        if (ClassLabels is null || y.Length == 0)
        {
            return new Vector<T>(y.Length);
        }

        var isPositive = Engine.TensorEquals(y.AsTensor(), ClassLabels[ClassLabels.Length - 1]);
        return Engine.TensorSubtractScalar(Engine.TensorMultiplyScalar(isPositive, NumOps.FromDouble(2.0)), NumOps.One).ToVector();
    }

    /// <summary>
    /// Indices i with values[i] &gt; threshold, in increasing order.
    /// </summary>
    private protected int[] IndicesAbove(Vector<T> values, T threshold)
    {
        if (values.Length == 0)
        {
            return Array.Empty<int>();
        }

        var positions = Engine.TensorNonzero(Engine.TensorGreaterThan(values.AsTensor(), threshold));
        return positions.Length == 0 ? Array.Empty<int>() : positions.Reshape(positions.Length).ToArray();
    }

    /// <summary>
    /// bias + sum_i coefficients[i] * kernel(input_row, train_i) for every input row, as an [input.Rows, 1] matrix.
    /// </summary>
    private protected Matrix<T> KernelDecisions(Matrix<T> input, Matrix<T> train, Vector<T> coefficients, T bias)
    {
        var engine = Engine;
        if (input.Rows == 0)
        {
            return new Matrix<T>(0, 1);
        }

        if (train.Rows == 0)
        {
            var constant = new Tensor<T>(new[] { input.Rows, 1 });
            engine.TensorFill(constant, bias);
            return constant.ToMatrix();
        }

        var kernel = ComputeKernelMatrix(input, train);
        var sums = engine.TensorMatMul(kernel, coefficients.AsTensor().Reshape(coefficients.Length, 1));
        return engine.TensorAddScalar(sums, bias).ToMatrix();
    }

    /// <summary>
    /// Gets the gamma value, computing it automatically if not specified.
    /// </summary>
    protected T GetGamma()
    {
        if (Options.Gamma.HasValue)
        {
            return NumOps.FromDouble(Options.Gamma.Value);
        }

        // "scale", learned by FitGamma. A model saved before that existed has none and keeps 1 / n_features.
        return NumOps.FromDouble(_fitGamma > 0.0 ? _fitGamma : 1.0 / NumFeatures);
    }

    /// <summary>
    /// Extracts a row from a matrix as a vector.
    /// </summary>
    protected Vector<T> GetRow(Matrix<T> matrix, int row)
    {
        return matrix.GetRow(row);
    }

    /// <summary>
    /// Same as <see cref="GetRow"/> but returns a raw array — avoids the
    /// <see cref="Vector{T}"/> indexer's deferred-materializer monitor on hot
    /// paths. Callers that loop over the full training matrix should pre-cache
    /// these arrays ONCE rather than re-extracting per iteration.
    /// </summary>
    protected T[] GetRowArray(Matrix<T> matrix, int row)
    {
        return matrix.GetRow(row).ToArray();
    }

    /// <inheritdoc/>
    public override IFullModel<T, Matrix<T>, Vector<T>> WithParameters(Vector<T> parameters)
    {
        var newModel = Clone();
        if (newModel is SVMBase<T> svm)
        {
            svm.SetParameters(parameters);
        }
        return newModel;
    }



    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = base.GetModelMetadata();
        metadata.AdditionalInfo["Kernel"] = Options.Kernel.ToString();
        metadata.AdditionalInfo["C"] = Options.C;
        metadata.AdditionalInfo["Gamma"] = Options.Gamma?.ToString() ?? "auto";
        metadata.AdditionalInfo["NSupportVectors"] = NSupportVectors;
        return metadata;
    }
}
