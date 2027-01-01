using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.AnomalyDetection.Linear;

/// <summary>
/// Detects anomalies using Kernel PCA reconstruction error.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Kernel PCA extends PCA to capture non-linear patterns by mapping data
/// to a higher-dimensional feature space using a kernel function. Anomalies have high
/// reconstruction error when projected back from this space.
/// </para>
/// <para>
/// The algorithm works by:
/// 1. Compute kernel matrix (e.g., RBF kernel)
/// 2. Center the kernel matrix
/// 3. Extract principal components in kernel space
/// 4. Score = the squared reconstruction error of the point in kernel space
/// </para>
/// <para>
/// <b>When to use:</b>
/// - Non-linear relationships in data
/// - When linear PCA doesn't capture patterns well
/// - Complex, curved cluster structures
/// </para>
/// <para>
/// <b>Industry Standard Defaults:</b>
/// - Kernel: RBF (Gaussian)
/// - Gamma: 1/n_features (auto)
/// - Number of components: as many as explain 95% of the variance (explainedVariance)
/// - Contamination: 0.1 (10%)
/// </para>
/// <para>
/// Reference: Schölkopf, B., Smola, A., Müller, K.R. (1998). "Nonlinear Component Analysis
/// as a Kernel Eigenvalue Problem." Neural Computation.
/// </para>
/// <para>
/// <b>Saved files contain the training rows:</b> new rows are compared with them, so the detector cannot score without
/// them. Do not share a saved detector when its training data is private.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Kernel)]
[ModelTask(ModelTask.AnomalyDetection)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Nonlinear Component Analysis as a Kernel Eigenvalue Problem", "https://doi.org/10.1162/089976698300017467", Year = 1998, Authors = "Bernhard Scholkopf, Alexander Smola, Klaus-Robert Muller")]
// Scholkopf 1998 gives kernel PCA itself; the NOVELTY SCORE this detector reports -- the
// reconstruction error in feature space -- is Hoffmann's, and that is the rule the scoring
// semantics have to be judged against.
[ResearchPaper("Kernel PCA for Novelty Detection", "https://doi.org/10.1016/j.patcog.2006.07.009", Year = 2007, Authors = "Heiko Hoffmann")]
public partial class KernelPCADetector<T> : AnomalyDetectorBase<T>
{
    private const double DefaultExplainedVariance = 0.95;

    private readonly int? _nComponents;
    private readonly KernelType _kernel;
    private readonly double? _gamma;
    private readonly int _degree;
    private readonly double _coef0;
    private readonly double _explainedVariance;
    // The share of the variance that the fitted axes explain
    private double _fittedShare = double.NaN;
    [Buffer]
    private Matrix<T>? _trainingData;
    // The mean kernel value of every training row with all training rows
    [Buffer]
    private Vector<T>? _rowMeans;
    // The axes in terms of the training rows ([components, n]), divided by the roots of their eigenvalues
    [Buffer]
    private Matrix<T>? _axes;

    // The axes, their eigenvalues and the kernel means in a file of version 0, null otherwise
    private Matrix<T>? _alphas;
    private Vector<T>? _lambdas;
    private Vector<T>? _mean;
    // Whether the score is the root of the squared error, as in version 0
    private bool _scoresRoots;

    /// <inheritdoc/>
    /// <remarks>Version 1: the squared reconstruction error (was its root), with the variance share taken of the total.</remarks>
    private protected override int ScoringVersion => 1;

    private protected override bool ReadsOldFilesByName => true;

    /// <inheritdoc/>
    private protected override bool CanLoad(int savedVersion) => true;

    /// <inheritdoc/>
    /// <remarks>The axes are the same but for their scale, and the score was the root of the present one.</remarks>
    private protected override void AdoptOldFile(int savedVersion)
    {
        if (_kernel is not (KernelType.RBF or KernelType.Linear or KernelType.Polynomial))
        {
            _isFitted = false;
            throw new System.IO.InvalidDataException(
                $"KernelPCADetector: this file was saved by an older version that did not have the {_kernel} kernel and used zeros " +
                "instead. Refit the detector on the training data and save it again.");
        }

        if (_alphas is not { } alphas || _lambdas is not { } lambdas || _mean is not { } mean)
            throw new System.IO.InvalidDataException("KernelPCADetector: the file has no axes.");
        if (alphas.Rows > lambdas.Length || alphas.Columns != mean.Length)
            throw new System.IO.InvalidDataException("KernelPCADetector: the saved axes, eigenvalues and means do not agree.");
        // Version zero stored one unscaled eigenvector per row. As in Fit, scale whole rows at
        // once, keeping a zero row for each direction that the old scorer skipped.
        var scales = AnomalyTensorOps.ToDoubles(lambdas.AsTensor()).Take(alphas.Rows)
            .Select(value => value > 1e-10 ? 1.0 / Math.Sqrt(value) : 0.0).ToArray();
        _axes = alphas.Rows == 0 ? new Matrix<T>(1, mean.Length) : AnomalyTensorOps.MultiplyColumn(
            AnomalyTensorOps.ToTensor(alphas), AnomalyTensorOps.FromDoubles<T>(scales, alphas.Rows)).ToMatrix();
        _rowMeans = mean;
        _fittedShare = double.NaN;
        (_alphas, _lambdas, _mean) = (null, null, null);
        _scoresRoots = true;
        AllowForRounding();
    }

    // Kernel size from which Fit computes the leading eigenpairs with the truncated Krylov solver instead of a
    // full eigendecomposition (tests lower it to compare the two paths).
    internal int TruncatedEigenMinSize { get; set; } = AnomalyTensorOps.TruncatedEigenMinSize;

    /// <summary>Gets the number of principal axes, or null for as many as <see cref="ExplainedVariance"/> asks for.</summary>
    public int? NComponents => _nComponents;

    /// <summary>Gets the kernel.</summary>
    public KernelType Kernel => _kernel;

    /// <summary>Gets the kernel's gamma, or null for one over the number of columns.</summary>
    public double? Gamma => _gamma;

    /// <summary>Gets the degree of the polynomial kernel.</summary>
    public int Degree => _degree;

    /// <summary>Gets the constant term of the polynomial and sigmoid kernels.</summary>
    public double Coef0 => _coef0;

    /// <summary>Gets the share of the variance in effect.</summary>
    /// <remarks>
    /// Without a number of components this is the share asked for, 0.95 unless you set it. When <see cref="NComponents"/>
    /// decides, it is the share that those axes turned out to explain, or NaN before training.
    /// </remarks>
    public double ExplainedVariance => _nComponents is null ? _explainedVariance : _fittedShare;

    /// <summary>
    /// Creates a new Kernel PCA anomaly detector.
    /// </summary>
    /// <param name="nComponents">
    /// Number of principal axes in the kernel's space. Null (the default) takes the fewest that explain
    /// <paramref name="explainedVariance"/>. PyOD's default is all of them; every training row is then reproduced exactly,
    /// which leaves only rounding noise as its score. Pass the number of rows to get that.
    /// </param>
    /// <param name="kernel">
    /// Linear, RBF (the default), Polynomial or Sigmoid. With a Sigmoid kernel, axes of negative variance are left out.
    /// </param>
    /// <param name="gamma">Scale of the RBF, polynomial and sigmoid kernels. Null (the default) is 1 / columns.</param>
    /// <param name="contamination">Expected proportion of anomalies. Default is 0.1 (10%).</param>
    /// <param name="randomSeed">Not used by the method, which has no randomness. Default is 42.</param>
    /// <param name="degree">Degree of the polynomial kernel. Default is 3.</param>
    /// <param name="coef0">Constant term of the polynomial and sigmoid kernels. Default is 1.</param>
    /// <param name="explainedVariance">
    /// The share of the total variance in the kernel's space that the axes explain, above 0 and at most 1. Null (the
    /// default) is 0.95. Set either this or <paramref name="nComponents"/>, not both.
    /// </param>
    public KernelPCADetector(int? nComponents = null, KernelType kernel = KernelType.RBF, double? gamma = null,
        double contamination = 0.1, int randomSeed = 42, int degree = 3, double coef0 = 1,
        double? explainedVariance = null)
        : base(contamination, randomSeed)
    {
        if (nComponents < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(nComponents), "NComponents must be at least 1, or null.");
        }

        if (kernel is not (KernelType.Linear or KernelType.RBF or KernelType.Polynomial or KernelType.Sigmoid))
        {
            throw new ArgumentOutOfRangeException(nameof(kernel),
                $"The {kernel} kernel is not supported here. Use Linear, RBF, Polynomial or Sigmoid.");
        }

        if (gamma is double value && !(value > 0.0 && !double.IsInfinity(value)))
        {
            throw new ArgumentOutOfRangeException(nameof(gamma), "Gamma must be positive, or null.");
        }

        if (degree < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(degree), "Degree must be at least 1.");
        }

        if (double.IsNaN(coef0) || double.IsInfinity(coef0))
        {
            throw new ArgumentOutOfRangeException(nameof(coef0), "Coef0 must be a finite number.");
        }

        if (nComponents is not null && explainedVariance is not null)
        {
            throw new ArgumentException(
                $"Set either {nameof(nComponents)} or {nameof(explainedVariance)}, not both: each decides the number of axes.");
        }

        if (explainedVariance is double share && !(share > 0.0 && share <= 1.0))
        {
            throw new ArgumentOutOfRangeException(nameof(explainedVariance),
                "ExplainedVariance must be above 0 and at most 1. Recommended is 0.95.");
        }

        _nComponents = nComponents;
        _kernel = kernel;
        _gamma = gamma;
        _degree = degree;
        _coef0 = coef0;
        _explainedVariance = explainedVariance ?? DefaultExplainedVariance;
    }

    /// <inheritdoc/>
    public override void Fit(Matrix<T> X)
    {
        ValidateInput(X);
        BuildCancellation.ThrowIfRequested();

        int n = X.Rows;
        var engine = Engine;
        var data = Rows(X);
        var kernel = KernelValues(data, data, false);
        var rowMeans = engine.ReduceMean(kernel, new[] { 1 }, false);
        var centered = engine.TensorAddScalar(
            AnomalyTensorOps.SubtractRow(AnomalyTensorOps.SubtractColumn(kernel, rowMeans), rowMeans), engine.TensorMean(rowMeans));

        // The trace is the total variance, so the leading axes tell when their share is reached
        double total = Enumerable.Range(0, n).Sum(i => centered.AsSpan()[i * n + i]);
        double wanted = _explainedVariance * total;
        int kept = 0;
        double[] variances = Array.Empty<double>();
        Tensor<double>? vectors = null;
        // A few leading axes come faster from an iteration that finds only those
        if (_nComponents is int few && n >= TruncatedEigenMinSize && few <= n / 10)
        {
            (var values, vectors) = AnomalyTensorOps.LeadingSymmetricEigenDescending(centered, few, TruncatedEigenMinSize);
            variances = values.ToArray();
            kept = Kept(variances, wanted);
        }

        if (vectors is null)
        {
            var solver = new SymmetricEigenSolver(centered.ToArray(), n);
            variances = solver.Values;
            kept = Kept(variances, wanted);
            vectors = AnomalyTensorOps.FromDoubles<double>(solver.Vectors(Math.Max(1, kept)), Math.Max(1, kept), n);
        }

        BuildCancellation.ThrowIfRequested();
        _isFitted = false;
        _scoresRoots = false;
        _fittedShare = total > 0.0 ? Math.Min(1.0, variances.Take(kept).Sum() / total) : 1.0;
        var roots = variances.Take(kept).Select(v => 1.0 / Math.Sqrt(v)).ToArray();
        // No variance at all is kept as one axis of length zero
        _axes = kept == 0 ? new Matrix<T>(1, n) : AnomalyTensorOps.MultiplyColumn(
            engine.TensorSlice(vectors, new[] { 0, 0 }, new[] { kept, n }),
            AnomalyTensorOps.FromDoubles<double>(roots, kept)).Cast<T>().ToMatrix();
        _rowMeans = rowMeans.Cast<T>().ToVector();
        _trainingData = X.Clone();

        SetThresholdFromContamination(Score(X));
        _isFitted = true;
    }

    // How many of the leading axes to use; all of them when their variances do not yet reach the wanted sum.
    private int Kept(double[] variances, double wanted)
    {
        // scikit-learn's limit for an eigenvalue that is zero up to rounding
        double floor = Math.Max(0.0, 1e-12 * variances[0]);
        int most = Math.Min(variances.Length, _nComponents ?? variances.Length);
        double explained = 0.0;
        int kept = 0;
        for (; kept < most && variances[kept] > floor; kept++)
        {
            if (_nComponents is null && _explainedVariance < 1.0 && explained >= wanted) break;
            explained += variances[kept];
        }

        return kept;
    }

    /// <inheritdoc/>
    public override Vector<T> ScoreAnomalies(Matrix<T> X)
    {
        EnsureFitted();
        return Score(X);
    }

    private static Tensor<double> Rows(Matrix<T> X) => AnomalyTensorOps.FromDoubles<double>(
        AnomalyTensorOps.ToFiniteDoubles(AnomalyTensorOps.ToTensor(X), nameof(X)), X.Rows, X.Columns);

    // Version 0 had no coefficient in the polynomial kernel
    private double GammaFor(int columns, bool scoresRoots) => scoresRoots && _kernel == KernelType.Polynomial ? 1.0 : _gamma ?? 1.0 / columns;

    // k(a, b) for the rows of a ([m, d]) and b ([n, d]).
    private Tensor<double> KernelValues(Tensor<double> a, Tensor<double> b, bool scoresRoots)
    {
        var engine = Engine;
        double gamma = GammaFor(a.Shape[1], scoresRoots);
        return _kernel == KernelType.RBF
            ? engine.TensorExp(engine.TensorMultiplyScalar(AnomalyTensorOps.PairwiseSquaredDistances(a, b), -gamma))
            : OfProducts(engine.TensorMatMul(a, engine.TensorTranspose(b)), gamma);
    }

    // The linear, polynomial and sigmoid kernels are functions of the inner product.
    private Tensor<double> OfProducts(Tensor<double> products, double gamma)
    {
        var engine = Engine;
        if (_kernel == KernelType.Linear) return products;
        var shifted = engine.TensorAddScalar(engine.TensorMultiplyScalar(products, gamma), _coef0);
        return _kernel == KernelType.Polynomial ? engine.TensorPower(shifted, _degree) : engine.Tanh(shifted);
    }

    private Vector<T> Score(Matrix<T> X)
    {
        ValidateInput(X);
        if (_trainingData is not { } trainingData || _rowMeans is not { } rowMeans || _axes is not { } axes)
        {
            throw new InvalidOperationException("Model not properly fitted.");
        }

        if (X.Columns != trainingData.Columns)
        {
            throw new ArgumentException(
                $"Input has {X.Columns} features, but model was fitted with {trainingData.Columns} features.", nameof(X));
        }

        var engine = Engine;
        var training = Rows(trainingData);
        var means = rowMeans.AsTensor().Cast<double>();
        double grandMean = engine.TensorMean(means);
        double gamma = GammaFor(X.Columns, _scoresRoots);
        var directions = engine.TensorTranspose(AnomalyTensorOps.ToTensor(axes).Cast<double>());

        // Hoffmann (2007): the squared length of a centred row in the kernel's space, k(x, x) - 2 mean k(x, .) + mean k(., .),
        // minus its squared projections on the axes. Blocks of rows bound the size of the kernel matrix.
        var scores = AnomalyTensorOps.MapRowBlocks(Rows(X), trainingData.Rows, rows =>
        {
            var kernel = KernelValues(rows, training, _scoresRoots);
            var kernelMeans = engine.ReduceMean(kernel, new[] { 1 }, false);
            var self = _kernel == KernelType.RBF
                ? Tensor<double>.CreateOnes(new[] { rows.Shape[0] })
                : OfProducts(engine.ReduceSum(engine.TensorSquare(rows), new[] { 1 }, false), gamma);
            var lengths = engine.TensorAddScalar(
                engine.TensorSubtract(self, engine.TensorMultiplyScalar(kernelMeans, 2.0)), grandMean);
            var centered = engine.TensorAddScalar(
                AnomalyTensorOps.SubtractRow(AnomalyTensorOps.SubtractColumn(kernel, kernelMeans), means), grandMean);
            return engine.TensorSubtract(lengths, engine.ReduceSum(
                engine.TensorSquare(engine.TensorMatMul(centered, directions)), new[] { 1 }, false));
        });
        if (_scoresRoots) scores = engine.TensorSqrt(engine.TensorMax(scores, 0.0));
        return RowDistances.ToVector<T>(scores.ToArray());
    }
}
