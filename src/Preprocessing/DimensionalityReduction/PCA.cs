using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Extensions;
using AiDotNet.Helpers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Enums;
using AiDotNet.Attributes;

namespace AiDotNet.Preprocessing.DimensionalityReduction;

/// <summary>
/// Principal Component Analysis for dimensionality reduction.
/// </summary>
/// <remarks>
/// <para>
/// PCA finds the directions of maximum variance in the data and projects the data
/// onto these principal components. This reduces dimensionality while preserving
/// as much variance as possible.
/// </para>
/// <para>
/// PCA is useful for:
/// - Reducing the number of features while retaining most information
/// - Removing multicollinearity between features
/// - Visualizing high-dimensional data
/// - Noise reduction
/// </para>
/// <para>
/// The defaults, the solver chosen by <see cref="PCASolver.Auto"/> and the results are those of scikit-learn's PCA. The
/// decomposition runs in double precision whatever <typeparamref name="T"/> is.
/// </para>
/// <para><b>For Beginners:</b> PCA transforms your features into new features called
/// "principal components" that are:
/// - Uncorrelated with each other
/// - Ordered by importance (how much variance they explain)
/// - Linear combinations of your original features
///
/// Example: 100 features might be reduced to 10 principal components that capture
/// 95% of the information in your data.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations (e.g., float, double).</typeparam>
[ComponentType(ComponentType.DimensionReducer)]
[PipelineStage(PipelineStage.Preprocessing)]
public class PCA<T> : TransformerBase<T, Matrix<T>, Matrix<T>>
{
    private readonly int? _nComponents;
    private readonly double? _varianceRatio;
    private readonly bool _whiten;

    // Fitted parameters
    private Vector<T>? _mean;
    private Matrix<T>? _components; // Principal component vectors (eigenvectors), one per row
    private Vector<T>? _explainedVariance;
    private Vector<T>? _explainedVarianceRatio;
    private Vector<T>? _singularValues;
    private double _noiseVariance;

    /// <summary>
    /// Gets the number of components to keep, or null when all are kept or <see cref="VarianceRatio"/> decides.
    /// </summary>
    public int? NComponents => _nComponents;

    /// <summary>
    /// Gets the target variance ratio to retain.
    /// </summary>
    public double? VarianceRatio => _varianceRatio;

    /// <summary>
    /// Gets whether whitening is applied.
    /// </summary>
    public bool Whiten => _whiten;

    /// <summary>
    /// Gets the solver asked for.
    /// </summary>
    public PCASolver Solver { get; }

    /// <summary>
    /// Gets the seed of the randomized solver, or null when every fit draws a new one.
    /// </summary>
    public int? Seed { get; }

    /// <summary>
    /// Gets the mean of each feature.
    /// </summary>
    public Vector<T>? Mean => _mean;

    /// <summary>
    /// Gets the principal components (each row is a component).
    /// </summary>
    public Matrix<T>? Components => _components;

    /// <summary>
    /// Gets the explained variance for each component.
    /// </summary>
    public Vector<T>? ExplainedVariance => _explainedVariance;

    /// <summary>
    /// Gets the explained variance ratio for each component.
    /// </summary>
    public Vector<T>? ExplainedVarianceRatio => _explainedVarianceRatio;

    /// <summary>
    /// Gets the singular values.
    /// </summary>
    public Vector<T>? SingularValues => _singularValues;

    /// <summary>
    /// Gets the noise variance of the probabilistic PCA model (Tipping and Bishop 1999): the average variance of the
    /// components that were dropped, zero when none were.
    /// </summary>
    public T NoiseVariance => NumOps.FromDouble(_noiseVariance);

    /// <summary>
    /// Gets the number of components after fitting.
    /// </summary>
    public int NComponentsOut => _components?.Rows ?? 0;

    /// <summary>
    /// Gets whether this transformer supports inverse transformation.
    /// </summary>
    public override bool SupportsInverseTransform => true;

    /// <summary>
    /// Creates a new instance of <see cref="PCA{T}"/>.
    /// </summary>
    /// <param name="nComponents">
    /// Number of components to keep, at most the smaller of the number of rows and features. If null, keeps that many.
    /// </param>
    /// <param name="varianceRatio">
    /// Keep enough components to explain more than this fraction (0-1) of the variance. Cannot be combined with
    /// <paramref name="nComponents"/>.
    /// </param>
    /// <param name="whiten">If true, scale components to unit variance. Defaults to false.</param>
    /// <param name="solver">How the components are computed. Defaults to <see cref="PCASolver.Auto"/>.</param>
    /// <param name="seed">Seed of the randomized solver; null draws a new one for every fit.</param>
    public PCA(
        int? nComponents = null,
        double? varianceRatio = null,
        bool whiten = false,
        PCASolver solver = PCASolver.Auto,
        int? seed = null)
    {
        if (nComponents.HasValue && nComponents.Value < 1)
        {
            throw new ArgumentException("Number of components must be at least 1.", nameof(nComponents));
        }

        if (varianceRatio.HasValue && !(varianceRatio.Value > 0 && varianceRatio.Value <= 1))
        {
            throw new ArgumentException("Variance ratio must be between 0 and 1.", nameof(varianceRatio));
        }

        if (nComponents.HasValue && varianceRatio.HasValue)
        {
            throw new ArgumentException("Set either the number of components or the variance ratio, not both.");
        }

        if (solver == PCASolver.Randomized && varianceRatio.HasValue)
        {
            throw new ArgumentException(
                "The randomized solver computes a fixed number of components and cannot choose it from a variance ratio.");
        }

        _nComponents = nComponents;
        _varianceRatio = varianceRatio;
        _whiten = whiten;
        Solver = solver;
        Seed = seed;
    }

    /// <summary>
    /// Fits PCA by computing principal components.
    /// </summary>
    /// <param name="data">The training data matrix.</param>
    protected override void FitCore(Matrix<T> data)
    {
        int n = data.Rows;
        int p = data.Columns;
        if (n < 2 || p < 1)
        {
            throw new ArgumentException($"PCA needs at least 2 rows and 1 feature, got {n} x {p}.", nameof(data));
        }

        LinalgDispatch<T>.RefuseIntegralFactors("principal component analysis");

        int most = Math.Min(n, p);
        if (_nComponents > most)
        {
            throw new ArgumentException(
                $"Cannot keep {_nComponents} components: {n} rows with {p} features have at most {most}.", nameof(data));
        }

        PCASolver solver = Solver == PCASolver.Auto ? ChooseSolver(n, p) : Solver;

        // Component directions as columns, and the variance along each, largest first.
        Tensor<double> directions;
        double[] variances;
        double totalVariance;
        double[] mean;

        if (solver == PCASolver.CovarianceEigen
            && typeof(T) == typeof(double)
            && Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null)
        {
            (directions, variances, mean) = FitCovarianceEigenDouble(data, n, p);
            totalVariance = 0.0;
            for (int i = 0; i < variances.Length; i++) totalVariance += variances[i];
        }
        else
        {
            var (centered, centeredMean) = Center(data);
            mean = centeredMean;
            if (solver == PCASolver.Randomized)
            {
                (directions, var singular) = RandomizedDirections(centered, _nComponents ?? most);
                variances = singular.Select(s => s * s / (n - 1)).ToArray();
                totalVariance = Engine.TensorSum(Engine.TensorSquare(centered)) / (n - 1);
            }
            else
            {
                (directions, variances) = solver == PCASolver.CovarianceEigen
                    ? EigenDirections(centered)
                    : SingularDirections(centered);
                totalVariance = variances.Sum();
            }
        }

        int kept = _nComponents ?? most;
        if (_varianceRatio is double target)
        {
            // scikit-learn: searchsorted(ratio_cumsum, target, side="right") + 1, so a cumulative ratio exactly equal
            // to the target keeps one more component.
            double cumulative = 0.0;
            kept = 1;
            foreach (double variance in variances)
            {
                cumulative += variance / totalVariance;
                if (!(cumulative <= target)) break;
                kept++;
            }

            kept = Math.Min(kept, most);
        }

        _noiseVariance = kept == most ? 0.0
            : solver == PCASolver.Randomized ? Math.Max(0.0, totalVariance - variances.Sum()) / (most - kept)
            : variances.Skip(kept).Average();

        var keptVariances = variances.Take(kept).ToArray();
        _mean = ToVector(mean);
        _explainedVariance = ToVector(keptVariances);
        _explainedVarianceRatio = ToVector(keptVariances.Select(v => v / totalVariance));
        _singularValues = ToVector(keptVariances.Select(v => Math.Sqrt(v * (n - 1))));

        var signed = DimensionalityReductionOps.AlignColumnSigns(
            DimensionalityReductionOps.FirstColumns(directions, kept));
        _components = Engine.TensorTranspose(signed).Cast<T>().ToMatrix();
    }

    /// <summary>scikit-learn's svd_solver='auto' rule.</summary>
    private PCASolver ChooseSolver(int n, int p)
    {
        if (p <= 1000 && n >= 10 * (long)p) return PCASolver.CovarianceEigen;
        if (Math.Max(n, p) <= 500) return PCASolver.Full;
        return _nComponents < 0.8 * Math.Min(n, p) ? PCASolver.Randomized : PCASolver.Full;
    }

    /// <summary>The data minus its column means, and the means, in double.</summary>
    private (Tensor<double> Centered, double[] Mean) Center(Matrix<T> data)
    {
        int n = data.Rows, p = data.Columns;
        var values = FiniteValues(data);
        var mean = new double[p];
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < p; j++)
            {
                mean[j] += values[i * p + j];
            }
        }

        for (int j = 0; j < p; j++) mean[j] /= n;
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < p; j++) values[i * p + j] -= mean[j];
        }

        return (new Tensor<double>(values, new[] { n, p }), mean);
    }

    private static double[] FiniteValues(Matrix<T> data)
    {
        var values = HostDoubles.Of(data);
        HostDoubles.RequireFinite(values, "PCA does not accept NaN or infinite values.");
        return values;
    }

    private Vector<T> ToVector(IEnumerable<double> values) => HostDoubles.ToVector<T>(values.ToArray());

    private static (Tensor<double> Directions, double[] Variances) EigenDirections(Tensor<double> centered)
    {
        double degrees = centered.Shape[0] - 1;
        var (values, vectors) = DimensionalityReductionOps.SymmetricEigen(
            DimensionalityReductionOps.TransposeMatMul(centered, centered), descending: true);

        // Rounding can leave a tiny negative eigenvalue where the variance is zero.
        return (vectors, values.ToArray().Select(v => Math.Max(v, 0.0) / degrees).ToArray());
    }

    private (Tensor<double> Directions, double[] Variances) SingularDirections(Tensor<double> centered)
    {
        double degrees = centered.Shape[0] - 1;
        var (_, singular, rightTransposed) = LinalgDispatch<double>.Svd(centered, fullMatrices: false);
        return (Engine.TensorTranspose(rightTransposed), singular.ToArray().Select(s => s * s / degrees).ToArray());
    }

    /// <summary>
    /// The leading right singular vectors by a randomized range finder (Halko, Martinsson and Tropp 2011) with
    /// scikit-learn's settings: 10 extra directions, and 7 power iterations below a tenth of the full rank, else 4.
    /// </summary>
    private (Tensor<double> Directions, double[] Singular) RandomizedDirections(Tensor<double> centered, int count)
    {
        int rows = centered.Shape[0], columns = centered.Shape[1], smallest = Math.Min(rows, columns);
        bool wide = rows < columns;
        var tall = wide ? Engine.TensorTranspose(centered) : centered;
        var tallTransposed = wide ? centered : Engine.TensorTranspose(centered);

        var random = Seed is int seed ? RandomHelper.CreateSeededRandom(seed) : RandomHelper.CreateSecureRandom();
        int sampled = Math.Min(count + 10, smallest);
        var start = new double[checked(smallest * sampled)];
        for (int i = 0; i < start.Length; i++) start[i] = random.NextGaussian();

        var basis = new Tensor<double>(start, new[] { smallest, sampled });
        int iterations = count < 0.1 * smallest ? 7 : 4;
        for (int i = 0; i < iterations; i++)
        {
            basis = LinalgDispatch<double>.QR(Engine.TensorMatMul(tall, basis)).Q;
            basis = LinalgDispatch<double>.QR(Engine.TensorMatMul(tallTransposed, basis)).Q;
        }

        basis = LinalgDispatch<double>.QR(Engine.TensorMatMul(tall, basis)).Q;
        var (left, singular, rightTransposed) = LinalgDispatch<double>.Svd(
            DimensionalityReductionOps.TransposeMatMul(basis, tall), fullMatrices: false);
        var directions = wide ? Engine.TensorMatMul(basis, left) : Engine.TensorTranspose(rightTransposed);
        return (directions, singular.ToArray().Take(count).ToArray());
    }

    private (Vector<T> Mean, Matrix<T> Components, Vector<T> Variance) Fitted()
    {
        if (_mean is null || _components is null || _explainedVariance is null)
        {
            throw new InvalidOperationException("PCA has not been fitted.");
        }

        return (_mean, _components, _explainedVariance);
    }

    private static void RequireColumns(Matrix<T> data, int expected, string what)
    {
        if (data.Columns != expected)
        {
            throw new ArgumentException($"PCA expects {expected} {what}, got {data.Columns} columns.", nameof(data));
        }
    }

    /// <summary>
    /// Transforms data by projecting onto principal components.
    /// </summary>
    /// <param name="data">The data to transform.</param>
    /// <returns>The transformed data.</returns>
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        var (mean, components, variance) = Fitted();
        RequireColumns(data, mean.Length, "features");

        if (typeof(T) == typeof(double)
            && Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null)
        {
            return TransformCoreDouble(data, mean, components, variance);
        }

        FiniteValues(data);

        var centered = DimensionalityReductionOps.SubtractRow(Tensor<T>.FromMatrix(data), Tensor<T>.FromVector(mean));
        var projected = DimensionalityReductionOps.MatMulTranspose(centered, Tensor<T>.FromMatrix(components));

        if (_whiten)
        {
            // As scikit-learn, a deviation below the precision of T is raised to it, so a component without variance
            // does not divide by zero.
            double least = Precision();
            var deviations = ToVector(HostDoubles.Of(variance).Select(v => Math.Max(Math.Sqrt(v), least)));
            projected = Engine.TensorDivide(projected, DimensionalityReductionOps.AsRow(Tensor<T>.FromVector(deviations)));
        }

        return projected.ToMatrix();
    }

    /// <summary>The machine epsilon of T; that of double for a type more precise than double.</summary>
    private static double Precision()
        => typeof(T) == typeof(float) ? 1.1920928955078125e-07
            : typeof(T) == typeof(Half) ? 9.765625e-04
            : 2.220446049250313e-16;

    /// <summary>
    /// Transforms data back to original space.
    /// </summary>
    /// <param name="data">The transformed data.</param>
    /// <returns>Data in original feature space.</returns>
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        var (mean, components, variance) = Fitted();
        RequireColumns(data, components.Rows, "components");

        if (typeof(T) == typeof(double)
            && Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null)
        {
            return InverseTransformCoreDouble(data, mean, components, variance);
        }

        var scores = Tensor<T>.FromMatrix(data);

        if (_whiten)
        {
            var deviations = ToVector(HostDoubles.Of(variance).Select(v => Math.Sqrt(v)));
            scores = DimensionalityReductionOps.ScaleColumns(scores, Tensor<T>.FromVector(deviations));
        }

        var reconstructed = Engine.TensorMatMul(scores, Tensor<T>.FromMatrix(components));
        return DimensionalityReductionOps.AddRow(reconstructed, Tensor<T>.FromVector(mean)).ToMatrix();
    }

    private static (Tensor<double> Directions, double[] Variances, double[] Mean) FitCovarianceEigenDouble(Matrix<T> data, int n, int p)
    {
        ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));
        var mean = new double[p];
        ref double mRef = ref mean[0];

        int total = n * p;
        for (int idx = 0; idx < total; idx++)
        {
            double v = Unsafe.Add(ref src, idx);
            if (double.IsNaN(v) || double.IsInfinity(v))
            {
                throw new ArgumentException("PCA does not accept NaN or infinite values.");
            }
        }

        int simdWidth = System.Numerics.Vector<double>.Count;
        for (int r = 0; r < n; r++)
        {
            int rowOff = r * p;
            int j = 0;
            for (; j <= p - simdWidth; j += simdWidth)
            {
                var v = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref src, rowOff + j)));
                var m = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref mRef, j)));
                Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref mRef, j)), m + v);
            }
            for (; j < p; j++)
            {
                Unsafe.Add(ref mRef, j) += Unsafe.Add(ref src, rowOff + j);
            }
        }

        double invN = 1.0 / n;
        for (int j = 0; j < p; j++)
        {
            Unsafe.Add(ref mRef, j) *= invN;
        }

        long gramSize = (long)p * p;
        if (gramSize > int.MaxValue)
        {
            throw new ArgumentOutOfRangeException(
                nameof(data),
                $"Feature count {p} requires {gramSize} Gram-matrix elements, exceeding maximum array length.");
        }

        var gram = new double[(int)gramSize];
        double[] rowBuf = ArrayPool<double>.Shared.Rent(p);
        try
        {
            ref double rRef = ref rowBuf[0];
            ref double gRef = ref gram[0];
            for (int r = 0; r < n; r++)
            {
                int rowOff = r * p;
                int j = 0;
                for (; j <= p - simdWidth; j += simdWidth)
                {
                    var v = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref src, rowOff + j)));
                    var m = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref mRef, j)));
                    Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref rRef, j)), v - m);
                }
                for (; j < p; j++)
                {
                    Unsafe.Add(ref rRef, j) = Unsafe.Add(ref src, rowOff + j) - Unsafe.Add(ref mRef, j);
                }

                for (int i = 0; i < p; i++)
                {
                    double ri = Unsafe.Add(ref rRef, i);
                    var vRi = new System.Numerics.Vector<double>(ri);
                    int gOff = i * p;
                    int k = i;
                    for (; k <= p - simdWidth; k += simdWidth)
                    {
                        var rk = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref rRef, k)));
                        var gk = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref gRef, gOff + k)));
                        Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref gRef, gOff + k)), gk + vRi * rk);
                    }
                    for (; k < p; k++)
                    {
                        Unsafe.Add(ref gRef, gOff + k) += ri * Unsafe.Add(ref rRef, k);
                    }
                }
            }

            for (int i = 0; i < p; i++)
            {
                for (int j = i + 1; j < p; j++)
                {
                    Unsafe.Add(ref gRef, j * p + i) = Unsafe.Add(ref gRef, i * p + j);
                }
            }
        }
        finally
        {
            ArrayPool<double>.Shared.Return(rowBuf);
        }

        double degrees = n - 1;
        var (values, vectors) = DimensionalityReductionOps.SymmetricEigen(
            new Tensor<double>(gram, new[] { p, p }), descending: true);
        var valSpan = values.AsSpan();
        var variances = new double[valSpan.Length];
        for (int i = 0; i < valSpan.Length; i++)
        {
            double ev = valSpan[i];
            variances[i] = ev > 0.0 ? ev / degrees : 0.0;
        }

        return (vectors, variances, mean);
    }

    private Matrix<T> TransformCoreDouble(Matrix<T> data, Vector<T> mean, Matrix<T> components, Vector<T> variance)
    {
        int n = data.Rows;
        int p = data.Columns;
        int k = components.Rows;
        var result = new Matrix<T>(n, k);
        if (n == 0 || k == 0) return result;

        ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));
        int total = n * p;
        for (int idx = 0; idx < total; idx++)
        {
            double v = Unsafe.Add(ref src, idx);
            if (double.IsNaN(v) || double.IsInfinity(v))
            {
                throw new ArgumentException("PCA does not accept NaN or infinite values.");
            }
        }

        ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
        ref double mRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(mean.AsSpan()));
        ref double cRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(components.AsSpan()));

        double[] rowBuf = ArrayPool<double>.Shared.Rent(p);
        double[]? invDev = _whiten ? ArrayPool<double>.Shared.Rent(k) : null;
        try
        {
            if (invDev is not null)
            {
                double least = Precision();
                ref double vRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(variance.AsSpan()));
                for (int c = 0; c < k; c++)
                {
                    double d = Math.Sqrt(Unsafe.Add(ref vRef, c));
                    if (d < least) d = least;
                    invDev[c] = 1.0 / d;
                }
            }

            ref double rRef = ref rowBuf[0];
            int simdWidth = System.Numerics.Vector<double>.Count;

            for (int r = 0; r < n; r++)
            {
                int srcOff = r * p;
                int j = 0;
                for (; j <= p - simdWidth; j += simdWidth)
                {
                    var v = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref src, srcOff + j)));
                    var m = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref mRef, j)));
                    Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref rRef, j)), v - m);
                }
                for (; j < p; j++)
                {
                    Unsafe.Add(ref rRef, j) = Unsafe.Add(ref src, srcOff + j) - Unsafe.Add(ref mRef, j);
                }

                int dstOff = r * k;
                for (int c = 0; c < k; c++)
                {
                    int compOff = c * p;
                    var vSum = System.Numerics.Vector<double>.Zero;
                    int col = 0;
                    for (; col <= p - simdWidth; col += simdWidth)
                    {
                        var rv = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref rRef, col)));
                        var cv = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref cRef, compOff + col)));
                        vSum += rv * cv;
                    }
                    double sum = System.Numerics.Vector.Dot(vSum, System.Numerics.Vector<double>.One);
                    for (; col < p; col++)
                    {
                        sum += Unsafe.Add(ref rRef, col) * Unsafe.Add(ref cRef, compOff + col);
                    }

                    if (invDev is not null)
                    {
                        sum *= invDev[c];
                    }
                    Unsafe.Add(ref dst, dstOff + c) = sum;
                }
            }
        }
        finally
        {
            ArrayPool<double>.Shared.Return(rowBuf);
            if (invDev is not null) ArrayPool<double>.Shared.Return(invDev);
        }

        return result;
    }

    private Matrix<T> InverseTransformCoreDouble(Matrix<T> data, Vector<T> mean, Matrix<T> components, Vector<T> variance)
    {
        int n = data.Rows;
        int k = components.Rows;
        int p = components.Columns;
        var result = new Matrix<T>(n, p);
        if (n == 0 || p == 0) return result;

        ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));
        ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
        ref double mRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(mean.AsSpan()));
        ref double cRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(components.AsSpan()));

        double[]? dev = _whiten ? ArrayPool<double>.Shared.Rent(k) : null;
        try
        {
            if (dev is not null)
            {
                ref double vRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(variance.AsSpan()));
                for (int c = 0; c < k; c++)
                {
                    dev[c] = Math.Sqrt(Unsafe.Add(ref vRef, c));
                }
            }

            int simdWidth = System.Numerics.Vector<double>.Count;
            for (int r = 0; r < n; r++)
            {
                int dstOff = r * p;
                // Initialize row with mean
                int j = 0;
                for (; j <= p - simdWidth; j += simdWidth)
                {
                    var m = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref mRef, j)));
                    Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref dst, dstOff + j)), m);
                }
                for (; j < p; j++)
                {
                    Unsafe.Add(ref dst, dstOff + j) = Unsafe.Add(ref mRef, j);
                }

                // Accumulate scores[r, c] * components[c, :]
                int srcOff = r * k;
                for (int c = 0; c < k; c++)
                {
                    double s = Unsafe.Add(ref src, srcOff + c);
                    if (dev is not null) s *= dev[c];
                    var vS = new System.Numerics.Vector<double>(s);
                    int compOff = c * p;
                    int col = 0;
                    for (; col <= p - simdWidth; col += simdWidth)
                    {
                        var d = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref dst, dstOff + col)));
                        var cv = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref cRef, compOff + col)));
                        Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref dst, dstOff + col)), d + vS * cv);
                    }
                    for (; col < p; col++)
                    {
                        Unsafe.Add(ref dst, dstOff + col) += s * Unsafe.Add(ref cRef, compOff + col);
                    }
                }
            }
        }
        finally
        {
            if (dev is not null) ArrayPool<double>.Shared.Return(dev);
        }

        return result;
    }

    /// <summary>
    /// The covariance of the data under the fitted model: the kept components' variances, and
    /// <see cref="NoiseVariance"/> in every other direction.
    /// </summary>
    /// <returns>A [features, features] matrix.</returns>
    public Matrix<T> GetCovariance()
    {
        EnsureFitted();
        return FromSpectrum(variance => Math.Max(variance, _noiseVariance), _noiseVariance);
    }

    /// <summary>
    /// The inverse of <see cref="GetCovariance"/>.
    /// </summary>
    /// <returns>A [features, features] matrix.</returns>
    /// <exception cref="InvalidOperationException">The covariance has a direction without variance, so it has no inverse.</exception>
    public Matrix<T> GetPrecision()
    {
        EnsureFitted();
        RequireInvertible();
        return FromSpectrum(
            variance => 1.0 / Math.Max(variance, _noiseVariance), _noiseVariance > 0.0 ? 1.0 / _noiseVariance : 0.0);
    }

    /// <summary>
    /// The log-likelihood of each row under the probabilistic PCA model (Tipping and Bishop 1999).
    /// </summary>
    /// <param name="data">The rows to score.</param>
    /// <returns>One log-likelihood per row; unusual rows score low.</returns>
    /// <exception cref="InvalidOperationException">The fitted covariance has a direction without variance.</exception>
    public Vector<T> ScoreSamples(Matrix<T> data) => ToVector(LogLikelihoods(data));

    /// <summary>
    /// The average of <see cref="ScoreSamples"/>: higher means the model describes the data better.
    /// </summary>
    /// <param name="data">The rows to score.</param>
    /// <returns>The mean log-likelihood of the rows.</returns>
    /// <exception cref="InvalidOperationException">The fitted covariance has a direction without variance.</exception>
    public T Score(Matrix<T> data)
    {
        var scores = LogLikelihoods(data);
        if (scores.Length == 0) throw new ArgumentException("There are no rows to score.", nameof(data));
        return NumOps.FromDouble(scores.Average());
    }

    private double[] LogLikelihoods(Matrix<T> data)
    {
        EnsureFitted();
        ValidateInputData(data);
        var (mean, components, variance) = Fitted();
        RequireColumns(data, mean.Length, "features");
        RequireInvertible();

        int p = mean.Length, k = components.Rows;
        var rows = FiniteValues(data);
        var center = HostDoubles.Of(mean);
        for (int i = 0; i < rows.Length; i++) rows[i] -= center[i % p];

        var centered = new Tensor<double>(rows, new[] { data.Rows, p });
        var directions = InDouble(components);
        var scores = DimensionalityReductionOps.MatMulTranspose(centered, directions);
        var along = scores.ToArray();
        var outside = Engine.TensorSubtract(centered, Engine.TensorMatMul(scores, directions)).ToArray();

        var spread = HostDoubles.Of(variance);
        double constant = p * Math.Log(2.0 * Math.PI) + (k < p ? (p - k) * Math.Log(_noiseVariance) : 0.0);
        for (int c = 0; c < k; c++)
        {
            spread[c] = Math.Max(spread[c], _noiseVariance);
            constant += Math.Log(spread[c]);
        }

        var result = new double[data.Rows];
        for (int i = 0; i < result.Length; i++)
        {
            double distance = 0.0, residual = 0.0;
            for (int c = 0; c < k; c++) distance += along[i * k + c] * along[i * k + c] / spread[c];
            for (int j = 0; j < p && k < p; j++) residual += outside[i * p + j] * outside[i * p + j];
            if (k < p) distance += residual / _noiseVariance;
            result[i] = -0.5 * (distance + constant);
        }

        return result;
    }

    /// <summary>
    /// The [features, features] matrix with the value of <paramref name="along"/> in each component's direction and
    /// <paramref name="elsewhere"/> in the directions orthogonal to all of them.
    /// </summary>
    private Matrix<T> FromSpectrum(Func<double, double> along, double elsewhere)
    {
        var (_, components, variance) = Fitted();
        int p = components.Columns;
        var directions = InDouble(components);
        var weights = HostDoubles.Of(variance).Select(v => along(v) - elsewhere).ToArray();
        var product = DimensionalityReductionOps.TransposeMatMul(
            directions,
            DimensionalityReductionOps.ScaleRows(directions, new Tensor<double>(weights, new[] { weights.Length }))).ToArray();
        for (int i = 0; i < p; i++) product[i * p + i] += elsewhere;
        return HostDoubles.ToMatrix<T>(product, p, p);
    }

    private Tensor<double> InDouble(Matrix<T> matrix)
        => new(HostDoubles.Of(matrix), new[] { matrix.Rows, matrix.Columns });

    private void RequireInvertible()
    {
        var (_, components, variance) = Fitted();
        double largest = NumOps.ToDouble(variance[0]);
        double smallest = components.Rows < components.Columns
            ? _noiseVariance
            : Math.Max(NumOps.ToDouble(variance[variance.Length - 1]), _noiseVariance);
        if (!(smallest > largest * components.Columns * 2.220446049250313e-16))
        {
            throw new InvalidOperationException(
                "The fitted covariance is singular: some direction has no variance. Keep fewer components, or remove " +
                "constant and duplicate features.");
        }
    }

    /// <summary>
    /// Gets the output feature names after transformation.
    /// </summary>
    public override string[] GetFeatureNamesOut(string[]? inputFeatureNames = null)
    {
        var names = new string[NComponentsOut];
        for (int i = 0; i < names.Length; i++)
        {
            names[i] = $"PC{i + 1}";
        }
        return names;
    }
}
