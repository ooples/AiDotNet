using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Helpers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Enums;
using AiDotNet.Attributes;

namespace AiDotNet.Preprocessing.FeatureSelection.Bandit;

/// <summary>
/// Thompson Sampling based Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Selects features using Thompson Sampling, a Bayesian approach to the
/// multi-armed bandit problem that maintains probability distributions over
/// feature quality.
/// </para>
/// <para><b>For Beginners:</b> Thompson Sampling treats each feature as a "slot machine"
/// with unknown payout. Instead of tracking a single estimate, we maintain a probability
/// distribution (Beta distribution) representing our belief about each feature's quality.
/// We sample from these distributions and pick the feature with the highest sample.
/// This naturally balances exploration (trying uncertain features) and exploitation
/// (using features we know are good).
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class ThompsonSamplingSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _nIterations;
    private readonly int? _randomState;

    private double[]? _alphas;
    private double[]? _betas;
    private double[]? _posteriorMeans;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public int NIterations => _nIterations;
    public double[]? Alphas => _alphas;
    public double[]? Betas => _betas;
    public double[]? PosteriorMeans => _posteriorMeans;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public ThompsonSamplingSelector(
        int nFeaturesToSelect = 10,
        int nIterations = 100,
        int? randomState = null,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));
        if (nIterations < 1)
            throw new ArgumentException("Number of iterations must be at least 1.", nameof(nIterations));

        _nFeaturesToSelect = nFeaturesToSelect;
        _nIterations = nIterations;
        _randomState = randomState;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "ThompsonSamplingSelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        if (n > 0 && p > 0
            && Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            FitCpuFast(data, target, n, p);
            return;
        }

        var rand = AiDotNet.Helpers.FitSeed.Start(_randomState, out int usedSeed);
        UsedSeed = usedSeed;

        if (p == 0)
        {
            _alphas = Array.Empty<double>();
            _betas = Array.Empty<double>();
            _posteriorMeans = Array.Empty<double>();
            _selectedIndices = Array.Empty<int>();
            IsFitted = true;
            return;
        }

        // Precompute feature-target correlations as true reward probabilities
        var baseCorrelations = new double[p];
        if (n > 0)
        {
            double[] xFlat = ConversionsHelper.ToDoubles<T>(data.AsSpan());
            double[] yFlat = ConversionsHelper.ToDoubles<T>(target.AsSpan());

            using (new NoGradScope<double>())
            {
                var xTensor = new Tensor<double>(xFlat, new[] { n, p });
                var yTensor = new Tensor<double>(yFlat, new[] { n, 1 });

                var xMean = Engine.ReduceMean(xTensor, new[] { 0 }, keepDims: true);
                var xCentered = Engine.TensorSubtract(xTensor, Engine.TensorBroadcastTo(xMean, new[] { n, p }));
                var yMean = Engine.ReduceMean(yTensor, new[] { 0 }, keepDims: true);
                var yCentered = Engine.TensorSubtract(yTensor, Engine.TensorBroadcastTo(yMean, new[] { n, 1 }));

                var covTensor = Engine.TensorMatMul(Engine.TensorTranspose(xCentered), yCentered);
                var varXTensor = Engine.ReduceSum(Engine.TensorMultiply(xCentered, xCentered), new[] { 0 }, keepDims: false);
                var varYTensor = Engine.ReduceSum(Engine.TensorMultiply(yCentered, yCentered), new[] { 0 }, keepDims: false);

                var covSpan = covTensor.AsSpan();
                var varXSpan = varXTensor.AsSpan();
                double targetVar = varYTensor.AsSpan()[0];

                for (int j = 0; j < p; j++)
                {
                    double denom = Math.Sqrt(varXSpan[j] * targetVar);
                    baseCorrelations[j] = denom > 1e-10 ? Math.Abs(covSpan[j] / denom) : 0.0;
                }
            }
        }

        // Initialize Beta distribution parameters (uniform prior: alpha=1, beta=1)
        _alphas = new double[p];
        _betas = new double[p];
        for (int j = 0; j < p; j++)
        {
            _alphas[j] = 1.0;
            _betas[j] = 1.0;
        }

        // Thompson Sampling iterations
        for (int iter = 0; iter < _nIterations; iter++)
        {
            // Sample from each arm's Beta distribution
            var samples = new double[p];
            int bestArm = 0;
            double bestSample = double.MinValue;

            for (int j = 0; j < p; j++)
            {
                samples[j] = SampleBeta(_alphas[j], _betas[j], rand);
                if (samples[j] > bestSample)
                {
                    bestSample = samples[j];
                    bestArm = j;
                }
            }

            // Pull the selected arm and observe reward
            double noise = (rand.NextDouble() - 0.5) * 0.2;
            double rewardProb = Math.Max(0, Math.Min(1, baseCorrelations[bestArm] + noise));
            bool success = rand.NextDouble() < rewardProb;

            // Update Beta distribution parameters
            if (success)
                _alphas[bestArm] += 1;
            else
                _betas[bestArm] += 1;
        }

        // Compute posterior means: alpha / (alpha + beta)
        _posteriorMeans = new double[p];
        for (int j = 0; j < p; j++)
            _posteriorMeans[j] = _alphas[j] / (_alphas[j] + _betas[j]);

        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        _selectedIndices = Enumerable.Range(0, p)
            .OrderByDescending(j => _posteriorMeans[j])
            .Take(numToSelect)
            .OrderBy(x => x)
            .ToArray();

        IsFitted = true;
    }

    /// <summary>
    /// Sample from a Beta(alpha, beta) distribution using the ratio of Gamma samples.
    /// </summary>
    private double SampleBeta(double alpha, double beta, Random rand)
    {
        double x = SampleGamma(alpha, rand);
        double gammaY = SampleGamma(beta, rand);
        return x / (x + gammaY);
    }

    /// <summary>
    /// Sample from a Gamma(shape, 1) distribution using Marsaglia-Tsang method.
    /// </summary>
    private double SampleGamma(double shape, Random rand)
    {
        if (shape < 1)
        {
            // Use Gamma(shape+1) / U^(1/shape)
            double u = rand.NextDouble();
            return SampleGamma(shape + 1, rand) * Math.Pow(u, 1.0 / shape);
        }

        double d = shape - 1.0 / 3.0;
        double c = 1.0 / Math.Sqrt(9.0 * d);

        while (true)
        {
            double x, v;
            do
            {
                x = SampleStandardNormal(rand);
                v = 1 + c * x;
            } while (v <= 0);

            v = v * v * v;
            double u = rand.NextDouble();

            if (u < 1 - 0.0331 * (x * x) * (x * x))
                return d * v;

            if (Math.Log(u) < 0.5 * x * x + d * (1 - v + Math.Log(v)))
                return d * v;
        }
    }

    /// <summary>
    /// Sample from standard normal distribution using Box-Muller transform.
    /// </summary>
    private double SampleStandardNormal(Random rand)
    {
        double u1, u2;
        do
        {
            u1 = rand.NextDouble();
            u2 = rand.NextDouble();
        } while (u1 <= double.Epsilon);

        return Math.Sqrt(-2 * Math.Log(u1)) * Math.Cos(2 * Math.PI * u2);
    }

    /// <inheritdoc />
    public Matrix<T> FitTransform(Matrix<T> data, Vector<T> target)
    {
        Fit(data, target);
        return Transform(data);
    }

    /// <inheritdoc />
    protected override Matrix<T> TransformCore(Matrix<T> data)
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("ThompsonSamplingSelector has not been fitted.");

        if (data.Columns < _nInputFeatures)
            throw new ArgumentException(
                $"Input data has {data.Columns} columns but selector was fitted on {_nInputFeatures} columns.",
                nameof(data));

        if (Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            return SelectColumnsCpuFast(data, _selectedIndices);
        }

        return PreprocessingTensorOps.SelectColumns(data, _selectedIndices);
    }

    private void FitCpuFast(Matrix<T> data, Vector<T> target, int n, int p)
    {
        var rand = AiDotNet.Helpers.FitSeed.Start(_randomState, out int usedSeed);
        UsedSeed = usedSeed;

        double[] baseCorr = ArrayPool<double>.Shared.Rent(p);
        try
        {
            var dataSpan = data.AsSpan();
            var targetSpan = target.AsSpan();
            double yMean = 0.0, yVar = 0.0;

            if (typeof(T) == typeof(double))
            {
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                ref double tRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
                for (int r = 0; r < n; r++) yMean += Unsafe.Add(ref tRef, r);
                yMean /= n;
                for (int r = 0; r < n; r++) { double dy = Unsafe.Add(ref tRef, r) - yMean; yVar += dy * dy; }
                for (int j = 0; j < p; j++)
                {
                    double xMean = 0.0;
                    for (int r = 0; r < n; r++) xMean += Unsafe.Add(ref dRef, r * p + j);
                    xMean /= n;
                    double cov = 0.0, xVar = 0.0;
                    for (int r = 0; r < n; r++)
                    {
                        double dx = Unsafe.Add(ref dRef, r * p + j) - xMean;
                        double dy = Unsafe.Add(ref tRef, r) - yMean;
                        cov += dx * dy;
                        xVar += dx * dx;
                    }
                    double denom = Math.Sqrt(xVar * yVar);
                    baseCorr[j] = denom > 1e-10 ? Math.Abs(cov / denom) : 0.0;
                }
            }
            else
            {
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                ref float tRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));
                for (int r = 0; r < n; r++) yMean += Unsafe.Add(ref tRef, r);
                yMean /= n;
                for (int r = 0; r < n; r++) { double dy = Unsafe.Add(ref tRef, r) - yMean; yVar += dy * dy; }
                for (int j = 0; j < p; j++)
                {
                    double xMean = 0.0;
                    for (int r = 0; r < n; r++) xMean += Unsafe.Add(ref dRef, r * p + j);
                    xMean /= n;
                    double cov = 0.0, xVar = 0.0;
                    for (int r = 0; r < n; r++)
                    {
                        double dx = Unsafe.Add(ref dRef, r * p + j) - xMean;
                        double dy = Unsafe.Add(ref tRef, r) - yMean;
                        cov += dx * dy;
                        xVar += dx * dx;
                    }
                    double denom = Math.Sqrt(xVar * yVar);
                    baseCorr[j] = denom > 1e-10 ? Math.Abs(cov / denom) : 0.0;
                }
            }

            var alphas = new double[p];
            var betas = new double[p];
            for (int j = 0; j < p; j++) { alphas[j] = 1.0; betas[j] = 1.0; }

            for (int iter = 0; iter < _nIterations; iter++)
            {
                int bestArm = 0;
                double bestSample = double.MinValue;
                for (int j = 0; j < p; j++)
                {
                    double s = SampleBeta(alphas[j], betas[j], rand);
                    if (s > bestSample) { bestSample = s; bestArm = j; }
                }

                double noise = (rand.NextDouble() - 0.5) * 0.2;
                double rewardProb = baseCorr[bestArm] + noise;
                if (rewardProb < 0.0) rewardProb = 0.0;
                else if (rewardProb > 1.0) rewardProb = 1.0;
                if (rand.NextDouble() < rewardProb) alphas[bestArm] += 1.0;
                else betas[bestArm] += 1.0;
            }

            var postMeans = new double[p];
            for (int j = 0; j < p; j++)
                postMeans[j] = alphas[j] / (alphas[j] + betas[j]);

            _alphas = alphas;
            _betas = betas;
            _posteriorMeans = postMeans;

            int numToSelect = Math.Min(_nFeaturesToSelect, p);
            int[] order = new int[p];
            for (int j = 0; j < p; j++) order[j] = j;
            Array.Sort(order, (a, b) =>
            {
                int cmp = postMeans[b].CompareTo(postMeans[a]);
                return cmp != 0 ? cmp : a.CompareTo(b);
            });
            var selected = new int[numToSelect];
            Array.Copy(order, selected, numToSelect);
            Array.Sort(selected);
            _selectedIndices = selected;
            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(baseCorr);
        }
    }

    private static Matrix<T> SelectColumnsCpuFast(Matrix<T> data, int[] selectedIndices)
    {
        int n = data.Rows;
        int p = data.Columns;
        int k = selectedIndices.Length;
        var result = new Matrix<T>(n, k);
        if (k == 0)
            return result;

        int[] indices = ArrayPool<int>.Shared.Rent(k);
        try
        {
            for (int c = 0; c < k; c++)
            {
                int column = selectedIndices[c];
                if ((uint)column >= (uint)p)
                    throw new ArgumentOutOfRangeException(nameof(selectedIndices));
                indices[c] = column;
            }

            if (n == 0)
                return result;

            var srcSpan = data.AsSpan();
            var dstSpan = result.AsWritableSpan();
            ref T srcRef = ref MemoryMarshal.GetReference(srcSpan);
            ref T dstRef = ref MemoryMarshal.GetReference(dstSpan);

            for (int r = 0; r < n; r++)
            {
                int srcRow = r * p;
                int dstRow = r * k;
                for (int c = 0; c < k; c++)
                    Unsafe.Add(ref dstRef, dstRow + c) = Unsafe.Add(ref srcRef, srcRow + indices[c]);
            }

            return result;
        }
        finally
        {
            ArrayPool<int>.Shared.Return(indices);
        }
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("ThompsonSamplingSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("ThompsonSamplingSelector has not been fitted.");

        var mask = new bool[_nInputFeatures];
        foreach (int idx in _selectedIndices)
            mask[idx] = true;

        return mask;
    }

    /// <inheritdoc />
    public override string[] GetFeatureNamesOut(string[]? inputFeatureNames = null)
    {
        if (_selectedIndices is null) return [];

        if (inputFeatureNames is null)
            return _selectedIndices.Select(i => $"Feature{i}").ToArray();

        return _selectedIndices
            .Where(i => i < inputFeatureNames.Length)
            .Select(i => inputFeatureNames[i])
            .ToArray();
    }
}
