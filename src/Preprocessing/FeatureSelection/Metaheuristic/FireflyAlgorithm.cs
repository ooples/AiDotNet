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
using AiDotNet.Preprocessing.FeatureSelection.Helpers;

namespace AiDotNet.Preprocessing.FeatureSelection.Metaheuristic;

/// <summary>
/// Firefly Algorithm for feature selection.
/// </summary>
/// <remarks>
/// <para>
/// Firefly Algorithm is inspired by the flashing behavior of fireflies.
/// Brighter fireflies attract dimmer ones, with attraction decreasing with
/// distance. This creates a natural clustering toward optimal solutions.
/// </para>
/// <para><b>For Beginners:</b> Imagine fireflies searching for the best spot
/// in a forest. Brighter fireflies (better solutions) attract dimmer ones,
/// so all fireflies gradually move toward the brightest areas. In feature
/// selection, "brightness" represents how good a set of features is.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class FireflyAlgorithm<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _populationSize;
    private readonly int _maxIterations;
    private readonly double _alpha;
    private readonly double _beta0;
    private readonly double _gamma;
    private readonly int? _randomState;

    private Vector<T>? _featureScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public int PopulationSize => _populationSize;
    public int MaxIterations => _maxIterations;
    public Vector<T>? FeatureScores => _featureScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public FireflyAlgorithm(
        int nFeaturesToSelect = 10,
        int populationSize = 25,
        int maxIterations = 50,
        double alpha = 0.5,
        double beta0 = 1.0,
        double gamma = 1.0,
        int? randomState = null,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));
        if (populationSize < 2)
            throw new ArgumentException("Population size must be at least 2.", nameof(populationSize));
        if (maxIterations < 1)
            throw new ArgumentException("Max iterations must be at least 1.", nameof(maxIterations));

        _nFeaturesToSelect = nFeaturesToSelect;
        _populationSize = populationSize;
        _maxIterations = maxIterations;
        _alpha = alpha;
        _beta0 = beta0;
        _gamma = gamma;
        _randomState = randomState;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "FireflyAlgorithm requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int p = data.Columns;
        int targetCount = Math.Min(_nFeaturesToSelect, p);

        if (data.Rows > 0 && p > 0
            && Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            FitCpuFast(data, target, p, targetCount);
            return;
        }

        var random = _randomState.HasValue
            ? RandomHelper.CreateSeededRandom(_randomState.Value)
            : RandomHelper.CreateSecureRandom();

        var correlations = PopulationSearchOps.AbsTargetCorrelations(data, target, NumOps.Zero);
        Func<Tensor<T>, Tensor<T>> score = rows => PopulationSearchOps.ThresholdFitness(rows, correlations, targetCount, 0.1);

        // Initialize fireflies
        var fireflies = PopulationSearchOps.Uniform<T>(random, _populationSize, p);
        var intensity = score(fireflies);

        // The best position over every evaluation is retained: a firefly with no brighter peer moves randomly and
        // can lose fitness, so the final population alone can miss the best solution found
        int bestIndex = PopulationSearchOps.ArgMax(intensity);
        var best = PopulationSearchOps.Row(fireflies, bestIndex);
        var bestFitness = PopulationSearchOps.At(intensity, bestIndex);
        Func<Tensor<T>, Tensor<T>> evaluate = rows =>
        {
            var result = score(rows);
            int index = PopulationSearchOps.ArgMax(result);
            var candidate = PopulationSearchOps.At(result, index);
            if (PopulationSearchOps.Greater(candidate, bestFitness))
            {
                bestFitness = candidate;
                best = PopulationSearchOps.Row(rows, index);
            }

            return result;
        };

        // Main loop
        for (int iter = 0; iter < _maxIterations; iter++)
            Generation(ref fireflies, ref intensity, evaluate, random, _alpha, _beta0, _gamma);

        _featureScores = best.ToVector();

        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(best, numToSelect);

        IsFitted = true;
    }

    /// <summary>
    /// One generation of Yang (2009): every firefly i moves towards each brighter firefly j,
    /// x_i = x_i + beta0 exp(-gamma r_ij^2) (x_j - x_i) + alpha (u - 1/2) with u ~ U[0, 1]^d, and its light
    /// intensity is updated after each move; a firefly with no brighter one moves randomly,
    /// x_i = x_i + alpha (u - 1/2). Positions are clamped to [0, 1].
    /// </summary>
    internal static void Generation(
        ref Tensor<T> fireflies, ref Tensor<T> intensity, Func<Tensor<T>, Tensor<T>> evaluate, Random random,
        double alpha, double beta0, double gamma)
    {
        var engine = AiDotNetEngine.Current;
        int m = fireflies.Shape[0];
        int p = fireflies.Shape[1];
        for (int i = 0; i < m; i++)
        {
            // Firefly i's position and intensity are kept locally through its moves and written back once: replacing
            // the row in the population after every pairwise move rewrote all m * p entries each time
            var position = PopulationSearchOps.Row(fireflies, i);
            var brightness = PopulationSearchOps.At(intensity, i);
            bool moved = false;
            for (int j = 0; j < m; j++)
            {
                if (j == i || !PopulationSearchOps.Greater(PopulationSearchOps.At(intensity, j), brightness))
                    continue;

                position = Attract(
                    position, PopulationSearchOps.Row(fireflies, j), PopulationSearchOps.Uniform<T>(random, p), alpha, beta0, gamma);
                brightness = evaluate(engine.Reshape(position, new[] { 1, p }));
                moved = true;
            }

            if (!moved)
            {
                position = RandomMove(position, PopulationSearchOps.Uniform<T>(random, p), alpha);
                brightness = evaluate(engine.Reshape(position, new[] { 1, p }));
            }

            fireflies = PopulationSearchOps.ReplaceRow(fireflies, i, position);
            intensity = PopulationSearchOps.ReplaceAt(intensity, i, brightness);
        }
    }

    /// <summary>
    /// The move of firefly i towards j: x_i + beta0 exp(-gamma |x_i - x_j|^2) (x_j - x_i) + alpha (u - 1/2),
    /// clamped to [0, 1].
    /// </summary>
    internal static Tensor<T> Attract(Tensor<T> xi, Tensor<T> xj, Tensor<T> u, double alpha, double beta0, double gamma)
    {
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        var difference = engine.TensorSubtract(xj, xi);
        var squaredDistance = engine.ReduceSum(engine.TensorSquare(difference), new[] { 0 }, true); // [1]
        var attractiveness = engine.TensorMultiplyScalar(
            engine.TensorExp(engine.TensorMultiplyScalar(squaredDistance, ops.FromDouble(-gamma))), ops.FromDouble(beta0));
        var step = engine.TensorAdd(
            PopulationSearchOps.Scale(difference, attractiveness), PopulationSearchOps.Affine(u, alpha, -alpha / 2));
        return PopulationSearchOps.Clamp01(engine.TensorAdd(xi, step));
    }

    /// <summary>The random move of a firefly with no brighter one: x + alpha (u - 1/2), clamped to [0, 1].</summary>
    internal static Tensor<T> RandomMove(Tensor<T> x, Tensor<T> u, double alpha) =>
        PopulationSearchOps.Clamp01(AiDotNetEngine.Current.TensorAdd(x, PopulationSearchOps.Affine(u, alpha, -alpha / 2)));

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
            throw new InvalidOperationException("FireflyAlgorithm has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            return SelectColumnsCpuFast(data, _selectedIndices);
        }

        return PreprocessingTensorOps.SelectColumns(data, _selectedIndices);
    }

    private void FitCpuFast(Matrix<T> data, Vector<T> target, int p, int targetCount)
    {
        int n = data.Rows;
        int m = _populationSize;
        var random = _randomState.HasValue
            ? RandomHelper.CreateSeededRandom(_randomState.Value)
            : RandomHelper.CreateSecureRandom();

        double[] correlations = ArrayPool<double>.Shared.Rent(p);
        double[] fireflies = ArrayPool<double>.Shared.Rent(m * p);
        double[] intensity = ArrayPool<double>.Shared.Rent(m);
        double[] best = ArrayPool<double>.Shared.Rent(p);
        double[] pos = ArrayPool<double>.Shared.Rent(p);
        try
        {
            ComputeAbsTargetCorrelationsCpuFast(data, target, n, p, correlations);

            int total = m * p;
            for (int i = 0; i < total; i++)
                fireflies[i] = random.NextDouble();

            int bestIdx = 0;
            for (int i = 0; i < m; i++)
            {
                double f = EvaluateThresholdFitness(fireflies, i * p, p, correlations, targetCount, 0.1);
                intensity[i] = f;
                if (f > intensity[bestIdx]) bestIdx = i;
            }

            double bestFitness = intensity[bestIdx];
            Array.Copy(fireflies, bestIdx * p, best, 0, p);

            double halfAlpha = _alpha * 0.5;
            for (int iter = 0; iter < _maxIterations; iter++)
            {
                for (int i = 0; i < m; i++)
                {
                    int rowI = i * p;
                    Array.Copy(fireflies, rowI, pos, 0, p);
                    double brightness = intensity[i];
                    bool moved = false;

                    for (int j = 0; j < m; j++)
                    {
                        if (j == i || !(intensity[j] > brightness))
                            continue;

                        int rowJ = j * p;
                        double sqDist = 0.0;
                        for (int k = 0; k < p; k++)
                        {
                            double diff = fireflies[rowJ + k] - pos[k];
                            sqDist += diff * diff;
                        }

                        double attr = _beta0 * Math.Exp(-_gamma * sqDist);
                        for (int k = 0; k < p; k++)
                        {
                            double u = random.NextDouble();
                            double next = pos[k] + (fireflies[rowJ + k] - pos[k]) * attr + (_alpha * u - halfAlpha);
                            pos[k] = next < 0.0 ? 0.0 : (next > 1.0 ? 1.0 : next);
                        }

                        brightness = EvaluateThresholdFitness(pos, 0, p, correlations, targetCount, 0.1);
                        if (brightness > bestFitness)
                        {
                            bestFitness = brightness;
                            Array.Copy(pos, best, p);
                        }
                        moved = true;
                    }

                    if (!moved)
                    {
                        for (int k = 0; k < p; k++)
                        {
                            double u = random.NextDouble();
                            double next = pos[k] + (_alpha * u - halfAlpha);
                            pos[k] = next < 0.0 ? 0.0 : (next > 1.0 ? 1.0 : next);
                        }

                        brightness = EvaluateThresholdFitness(pos, 0, p, correlations, targetCount, 0.1);
                        if (brightness > bestFitness)
                        {
                            bestFitness = brightness;
                            Array.Copy(pos, best, p);
                        }
                    }

                    Array.Copy(pos, 0, fireflies, rowI, p);
                    intensity[i] = brightness;
                }
            }

            var scoreVec = new Vector<T>(p);
            var scoreSpan = scoreVec.AsWritableSpan();
            if (typeof(T) == typeof(double))
            {
                ref double sRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(scoreSpan));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref sRef, j) = best[j];
            }
            else
            {
                ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(scoreSpan));
                for (int j = 0; j < p; j++)
                    Unsafe.Add(ref sRef, j) = (float)best[j];
            }
            _featureScores = scoreVec;

            int numToSelect = Math.Min(_nFeaturesToSelect, p);
            int[] order = new int[p];
            for (int j = 0; j < p; j++) order[j] = j;
            Array.Sort(order, (a, b) =>
            {
                int cmp = best[b].CompareTo(best[a]);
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
            ArrayPool<double>.Shared.Return(correlations);
            ArrayPool<double>.Shared.Return(fireflies);
            ArrayPool<double>.Shared.Return(intensity);
            ArrayPool<double>.Shared.Return(best);
            ArrayPool<double>.Shared.Return(pos);
        }
    }

    private static double EvaluateThresholdFitness(
        double[] row, int rowOff, int p, double[] correlations, int targetCount, double penalty)
    {
        int count = 0;
        double sum = 0.0;
        for (int j = 0; j < p; j++)
        {
            if (row[rowOff + j] > 0.5)
            {
                count++;
                sum += correlations[j];
            }
        }
        return count == 0 ? 0.0 : sum / count - Math.Abs(count - targetCount) * penalty;
    }

    private static void ComputeAbsTargetCorrelationsCpuFast(
        Matrix<T> data, Vector<T> target, int n, int p, double[] scores)
    {
        var dataSpan = data.AsSpan();
        var targetSpan = target.AsSpan();

        if (typeof(T) == typeof(double))
        {
            ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
            ref double tRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
            double yMean = 0.0;
            for (int r = 0; r < n; r++)
                yMean += Unsafe.Add(ref tRef, r);
            yMean /= n;
            double yVar = 0.0, yMaxAbs = 0.0;
            for (int r = 0; r < n; r++)
            {
                double dy = Unsafe.Add(ref tRef, r) - yMean;
                yVar += dy * dy;
                double ady = Math.Abs(dy);
                if (ady > yMaxAbs) yMaxAbs = ady;
            }

            if (!(yVar > 1e-10) || !(yMaxAbs > 0.0))
            {
                Array.Clear(scores, 0, p);
                return;
            }

            double syyScaled = 0.0;
            for (int r = 0; r < n; r++)
            {
                double ys = (Unsafe.Add(ref tRef, r) - yMean) / yMaxAbs;
                syyScaled += ys * ys;
            }
            double yNorm = Math.Sqrt(syyScaled);
            if (!(yNorm > 0.0))
            {
                Array.Clear(scores, 0, p);
                return;
            }

            for (int j = 0; j < p; j++)
            {
                double xMean = 0.0;
                for (int r = 0; r < n; r++)
                    xMean += Unsafe.Add(ref dRef, r * p + j);
                xMean /= n;

                double xVar = 0.0, xMaxAbs = 0.0;
                for (int r = 0; r < n; r++)
                {
                    double dx = Unsafe.Add(ref dRef, r * p + j) - xMean;
                    xVar += dx * dx;
                    double adx = Math.Abs(dx);
                    if (adx > xMaxAbs) xMaxAbs = adx;
                }

                if (!(xVar > 1e-10) || !(xMaxAbs > 0.0))
                {
                    scores[j] = 0.0;
                    continue;
                }

                double sxxScaled = 0.0, sxyScaled = 0.0;
                for (int r = 0; r < n; r++)
                {
                    double xs = (Unsafe.Add(ref dRef, r * p + j) - xMean) / xMaxAbs;
                    double ys = (Unsafe.Add(ref tRef, r) - yMean) / yMaxAbs;
                    sxxScaled += xs * xs;
                    sxyScaled += xs * ys;
                }

                double denom = Math.Sqrt(sxxScaled) * yNorm;
                scores[j] = denom > 0.0 ? Math.Abs(sxyScaled / denom) : 0.0;
            }
        }
        else
        {
            ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
            ref float tRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));
            double yMean = 0.0;
            for (int r = 0; r < n; r++)
                yMean += Unsafe.Add(ref tRef, r);
            yMean /= n;
            double yVar = 0.0, yMaxAbs = 0.0;
            for (int r = 0; r < n; r++)
            {
                double dy = Unsafe.Add(ref tRef, r) - yMean;
                yVar += dy * dy;
                double ady = Math.Abs(dy);
                if (ady > yMaxAbs) yMaxAbs = ady;
            }

            if (!(yVar > 1e-10) || !(yMaxAbs > 0.0))
            {
                Array.Clear(scores, 0, p);
                return;
            }

            double syyScaled = 0.0;
            for (int r = 0; r < n; r++)
            {
                double ys = (Unsafe.Add(ref tRef, r) - yMean) / yMaxAbs;
                syyScaled += ys * ys;
            }
            double yNorm = Math.Sqrt(syyScaled);
            if (!(yNorm > 0.0))
            {
                Array.Clear(scores, 0, p);
                return;
            }

            for (int j = 0; j < p; j++)
            {
                double xMean = 0.0;
                for (int r = 0; r < n; r++)
                    xMean += Unsafe.Add(ref dRef, r * p + j);
                xMean /= n;

                double xVar = 0.0, xMaxAbs = 0.0;
                for (int r = 0; r < n; r++)
                {
                    double dx = Unsafe.Add(ref dRef, r * p + j) - xMean;
                    xVar += dx * dx;
                    double adx = Math.Abs(dx);
                    if (adx > xMaxAbs) xMaxAbs = adx;
                }

                if (!(xVar > 1e-10) || !(xMaxAbs > 0.0))
                {
                    scores[j] = 0.0;
                    continue;
                }

                double sxxScaled = 0.0, sxyScaled = 0.0;
                for (int r = 0; r < n; r++)
                {
                    double xs = (Unsafe.Add(ref dRef, r * p + j) - xMean) / xMaxAbs;
                    double ys = (Unsafe.Add(ref tRef, r) - yMean) / yMaxAbs;
                    sxxScaled += xs * xs;
                    sxyScaled += xs * ys;
                }

                double denom = Math.Sqrt(sxxScaled) * yNorm;
                scores[j] = denom > 0.0 ? Math.Abs(sxyScaled / denom) : 0.0;
            }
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
        throw new NotSupportedException("FireflyAlgorithm does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("FireflyAlgorithm has not been fitted.");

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
