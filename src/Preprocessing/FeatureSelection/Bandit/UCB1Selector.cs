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
/// UCB1 (Upper Confidence Bound) based Feature Selection.
/// </summary>
/// <remarks>
/// <para>
/// Selects features using the UCB1 algorithm from multi-armed bandit theory,
/// balancing exploitation of known good features with exploration of uncertain ones.
/// </para>
/// <para><b>For Beginners:</b> UCB1 treats feature selection like a slot machine problem.
/// Each feature is an "arm" to pull. We want features that are good (high reward)
/// but also want to try less-tested features that might be better. UCB1 picks features
/// with high estimated value plus an uncertainty bonus. As we "pull" features more,
/// the uncertainty decreases, and we converge to truly good features.
/// </para>
/// </remarks>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class UCB1Selector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly int _nIterations;
    private readonly double _explorationWeight;
    private readonly int? _randomState;

    private double[]? _ucbScores;
    private double[]? _estimatedRewards;
    private int[]? _pullCounts;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public int NIterations => _nIterations;
    public double ExplorationWeight => _explorationWeight;
    public double[]? UCBScores => _ucbScores;
    public double[]? EstimatedRewards => _estimatedRewards;
    public int[]? PullCounts => _pullCounts;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public UCB1Selector(
        int nFeaturesToSelect = 10,
        int nIterations = 100,
        double explorationWeight = 2.0,
        int? randomState = null,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));
        if (nIterations < 1)
            throw new ArgumentException("Number of iterations must be at least 1.", nameof(nIterations));
        if (explorationWeight < 0)
            throw new ArgumentException("Exploration weight must be non-negative.", nameof(explorationWeight));

        _nFeaturesToSelect = nFeaturesToSelect;
        _nIterations = nIterations;
        _explorationWeight = explorationWeight;
        _randomState = randomState;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "UCB1Selector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)) && n > 0 && p > 0)
        {
            FitCpuFast(data, target, n, p);
            return;
        }

        var rand = _randomState.HasValue
            ? RandomHelper.CreateSeededRandom(_randomState.Value)
            : RandomHelper.CreateSecureRandom();

        if (p == 0)
        {
            _estimatedRewards = Array.Empty<double>();
            _pullCounts = Array.Empty<int>();
            _ucbScores = Array.Empty<double>();
            _selectedIndices = Array.Empty<int>();
            IsFitted = true;
            return;
        }

        // Initialize UCB1 state
        _estimatedRewards = new double[p];
        _pullCounts = new int[p];
        var totalRewards = new double[p];

        // Precompute feature-target correlations as potential rewards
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

        // UCB1 iterations
        int totalPulls = 0;

        // Initial round: pull each arm once
        for (int j = 0; j < p; j++)
        {
            // Simulate pulling arm j: get noisy reward based on correlation
            double noise = (rand.NextDouble() - 0.5) * 0.2;
            double reward = Math.Max(0, Math.Min(1, baseCorrelations[j] + noise));

            totalRewards[j] = reward;
            _pullCounts[j] = 1;
            _estimatedRewards[j] = reward;
            totalPulls++;
        }

        // UCB1 selection loop (run _nIterations additional iterations after initial p pulls)
        for (int iter = 0; iter < _nIterations; iter++)
        {
            // Compute UCB for each arm
            int bestArm = 0;
            double bestUCB = double.MinValue;

            for (int j = 0; j < p; j++)
            {
                double exploitation = _estimatedRewards[j];
                double exploration = Math.Sqrt(_explorationWeight * Math.Log(totalPulls + 1) / _pullCounts[j]);
                double ucb = exploitation + exploration;

                if (ucb > bestUCB)
                {
                    bestUCB = ucb;
                    bestArm = j;
                }
            }

            // Pull the best arm
            double noise = (rand.NextDouble() - 0.5) * 0.2;
            double reward = Math.Max(0, Math.Min(1, baseCorrelations[bestArm] + noise));

            totalRewards[bestArm] += reward;
            _pullCounts[bestArm]++;
            _estimatedRewards[bestArm] = totalRewards[bestArm] / _pullCounts[bestArm];
            totalPulls++;
        }

        // Compute final UCB scores
        _ucbScores = new double[p];
        for (int j = 0; j < p; j++)
        {
            double exploitation = _estimatedRewards[j];
            double exploration = Math.Sqrt(_explorationWeight * Math.Log(totalPulls + 1) / _pullCounts[j]);
            _ucbScores[j] = exploitation + exploration;
        }

        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        _selectedIndices = Enumerable.Range(0, p)
            .OrderByDescending(j => _estimatedRewards[j])
            .Take(numToSelect)
            .OrderBy(x => x)
            .ToArray();

        IsFitted = true;
    }

    private void FitCpuFast(Matrix<T> data, Vector<T> target, int n, int p)
    {
        bool isDouble = typeof(T) == typeof(double);
        var rand = _randomState.HasValue
            ? RandomHelper.CreateSeededRandom(_randomState.Value)
            : RandomHelper.CreateSecureRandom();

        var estRewards = new double[p];
        var pullCounts = new int[p];
        var ucbScores = new double[p];
        _estimatedRewards = estRewards;
        _pullCounts = pullCounts;
        _ucbScores = ucbScores;

        var yCentered = ArrayPool<double>.Shared.Rent(n);
        var baseCorrs = ArrayPool<double>.Shared.Rent(p);
        var totalRewards = ArrayPool<double>.Shared.Rent(p);
        var idxBuf = ArrayPool<int>.Shared.Rent(p);
        try
        {
            var dataSpan = data.AsSpan();
            var targetSpan = target.AsSpan();
            double invN = 1.0 / n;
            double targetVar = 0.0;

            if (isDouble)
            {
                ref double ySpan = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
                double yMean = 0.0;
                for (int i = 0; i < n; i++) yMean += Unsafe.Add(ref ySpan, i);
                yMean *= invN;
                for (int i = 0; i < n; i++)
                {
                    double dy = Unsafe.Add(ref ySpan, i) - yMean;
                    yCentered[i] = dy;
                    targetVar += dy * dy;
                }

                ref double dSpan = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                for (int j = 0; j < p; j++)
                {
                    double mean = 0.0;
                    for (int i = 0; i < n; i++) mean += Unsafe.Add(ref dSpan, i * p + j);
                    mean *= invN;
                    double cov = 0.0, varX = 0.0;
                    for (int i = 0; i < n; i++)
                    {
                        double dx = Unsafe.Add(ref dSpan, i * p + j) - mean;
                        cov += dx * yCentered[i];
                        varX += dx * dx;
                    }
                    double denom = Math.Sqrt(varX * targetVar);
                    baseCorrs[j] = denom > 1e-10 ? Math.Abs(cov / denom) : 0.0;
                }
            }
            else
            {
                ref float ySpan = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));
                double yMean = 0.0;
                for (int i = 0; i < n; i++) yMean += Unsafe.Add(ref ySpan, i);
                yMean *= invN;
                for (int i = 0; i < n; i++)
                {
                    double dy = Unsafe.Add(ref ySpan, i) - yMean;
                    yCentered[i] = dy;
                    targetVar += dy * dy;
                }

                ref float dSpan = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                for (int j = 0; j < p; j++)
                {
                    double mean = 0.0;
                    for (int i = 0; i < n; i++) mean += Unsafe.Add(ref dSpan, i * p + j);
                    mean *= invN;
                    double cov = 0.0, varX = 0.0;
                    for (int i = 0; i < n; i++)
                    {
                        double dx = Unsafe.Add(ref dSpan, i * p + j) - mean;
                        cov += dx * yCentered[i];
                        varX += dx * dx;
                    }
                    double denom = Math.Sqrt(varX * targetVar);
                    baseCorrs[j] = denom > 1e-10 ? Math.Abs(cov / denom) : 0.0;
                }
            }

            int totalPulls = 0;
            for (int j = 0; j < p; j++)
            {
                double noise = (rand.NextDouble() - 0.5) * 0.2;
                double reward = baseCorrs[j] + noise;
                if (reward < 0.0) reward = 0.0;
                else if (reward > 1.0) reward = 1.0;

                totalRewards[j] = reward;
                pullCounts[j] = 1;
                estRewards[j] = reward;
                totalPulls++;
            }

            for (int iter = 0; iter < _nIterations; iter++)
            {
                int bestArm = 0;
                double bestUcb = double.MinValue;
                double logTerm = _explorationWeight * Math.Log(totalPulls + 1);

                for (int j = 0; j < p; j++)
                {
                    double ucb = estRewards[j] + Math.Sqrt(logTerm / pullCounts[j]);
                    if (ucb > bestUcb)
                    {
                        bestUcb = ucb;
                        bestArm = j;
                    }
                }

                double noise = (rand.NextDouble() - 0.5) * 0.2;
                double reward = baseCorrs[bestArm] + noise;
                if (reward < 0.0) reward = 0.0;
                else if (reward > 1.0) reward = 1.0;

                totalRewards[bestArm] += reward;
                pullCounts[bestArm]++;
                estRewards[bestArm] = totalRewards[bestArm] / pullCounts[bestArm];
                totalPulls++;
            }

            double finalLogTerm = _explorationWeight * Math.Log(totalPulls + 1);
            for (int j = 0; j < p; j++)
                ucbScores[j] = estRewards[j] + Math.Sqrt(finalLogTerm / pullCounts[j]);

            int numToSelect = Math.Min(_nFeaturesToSelect, p);
            for (int j = 0; j < p; j++) idxBuf[j] = j;
            Array.Sort(idxBuf, 0, p, Comparer<int>.Create((a, b) =>
            {
                int cmp = estRewards[b].CompareTo(estRewards[a]);
                return cmp != 0 ? cmp : a.CompareTo(b);
            }));
            var selected = new int[numToSelect];
            Array.Copy(idxBuf, 0, selected, 0, numToSelect);
            Array.Sort(selected);
            _selectedIndices = selected;
            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(yCentered);
            ArrayPool<double>.Shared.Return(baseCorrs);
            ArrayPool<double>.Shared.Return(totalRewards);
            ArrayPool<int>.Shared.Return(idxBuf);
        }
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
            throw new InvalidOperationException("UCB1Selector has not been fitted.");

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int n = data.Rows;
            int p = data.Columns;
            int k = _selectedIndices.Length;
            foreach (int index in _selectedIndices)
            {
                if ((uint)index >= (uint)p)
                    throw new ArgumentOutOfRangeException(
                        nameof(data), "A selected column is outside the input matrix.");
            }
            var result = new Matrix<T>(n, k);
            var src = data.AsSpan();
            var dst = result.AsWritableSpan();
            for (int i = 0; i < n; i++)
            {
                int sRow = i * p;
                int dRow = i * k;
                for (int j = 0; j < k; j++)
                    dst[dRow + j] = src[sRow + _selectedIndices[j]];
            }
            return result;
        }

        return PreprocessingTensorOps.SelectColumns(data, _selectedIndices);
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("UCB1Selector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("UCB1Selector has not been fitted.");

        var mask = new bool[_nInputFeatures];
        foreach (int idx in _selectedIndices)
            mask[idx] = true;

        return mask;
    }

    /// <inheritdoc />
    public override string[] GetFeatureNamesOut(string[]? inputFeatureNames = null)
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("UCB1Selector has not been fitted.");

        if (inputFeatureNames is null)
            return _selectedIndices.Select(i => $"Feature{i}").ToArray();

        if (_selectedIndices.Any(i => i >= inputFeatureNames.Length))
            throw new ArgumentException(
                $"inputFeatureNames length ({inputFeatureNames.Length}) is less than the maximum selected index.",
                nameof(inputFeatureNames));

        return _selectedIndices.Select(i => inputFeatureNames[i]).ToArray();
    }
}
