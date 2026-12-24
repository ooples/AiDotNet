using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Helpers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Enums;
using AiDotNet.Attributes;

namespace AiDotNet.Preprocessing.FeatureSelection.CostSensitive;

/// <summary>
/// Cost-Sensitive Feature Selection considering feature acquisition costs.
/// </summary>
/// <remarks>
/// <para>
/// Cost-Sensitive Feature Selection balances the predictive value of features against
/// their acquisition costs. This is important in scenarios where collecting certain
/// features is expensive, time-consuming, or invasive.
/// </para>
/// <para><b>For Beginners:</b> Sometimes getting data for a feature costs money or time.
/// This selector picks features that give you the most predictive power for the least cost.
/// It's like shopping for ingredients - you want quality ingredients that don't break
/// your budget.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class CostSensitiveFS<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>, IFixedCountFeatureSelector<T>
{
    private readonly int _nFeaturesToSelect;
    private readonly double _costWeight;
    private Vector<T>? _featureCosts;

    private Vector<T>? _relevanceScores;
    private Vector<T>? _costBenefitScores;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    /// <inheritdoc />
    public int NFeaturesToSelect => _nFeaturesToSelect;
    public double CostWeight => _costWeight;
    public Vector<T>? FeatureCosts => _featureCosts;
    public Vector<T>? RelevanceScores => _relevanceScores;
    public Vector<T>? CostBenefitScores => _costBenefitScores;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public CostSensitiveFS(
        int nFeaturesToSelect = 10,
        double costWeight = 0.5,
        Vector<T>? featureCosts = null,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (nFeaturesToSelect < 1)
            throw new ArgumentException("Number of features must be at least 1.", nameof(nFeaturesToSelect));
        if (costWeight < 0 || costWeight > 1)
            throw new ArgumentException("Cost weight must be between 0 and 1.", nameof(costWeight));

        _nFeaturesToSelect = nFeaturesToSelect;
        _costWeight = costWeight;
        _featureCosts = featureCosts;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "CostSensitiveFS requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int p = data.Columns;

        if (TryFitDirectCpu(data, target, p))
        {
            IsFitted = true;
            return;
        }

        var engine = Engine;

        // Compute relevance scores (|correlation| with target)
        var relevance = engine.TensorAbs(PreprocessingTensorOps.TargetCorrelations(
            Tensor<T>.FromMatrix(data), Tensor<T>.FromVector(target)));
        _relevanceScores = relevance.ToVector();

        // Get or create feature costs
        var costs = _featureCosts ?? CreateUniformCosts(p);
        if (costs.Length != p)
            throw new ArgumentException("Feature costs length must match number of features.");
        _featureCosts = costs;

        // Normalize costs to [0, 1]
        var normalizedCosts = NormalizeCosts(Tensor<T>.FromVector(costs), p);

        // Compute cost-benefit scores
        // Higher relevance and lower cost = better score
        // Weighted combination: (1-w) * relevance - w * cost
        var costBenefit = engine.TensorSubtract(
            engine.TensorMultiplyScalar(relevance, NumOps.FromDouble(1 - _costWeight)),
            engine.TensorMultiplyScalar(normalizedCosts, NumOps.FromDouble(_costWeight)));
        _costBenefitScores = costBenefit.ToVector();

        // Select features with best cost-benefit scores
        int numToSelect = Math.Min(_nFeaturesToSelect, p);
        _selectedIndices = PreprocessingTensorOps.TopKIndicesSorted(costBenefit, numToSelect);

        IsFitted = true;
    }

    public void Fit(Matrix<T> data, Vector<T> target, Vector<T> featureCosts)
    {
        if (featureCosts.Length != data.Columns)
            throw new ArgumentException("Feature costs must match number of columns.");

        _featureCosts = featureCosts;
        Fit(data, target);
    }

    private Vector<T> CreateUniformCosts(int p)
    {
        return PreprocessingTensorOps.Filled(new[] { p }, NumOps.One).ToVector();
    }

    private Tensor<T> NormalizeCosts(Tensor<T> costs, int p)
    {
        // (cost - min) / range, or 0.5 everywhere when the range is not above 1e-10
        if (p == 0)
            return costs;

        var engine = Engine;
        T min = engine.TensorMinValue(costs);
        T range = NumOps.Subtract(engine.TensorMaxValue(costs), min);
        if (!NumOps.GreaterThan(range, PreprocessingTensorOps.Tolerance<T>(1e-10)))
            return PreprocessingTensorOps.Filled(new[] { p }, NumOps.FromDouble(0.5));

        return engine.TensorDivideScalar(engine.TensorSubtractScalar(costs, min), range);
    }

    private bool TryFitDirectCpu(Matrix<T> data, Vector<T> target, int p)
    {
        if (Engine.GetType() != typeof(CpuEngine) || GraphMode.IsActive || GradientTape<T>.Current is not null)
        {
            return false;
        }

        bool isDouble = typeof(T) == typeof(double);
        if (!isDouble && typeof(T) != typeof(float))
        {
            return false;
        }

        int n = data.Rows;
        if (n <= 0)
        {
            return false;
        }

        var costs = _featureCosts;
        if (costs is null)
        {
            costs = new Vector<T>(p);
            costs.AsWritableSpan().Fill(NumOps.One);
        }

        if (costs.Length != p)
        {
            throw new ArgumentException("Feature costs length must match number of features.");
        }

        _featureCosts = costs;

        var relVec = new Vector<T>(p);
        var cbVec = new Vector<T>(p);
        if (p == 0)
        {
            _relevanceScores = relVec;
            _costBenefitScores = cbVec;
            _selectedIndices = Array.Empty<int>();
            return true;
        }

        var relSpan = relVec.AsWritableSpan();
        var cbSpan = cbVec.AsWritableSpan();
        var dataSpan = data.AsSpan();
        var targetSpan = target.AsSpan();
        var costSpan = costs.AsSpan();

        double[] yc = ArrayPool<double>.Shared.Rent(n);
        double[] cbVals = ArrayPool<double>.Shared.Rent(p);
        int[] order = ArrayPool<int>.Shared.Rent(p);

        try
        {
            double invN = 1.0 / n;
            double syy = 0.0;
            double wRel = 1.0 - _costWeight;
            double wCost = _costWeight;

            if (isDouble)
            {
                ref double tRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(targetSpan));
                double ySum = 0.0;
                for (int i = 0; i < n; i++) ySum += Unsafe.Add(ref tRef, i);
                double yMean = ySum * invN;
                for (int i = 0; i < n; i++)
                {
                    double dy = Unsafe.Add(ref tRef, i) - yMean;
                    yc[i] = dy;
                    syy += dy * dy;
                }

                ref double cRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(costSpan));
                double minCost = Unsafe.Add(ref cRef, 0);
                double maxCost = minCost;
                for (int j = 1; j < p; j++)
                {
                    double cv = Unsafe.Add(ref cRef, j);
                    if (cv < minCost) minCost = cv;
                    if (cv > maxCost) maxCost = cv;
                }

                double costRange = maxCost - minCost;
                bool varyingCost = costRange > 1e-10;
                double sqrtSyy = syy > 1e-10 ? Math.Sqrt(syy) : 0.0;

                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                ref double rRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(relSpan));
                ref double cbRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(cbSpan));

                for (int j = 0; j < p; j++)
                {
                    double rel = 0.0;
                    if (syy > 1e-10)
                    {
                        double xSum = 0.0;
                        for (int i = 0; i < n; i++) xSum += Unsafe.Add(ref dRef, i * p + j);
                        double xMean = xSum * invN;
                        double sxx = 0.0;
                        double sxy = 0.0;
                        for (int i = 0; i < n; i++)
                        {
                            double dx = Unsafe.Add(ref dRef, i * p + j) - xMean;
                            sxx += dx * dx;
                            sxy += dx * yc[i];
                        }

                        if (sxx > 1e-10)
                        {
                            rel = Math.Abs(sxy / (Math.Sqrt(sxx) * sqrtSyy));
                        }
                    }

                    double normCost = varyingCost ? (Unsafe.Add(ref cRef, j) - minCost) / costRange : 0.5;
                    double cb = wRel * rel - wCost * normCost;
                    Unsafe.Add(ref rRef, j) = rel;
                    Unsafe.Add(ref cbRef, j) = cb;
                    cbVals[j] = cb;
                    order[j] = j;
                }
            }
            else
            {
                ref float tRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(targetSpan));
                double ySum = 0.0;
                for (int i = 0; i < n; i++) ySum += Unsafe.Add(ref tRef, i);
                double yMean = ySum * invN;
                for (int i = 0; i < n; i++)
                {
                    double dy = Unsafe.Add(ref tRef, i) - yMean;
                    yc[i] = dy;
                    syy += dy * dy;
                }

                ref float cRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(costSpan));
                float minCost = Unsafe.Add(ref cRef, 0);
                float maxCost = minCost;
                for (int j = 1; j < p; j++)
                {
                    float cv = Unsafe.Add(ref cRef, j);
                    if (cv < minCost) minCost = cv;
                    if (cv > maxCost) maxCost = cv;
                }

                float costRange = maxCost - minCost;
                bool varyingCost = costRange > 1e-10f;
                double sqrtSyy = syy > 1e-10 ? Math.Sqrt(syy) : 0.0;

                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                ref float rRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(relSpan));
                ref float cbRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(cbSpan));

                for (int j = 0; j < p; j++)
                {
                    double rel = 0.0;
                    if (syy > 1e-10)
                    {
                        double xSum = 0.0;
                        for (int i = 0; i < n; i++) xSum += Unsafe.Add(ref dRef, i * p + j);
                        double xMean = xSum * invN;
                        double sxx = 0.0;
                        double sxy = 0.0;
                        for (int i = 0; i < n; i++)
                        {
                            double dx = Unsafe.Add(ref dRef, i * p + j) - xMean;
                            sxx += dx * dx;
                            sxy += dx * yc[i];
                        }

                        if (sxx > 1e-10)
                        {
                            rel = Math.Abs(sxy / (Math.Sqrt(sxx) * sqrtSyy));
                        }
                    }

                    float normCost = varyingCost ? (Unsafe.Add(ref cRef, j) - minCost) / costRange : 0.5f;
                    float relF = (float)rel;
                    float cb = (float)(wRel * relF - wCost * normCost);
                    Unsafe.Add(ref rRef, j) = relF;
                    Unsafe.Add(ref cbRef, j) = cb;
                    cbVals[j] = cb;
                    order[j] = j;
                }
            }

            Array.Sort(order, 0, p, Comparer<int>.Create((a, b) =>
            {
                int cmp = cbVals[b].CompareTo(cbVals[a]);
                return cmp != 0 ? cmp : a.CompareTo(b);
            }));

            int numToSelect = Math.Min(_nFeaturesToSelect, p);
            var selected = new int[numToSelect];
            Array.Copy(order, 0, selected, 0, numToSelect);
            Array.Sort(selected);

            _relevanceScores = relVec;
            _costBenefitScores = cbVec;
            _selectedIndices = selected;
            return true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(yc);
            ArrayPool<double>.Shared.Return(cbVals);
            ArrayPool<int>.Shared.Return(order);
        }
    }

    public T GetTotalCost()
    {
        if (_selectedIndices is null || _featureCosts is null)
            return NumOps.Zero;

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            var span = _featureCosts.AsSpan();
            foreach (int index in _selectedIndices)
            {
                if ((uint)index >= (uint)span.Length)
                    throw new InvalidOperationException("Selected feature indices do not match the feature costs.");
            }
            double sum = 0.0;
            if (typeof(T) == typeof(double))
            {
                ref double cRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(span));
                for (int k = 0; k < _selectedIndices.Length; k++)
                {
                    sum += Unsafe.Add(ref cRef, _selectedIndices[k]);
                }
            }
            else
            {
                ref float cRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(span));
                for (int k = 0; k < _selectedIndices.Length; k++)
                {
                    sum += Unsafe.Add(ref cRef, _selectedIndices[k]);
                }
            }

            return NumOps.FromDouble(sum);
        }

        return Engine.TensorSum(Tensor<T>.FromVector(PreprocessingTensorOps.SelectElements(_featureCosts, _selectedIndices)));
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
            throw new InvalidOperationException("CostSensitiveFS has not been fitted.");

        foreach (int column in _selectedIndices)
        {
            if ((uint)column >= (uint)data.Columns)
                throw new ArgumentOutOfRangeException(nameof(data), $"Selected feature index {column} is outside the input columns [0, {data.Columns}).");
        }

        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int rows = data.Rows;
            int srcCols = data.Columns;
            int dstCols = _selectedIndices.Length;
            var result = new Matrix<T>(rows, dstCols);
            var srcSpan = data.AsSpan();
            var dstSpan = result.AsWritableSpan();

            if (typeof(T) == typeof(double))
            {
                ref double srcRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(srcSpan));
                ref double dstRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dstSpan));
                for (int i = 0; i < rows; i++)
                {
                    int srcRow = i * srcCols;
                    int dstRow = i * dstCols;
                    for (int k = 0; k < dstCols; k++)
                    {
                        Unsafe.Add(ref dstRef, dstRow + k) = Unsafe.Add(ref srcRef, srcRow + _selectedIndices[k]);
                    }
                }
            }
            else
            {
                ref float srcRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(srcSpan));
                ref float dstRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dstSpan));
                for (int i = 0; i < rows; i++)
                {
                    int srcRow = i * srcCols;
                    int dstRow = i * dstCols;
                    for (int k = 0; k < dstCols; k++)
                    {
                        Unsafe.Add(ref dstRef, dstRow + k) = Unsafe.Add(ref srcRef, srcRow + _selectedIndices[k]);
                    }
                }
            }

            return result;
        }

        return PreprocessingTensorOps.SelectColumns(data, _selectedIndices);
    }

    /// <inheritdoc />
    protected override Matrix<T> InverseTransformCore(Matrix<T> data)
    {
        throw new NotSupportedException("CostSensitiveFS does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("CostSensitiveFS has not been fitted.");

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
