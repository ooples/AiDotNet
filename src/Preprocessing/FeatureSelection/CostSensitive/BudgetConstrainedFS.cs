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
/// Budget-Constrained Feature Selection with a maximum cost budget.
/// </summary>
/// <remarks>
/// <para>
/// Budget-Constrained Feature Selection selects the most informative features
/// while staying within a specified cost budget. It uses a greedy approach
/// to maximize value per unit cost.
/// </para>
/// <para><b>For Beginners:</b> Imagine you have $100 to spend on data collection.
/// This selector picks the most valuable features you can afford within your budget.
/// It's like a knapsack problem - get the most value without exceeding your limit.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class BudgetConstrainedFS<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>
{
    private readonly double _budget;
    private readonly Vector<T>? _featureCosts;

    private Vector<T>? _relevanceScores;
    private Vector<T>? _valuePerCost;
    private int[]? _selectedIndices;
    private int _nInputFeatures;
    private T _usedBudget;

    public double Budget => _budget;
    public Vector<T>? FeatureCosts => _featureCosts;
    public Vector<T>? RelevanceScores => _relevanceScores;
    public Vector<T>? ValuePerCost => _valuePerCost;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    public T UsedBudget => _usedBudget;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public BudgetConstrainedFS(
        double budget = 100.0,
        Vector<T>? featureCosts = null,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (budget <= 0)
            throw new ArgumentException("Budget must be positive.", nameof(budget));

        _budget = budget;
        _featureCosts = featureCosts;
        _usedBudget = NumOps.Zero;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "BudgetConstrainedFS requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int p = data.Columns;

        // Get or create feature costs
        var costs = _featureCosts ?? CreateUnitCosts(p);
        if (costs.Length != p)
            throw new ArgumentException("Feature costs length must match number of features.");

        FitWithCosts(data, target, costs);
    }

    public void Fit(Matrix<T> data, Vector<T> target, Vector<T> featureCosts)
    {
        if (featureCosts.Length != data.Columns)
            throw new ArgumentException("Feature costs must match number of columns.");

        _nInputFeatures = data.Columns;
        FitWithCosts(data, target, featureCosts);
    }

    private void FitWithCosts(Matrix<T> data, Vector<T> target, Vector<T> costs)
    {
        if (target.Length != data.Rows)
            throw new ArgumentException("Target length must match rows in data.", nameof(target));

        if (TryFitDirectCpu(data, target, costs))
        {
            IsFitted = true;
            return;
        }

        var engine = Engine;
        int p = data.Columns;

        // Compute relevance scores (|correlation| with target)
        var relevance = engine.TensorAbs(PreprocessingTensorOps.TargetCorrelations(
            Tensor<T>.FromMatrix(data), Tensor<T>.FromVector(target)));
        _relevanceScores = relevance.ToVector();

        // Compute value per cost (a (near-)free feature gets 1000x its relevance)
        var costTensor = Tensor<T>.FromVector(costs);
        var valuePerCost = engine.TensorWhere(engine.TensorGreaterThan(costTensor, PreprocessingTensorOps.Tolerance<T>(1e-10)),
            engine.TensorDivide(relevance, costTensor), engine.TensorMultiplyScalar(relevance, NumOps.FromDouble(1000)));
        _valuePerCost = valuePerCost.ToVector();

        // Greedy selection within budget, by value per cost: every prefix of the remaining features whose
        // running total stays within budget is taken at once, the first feature that does not fit is skipped
        var order = PreprocessingTensorOps.StableOrder(valuePerCost, descending: true);
        var sortedCosts = p == 0
            ? new Tensor<T>(new[] { 0 })
            : engine.TensorIndexSelect(costTensor, new Tensor<int>(order, new[] { p }), 0);
        var selected = new List<int>();
        T budget = NumOps.FromDouble(_budget);
        var used = new Tensor<T>(new[] { 1 });
        int start = 0;
        while (start < p)
        {
            int remaining = p - start;
            var rest = engine.TensorSlice(sortedCosts, new[] { start }, new[] { remaining });
            var running = engine.TensorSlice(
                engine.TensorCumSum(engine.TensorConcatenate(new[] { used, rest }, 0), 0), new[] { 1 }, new[] { remaining });
            var over = PreprocessingTensorOps.MaskPositions(PreprocessingTensorOps.Not(
                engine.TensorLessEqual(running, PreprocessingTensorOps.Filled(new[] { remaining }, budget))));
            int fit = over.Length == 0 ? remaining : over[0];
            selected.AddRange(order.Skip(start).Take(fit));
            if (fit > 0)
                used = engine.TensorSlice(running, new[] { fit - 1 }, new[] { 1 });
            start += fit + 1;
        }

        _usedBudget = engine.TensorSum(used);
        _selectedIndices = selected.OrderBy(x => x).ToArray();

        IsFitted = true;
    }

    private Vector<T> CreateUnitCosts(int p)
    {
        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null &&
            (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            var v = new Vector<T>(p);
            v.AsWritableSpan().Fill(NumOps.One);
            return v;
        }

        return PreprocessingTensorOps.Filled(new[] { p }, NumOps.One).ToVector();
    }

    private bool TryFitDirectCpu(Matrix<T> data, Vector<T> target, Vector<T> costs)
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
        int p = data.Columns;
        if (n <= 0)
        {
            return false;
        }

        var relVec = new Vector<T>(p);
        var vpcVec = new Vector<T>(p);
        if (p == 0)
        {
            _relevanceScores = relVec;
            _valuePerCost = vpcVec;
            _usedBudget = NumOps.Zero;
            _selectedIndices = Array.Empty<int>();
            return true;
        }

        var relSpan = relVec.AsWritableSpan();
        var vpcSpan = vpcVec.AsWritableSpan();
        var dataSpan = data.AsSpan();
        var targetSpan = target.AsSpan();
        var costSpan = costs.AsSpan();

        double[] yc = ArrayPool<double>.Shared.Rent(n);
        double[] vpcVals = ArrayPool<double>.Shared.Rent(p);
        double[] costVals = ArrayPool<double>.Shared.Rent(p);
        int[] order = ArrayPool<int>.Shared.Rent(p);
        int[] selBuf = ArrayPool<int>.Shared.Rent(p);

        try
        {
            double invN = 1.0 / n;
            double syy = 0.0;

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

                double sqrtSyy = syy > 1e-10 ? Math.Sqrt(syy) : 0.0;
                ref double dRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(dataSpan));
                ref double cRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(costSpan));
                ref double rRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(relSpan));
                ref double vRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(vpcSpan));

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

                    double c = Unsafe.Add(ref cRef, j);
                    double vpc = c > 1e-10 ? rel / c : rel * 1000.0;
                    Unsafe.Add(ref rRef, j) = rel;
                    Unsafe.Add(ref vRef, j) = vpc;
                    vpcVals[j] = vpc;
                    costVals[j] = c;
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

                double sqrtSyy = syy > 1e-10 ? Math.Sqrt(syy) : 0.0;
                ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dataSpan));
                ref float cRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(costSpan));
                ref float rRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(relSpan));
                ref float vRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(vpcSpan));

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

                    float c = Unsafe.Add(ref cRef, j);
                    float relF = (float)rel;
                    float vpc = c > 1e-10f ? relF / c : relF * 1000f;
                    Unsafe.Add(ref rRef, j) = relF;
                    Unsafe.Add(ref vRef, j) = vpc;
                    vpcVals[j] = vpc;
                    costVals[j] = c;
                    order[j] = j;
                }
            }

            Array.Sort(order, 0, p, Comparer<int>.Create((a, b) =>
            {
                int cmp = vpcVals[b].CompareTo(vpcVals[a]);
                return cmp != 0 ? cmp : a.CompareTo(b);
            }));

            double used = 0.0;
            int selCount = 0;
            if (isDouble)
            {
                double budget = _budget;
                for (int k = 0; k < p; k++)
                {
                    int j = order[k];
                    double next = used + costVals[j];
                    if (next <= budget)
                    {
                        used = next;
                        selBuf[selCount++] = j;
                    }
                }
            }
            else
            {
                float usedF = 0f;
                float budgetF = (float)_budget;
                for (int k = 0; k < p; k++)
                {
                    int j = order[k];
                    float nextF = usedF + (float)costVals[j];
                    if (nextF <= budgetF)
                    {
                        usedF = nextF;
                        selBuf[selCount++] = j;
                    }
                }
                used = usedF;
            }

            var selected = new int[selCount];
            Array.Copy(selBuf, 0, selected, 0, selCount);
            Array.Sort(selected);

            _relevanceScores = relVec;
            _valuePerCost = vpcVec;
            _usedBudget = NumOps.FromDouble(used);
            _selectedIndices = selected;
            return true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(yc);
            ArrayPool<double>.Shared.Return(vpcVals);
            ArrayPool<double>.Shared.Return(costVals);
            ArrayPool<int>.Shared.Return(order);
            ArrayPool<int>.Shared.Return(selBuf);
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
            throw new InvalidOperationException("BudgetConstrainedFS has not been fitted.");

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
        throw new NotSupportedException("BudgetConstrainedFS does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("BudgetConstrainedFS has not been fitted.");

        var mask = new bool[_nInputFeatures];
        foreach (int idx in _selectedIndices)
            mask[idx] = true;

        return mask;
    }

    public T GetRemainingBudget()
    {
        return NumOps.Subtract(NumOps.FromDouble(_budget), _usedBudget);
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
