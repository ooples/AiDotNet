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

namespace AiDotNet.Preprocessing.FeatureSelection.Causal;

/// <summary>
/// PC Algorithm-based Feature Selection for causal discovery.
/// </summary>
/// <remarks>
/// <para>
/// Uses the PC (Peter-Clark) algorithm to learn a causal graph structure
/// from data, then selects features that are directly connected to the
/// target variable in the causal graph.
/// </para>
/// <para><b>For Beginners:</b> The PC algorithm tries to figure out what
/// causes what by testing if variables become independent when controlling
/// for other variables. Features that are directly connected to the target
/// in this causal web are the most important for understanding and prediction.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ComponentType(ComponentType.FeatureSelector)]
[PipelineStage(PipelineStage.Preprocessing)]
public class PCAlgorithmSelector<T> : TransformerBase<T, Matrix<T>, Matrix<T>>, ISupervisedFeatureSelector<T>
{
    private readonly int _maxFeatures;
    private readonly double _alpha;
    private readonly int _maxConditioningSetSize;

    private bool[,]? _adjacencyMatrix;
    private double[]? _connectionStrengths;
    private int[]? _selectedIndices;
    private int _nInputFeatures;

    public int MaxFeatures => _maxFeatures;
    public double Alpha => _alpha;
    public bool[,]? AdjacencyMatrix => _adjacencyMatrix;
    public double[]? ConnectionStrengths => _connectionStrengths;
    /// <inheritdoc />
    public int[]? SelectedIndices => _selectedIndices;
    /// <inheritdoc />
    public override bool SupportsInverseTransform => false;

    public PCAlgorithmSelector(
        int maxFeatures = 20,
        double alpha = 0.05,
        int maxConditioningSetSize = 3,
        int[]? columnIndices = null)
        : base(columnIndices)
    {
        if (maxFeatures < 1)
            throw new ArgumentException("Max features must be at least 1.", nameof(maxFeatures));
        if (alpha <= 0 || alpha >= 1)
            throw new ArgumentException("Alpha must be between 0 and 1.", nameof(alpha));

        _maxFeatures = maxFeatures;
        _alpha = alpha;
        _maxConditioningSetSize = maxConditioningSetSize;
    }

    /// <inheritdoc />
    protected override void FitCore(Matrix<T> data)
    {
        throw new InvalidOperationException(
            "PCAlgorithmSelector requires target values. Use Fit(Matrix<T> data, Vector<T> target) instead.");
    }

    /// <inheritdoc />
    public void Fit(Matrix<T> data, Vector<T> target)
    {
        if (data.Rows != target.Length)
            throw new ArgumentException("Target length must match rows in data.");

        _nInputFeatures = data.Columns;
        int n = data.Rows;
        int p = data.Columns;

        if (Engine.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            FitCpuFast(data, target, n, p);
            return;
        }

        int targetIdx = p;
        int totalVars = p + 1;

        // Initialize complete graph
        _adjacencyMatrix = new bool[totalVars, totalVars];
        for (int i = 0; i < totalVars; i++)
            for (int j = 0; j < totalVars; j++)
                _adjacencyMatrix[i, j] = (i != j);

        if (n == 0 || p == 0)
        {
            _connectionStrengths = new double[p];
            int emptySelect = Math.Min(_maxFeatures, p);
            _selectedIndices = Enumerable.Range(0, emptySelect).ToArray();
            IsFitted = true;
            return;
        }

        // Convert to arrays (include target as last column)
        double[] xFlat = ConversionsHelper.ToDoubles<T>(data.AsSpan());
        double[] yFlat = ConversionsHelper.ToDoubles<T>(target.AsSpan());
        var X = new double[n, p + 1];
        for (int i = 0; i < n; i++)
        {
            int rowOff = i * p;
            for (int j = 0; j < p; j++)
                X[i, j] = xFlat[rowOff + j];
            X[i, p] = yFlat[i]; // Target is index p
        }

        // PC algorithm: test conditional independence
        for (int condSize = 0; condSize <= _maxConditioningSetSize; condSize++)
        {
            for (int i = 0; i < totalVars; i++)
            {
                for (int j = i + 1; j < totalVars; j++)
                {
                    if (!_adjacencyMatrix[i, j]) continue;

                    // Get neighbors for conditioning
                    var neighbors = GetNeighbors(i, j, totalVars);
                    if (neighbors.Count < condSize) continue;

                    // Test all conditioning sets of size condSize
                    foreach (var condSet in GetCombinations(neighbors, condSize))
                    {
                        if (TestConditionalIndependence(X, n, i, j, condSet.ToList()))
                        {
                            _adjacencyMatrix[i, j] = false;
                            _adjacencyMatrix[j, i] = false;
                            break;
                        }
                    }
                }
            }
        }

        // Compute connection strengths to target
        _connectionStrengths = new double[p];
        for (int j = 0; j < p; j++)
        {
            if (_adjacencyMatrix[j, targetIdx])
            {
                // Direct connection - use partial correlation strength
                _connectionStrengths[j] = ComputePartialCorrelation(X, n, j, targetIdx, new List<int>());
            }
            else
            {
                // Indirect connection - lower score
                _connectionStrengths[j] = 0.1 * ComputePartialCorrelation(X, n, j, targetIdx, new List<int>());
            }
        }

        // Select features connected to target
        int numToSelect = Math.Min(_maxFeatures, p);
        _selectedIndices = Enumerable.Range(0, p)
            .OrderByDescending(j => Math.Abs(_connectionStrengths[j]))
            .Take(numToSelect)
            .OrderBy(x => x)
            .ToArray();

        IsFitted = true;
    }

    private List<int> GetNeighbors(int i, int j, int totalVars)
    {
        if (_adjacencyMatrix is null)
            return new List<int>();

        var neighbors = new List<int>();
        for (int k = 0; k < totalVars; k++)
        {
            if (k != i && k != j && (_adjacencyMatrix[i, k] || _adjacencyMatrix[j, k]))
                neighbors.Add(k);
        }
        return neighbors;
    }

    private IEnumerable<IEnumerable<int>> GetCombinations(List<int> items, int size)
    {
        if (size == 0)
        {
            yield return Enumerable.Empty<int>();
            yield break;
        }

        for (int i = 0; i <= items.Count - size; i++)
        {
            foreach (var combination in GetCombinations(items.Skip(i + 1).ToList(), size - 1))
            {
                yield return new[] { items[i] }.Concat(combination);
            }
        }
    }

    private bool TestConditionalIndependence(double[,] X, int n, int i, int j, List<int> condSet)
    {
        int dof = n - condSet.Count - 3;
        if (dof <= 0)
            return false; // Insufficient samples; keep the edge

        double partialCorr = ComputePartialCorrelation(X, n, i, j, condSet);
        // Clamp to avoid log(0) or log(negative)
        double clampedCorr = Math.Max(-0.999999, Math.Min(partialCorr, 0.999999));
        double z = Math.Sqrt(dof) * 0.5 * Math.Log((1 + clampedCorr) / (1 - clampedCorr));
        double pValue = StatisticalSpecialFunctions.NormalTwoSidedPValue(z);
        return pValue > _alpha;
    }

    private double ComputePartialCorrelation(double[,] X, int n, int i, int j, List<int> condSet)
    {
        if (condSet.Count == 0)
            return ComputeCorrelation(X, n, i, j);

        // Compute residuals after regressing out conditioning variables
        var residI = ComputeResiduals(X, n, i, condSet);
        var residJ = ComputeResiduals(X, n, j, condSet);

        // Compute correlation of residuals
        double meanI = residI.Average();
        double meanJ = residJ.Average();
        double sum = 0, sumSqI = 0, sumSqJ = 0;

        for (int k = 0; k < n; k++)
        {
            double diffI = residI[k] - meanI;
            double diffJ = residJ[k] - meanJ;
            sum += diffI * diffJ;
            sumSqI += diffI * diffI;
            sumSqJ += diffJ * diffJ;
        }

        double denom = Math.Sqrt(sumSqI * sumSqJ) + 1e-10;
        return sum / denom;
    }

    private double ComputeCorrelation(double[,] X, int n, int i, int j)
    {
        double meanI = 0, meanJ = 0;
        for (int k = 0; k < n; k++)
        {
            meanI += X[k, i];
            meanJ += X[k, j];
        }
        meanI /= n;
        meanJ /= n;

        double sum = 0, sumSqI = 0, sumSqJ = 0;
        for (int k = 0; k < n; k++)
        {
            double diffI = X[k, i] - meanI;
            double diffJ = X[k, j] - meanJ;
            sum += diffI * diffJ;
            sumSqI += diffI * diffI;
            sumSqJ += diffJ * diffJ;
        }

        double denom = Math.Sqrt(sumSqI * sumSqJ) + 1e-10;
        return sum / denom;
    }

    private double[] ComputeResiduals(double[,] X, int n, int target, List<int> predictors)
    {
        var residuals = new double[n];
        for (int i = 0; i < n; i++)
            residuals[i] = X[i, target];

        if (predictors.Count == 0)
            return residuals;

        // Multivariate OLS: build design matrix with intercept
        int p = predictors.Count;
        var Z = new double[n, p + 1]; // +1 for intercept
        for (int i = 0; i < n; i++)
        {
            Z[i, 0] = 1.0; // intercept term
            for (int j = 0; j < p; j++)
                Z[i, j + 1] = X[i, predictors[j]];
        }

        // Solve normal equations (Z'Z)β = Z'y using Gaussian elimination
        var beta = SolveOLS(Z, residuals, n, p + 1);

        for (int i = 0; i < n; i++)
        {
            double predicted = beta[0];
            for (int j = 0; j < p; j++)
                predicted += beta[j + 1] * X[i, predictors[j]];
            residuals[i] -= predicted;
        }

        return residuals;
    }

    private double[] SolveOLS(double[,] Z, double[] y, int n, int p)
    {
        // Compute Z'Z and Z'y
        var ZtZ = new double[p, p];
        var Zty = new double[p];

        for (int i = 0; i < p; i++)
        {
            for (int j = 0; j < p; j++)
            {
                double sum = 0;
                for (int k = 0; k < n; k++)
                    sum += Z[k, i] * Z[k, j];
                ZtZ[i, j] = sum;
            }
            double sumY = 0;
            for (int k = 0; k < n; k++)
                sumY += Z[k, i] * y[k];
            Zty[i] = sumY;
        }

        // Gaussian elimination with partial pivoting
        var aug = new double[p, p + 1];
        for (int i = 0; i < p; i++)
        {
            for (int j = 0; j < p; j++)
                aug[i, j] = ZtZ[i, j];
            aug[i, p] = Zty[i];
        }

        // Forward elimination
        for (int k = 0; k < p; k++)
        {
            // Partial pivoting
            int maxRow = k;
            for (int i = k + 1; i < p; i++)
                if (Math.Abs(aug[i, k]) > Math.Abs(aug[maxRow, k]))
                    maxRow = i;

            for (int j = 0; j <= p; j++)
            {
                double temp = aug[k, j];
                aug[k, j] = aug[maxRow, j];
                aug[maxRow, j] = temp;
            }

            if (Math.Abs(aug[k, k]) < 1e-10)
                continue; // Singular matrix

            for (int i = k + 1; i < p; i++)
            {
                double factor = aug[i, k] / aug[k, k];
                for (int j = k; j <= p; j++)
                    aug[i, j] -= factor * aug[k, j];
            }
        }

        // Back substitution
        var beta = new double[p];
        for (int i = p - 1; i >= 0; i--)
        {
            beta[i] = aug[i, p];
            for (int j = i + 1; j < p; j++)
                beta[i] -= aug[i, j] * beta[j];
            if (Math.Abs(aug[i, i]) > 1e-10)
                beta[i] /= aug[i, i];
        }

        return beta;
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
            throw new InvalidOperationException("PCAlgorithmSelector has not been fitted.");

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
        int totalVars = p + 1;
        int targetIdx = p;
        var adj = new bool[totalVars, totalVars];
        for (int i = 0; i < totalVars; i++)
            for (int j = 0; j < totalVars; j++)
                adj[i, j] = (i != j);

        bool isDouble = typeof(T) == typeof(double);
        // Column-major flat array [totalVars, n] + precomputed column sums & Gram matrix G[a, b] = sum_k X[a, k] * X[b, k]
        double[] cols = ArrayPool<double>.Shared.Rent(Math.Max(1, totalVars * n));
        double[] centeredCols = ArrayPool<double>.Shared.Rent(Math.Max(1, totalVars * n));
        double[] colSums = ArrayPool<double>.Shared.Rent(totalVars);
        double[] colVars = ArrayPool<double>.Shared.Rent(totalVars);
        double[] gram = ArrayPool<double>.Shared.Rent(totalVars * totalVars);
        double[] corrMat = ArrayPool<double>.Shared.Rent(totalVars * totalVars);
        int[] nbrBuf = ArrayPool<int>.Shared.Rent(totalVars);
        int maxM = _maxConditioningSetSize + 1;
        int[] combPos = ArrayPool<int>.Shared.Rent(Math.Max(1, _maxConditioningSetSize));
        int[] condSet = ArrayPool<int>.Shared.Rent(Math.Max(1, _maxConditioningSetSize));
        double[] aug = ArrayPool<double>.Shared.Rent(maxM * (maxM + 1));
        double[] betaI = ArrayPool<double>.Shared.Rent(maxM);
        double[] betaJ = ArrayPool<double>.Shared.Rent(maxM);
        double[] residI = ArrayPool<double>.Shared.Rent(Math.Max(1, n));
        double[] residJ = ArrayPool<double>.Shared.Rent(Math.Max(1, n));
        int[] order = ArrayPool<int>.Shared.Rent(Math.Max(1, p));
        try
        {
            if (isDouble)
            {
                ReadOnlySpan<double> xSpan = Unsafe.As<Matrix<double>>(data).AsSpan();
                ReadOnlySpan<double> ySpan = Unsafe.As<Vector<double>>(target).AsSpan();
                ref double xRef = ref MemoryMarshal.GetReference(xSpan);
                for (int j = 0; j < p; j++)
                {
                    int off = j * n;
                    double s = 0.0;
                    for (int i = 0; i < n; i++)
                    {
                        double v = Unsafe.Add(ref xRef, i * p + j);
                        cols[off + i] = v;
                        s += v;
                    }
                    colSums[j] = s;
                }
                int yOff = p * n;
                double ys = 0.0;
                for (int i = 0; i < n; i++)
                {
                    double v = ySpan[i];
                    cols[yOff + i] = v;
                    ys += v;
                }
                colSums[p] = ys;
            }
            else
            {
                ReadOnlySpan<float> xSpan = Unsafe.As<Matrix<float>>(data).AsSpan();
                ReadOnlySpan<float> ySpan = Unsafe.As<Vector<float>>(target).AsSpan();
                ref float xRef = ref MemoryMarshal.GetReference(xSpan);
                for (int j = 0; j < p; j++)
                {
                    int off = j * n;
                    double s = 0.0;
                    for (int i = 0; i < n; i++)
                    {
                        double v = Unsafe.Add(ref xRef, i * p + j);
                        cols[off + i] = v;
                        s += v;
                    }
                    colSums[j] = s;
                }
                int yOff = p * n;
                double ys = 0.0;
                for (int i = 0; i < n; i++)
                {
                    double v = ySpan[i];
                    cols[yOff + i] = v;
                    ys += v;
                }
                colSums[p] = ys;
            }

            // Precompute Gram matrix G[a, b] and pairwise correlations corrMat[a, b]
            double invN = n > 0 ? 1.0 / n : 0.0;
            for (int a = 0; a < totalVars; a++)
            {
                int offA = a * n;
                for (int b = a; b < totalVars; b++)
                {
                    int offB = b * n;
                    double dot = 0.0;
                    for (int k = 0; k < n; k++)
                        dot += cols[offA + k] * cols[offB + k];
                    gram[a * totalVars + b] = dot;
                    gram[b * totalVars + a] = dot;
                }
            }

            for (int a = 0; a < totalVars; a++)
            {
                int offA = a * n;
                double meanA = colSums[a] * invN;
                double varA = 0.0;
                for (int k = 0; k < n; k++)
                {
                    double d = cols[offA + k] - meanA;
                    centeredCols[offA + k] = d;
                    varA += d * d;
                }
                colVars[a] = varA;
            }

            for (int a = 0; a < totalVars; a++)
            {
                int offA = a * n;
                double sqrtVarA = Math.Sqrt(colVars[a]);
                corrMat[a * totalVars + a] = 1.0;
                for (int b = a + 1; b < totalVars; b++)
                {
                    int offB = b * n;
                    double cov = 0.0;
                    for (int k = 0; k < n; k++)
                        cov += centeredCols[offA + k] * centeredCols[offB + k];
                    double r = cov / (sqrtVarA * Math.Sqrt(colVars[b]) + 1e-10);
                    corrMat[a * totalVars + b] = r;
                    corrMat[b * totalVars + a] = r;
                }
            }

            // PC algorithm: test conditional independence
            for (int condSize = 0; condSize <= _maxConditioningSetSize; condSize++)
            {
                int dof = n - condSize - 3;
                if (dof <= 0) break;
                double sqrtDofHalf = Math.Sqrt(dof) * 0.5;

                for (int i = 0; i < totalVars; i++)
                {
                    for (int j = i + 1; j < totalVars; j++)
                    {
                        if (!adj[i, j]) continue;

                        if (condSize == 0)
                        {
                            double r = corrMat[i * totalVars + j];
                            double clamped = r < -0.999999 ? -0.999999 : (r > 0.999999 ? 0.999999 : r);
                            double z = sqrtDofHalf * Math.Log((1.0 + clamped) / (1.0 - clamped));
                            double pVal = StatisticalSpecialFunctions.NormalTwoSidedPValue(z);
                            if (pVal > _alpha)
                            {
                                adj[i, j] = false;
                                adj[j, i] = false;
                            }
                            continue;
                        }

                        int nbrCount = 0;
                        for (int k = 0; k < totalVars; k++)
                        {
                            if (k != i && k != j && (adj[i, k] || adj[j, k]))
                                nbrBuf[nbrCount++] = k;
                        }
                        if (nbrCount < condSize) continue;

                        for (int c = 0; c < condSize; c++) combPos[c] = c;
                        while (true)
                        {
                            for (int c = 0; c < condSize; c++) condSet[c] = nbrBuf[combPos[c]];

                            double pCorr = ComputePartialCorrelationFast(
                                cols, colSums, gram, totalVars, n, i, j, condSet, condSize,
                                aug, betaI, betaJ, residI, residJ);
                            double clamped = pCorr < -0.999999 ? -0.999999 : (pCorr > 0.999999 ? 0.999999 : pCorr);
                            double z = sqrtDofHalf * Math.Log((1.0 + clamped) / (1.0 - clamped));
                            double pVal = StatisticalSpecialFunctions.NormalTwoSidedPValue(z);
                            if (pVal > _alpha)
                            {
                                adj[i, j] = false;
                                adj[j, i] = false;
                                break;
                            }

                            // Advance combination lexicographically
                            int pos = condSize - 1;
                            while (pos >= 0 && combPos[pos] == nbrCount - condSize + pos)
                                pos--;
                            if (pos < 0) break;
                            combPos[pos]++;
                            for (int c = pos + 1; c < condSize; c++)
                                combPos[c] = combPos[c - 1] + 1;
                        }
                    }
                }
            }

            var strengths = new double[p];
            for (int j = 0; j < p; j++)
            {
                order[j] = j;
                double r = corrMat[j * totalVars + targetIdx];
                strengths[j] = adj[j, targetIdx] ? r : 0.1 * r;
            }

            Array.Sort(order, 0, p, Comparer<int>.Create((i1, i2) =>
            {
                int cmp = Math.Abs(strengths[i2]).CompareTo(Math.Abs(strengths[i1]));
                return cmp != 0 ? cmp : i1.CompareTo(i2);
            }));

            int numToSelect = Math.Min(_maxFeatures, p);
            var selected = new int[numToSelect];
            for (int k = 0; k < numToSelect; k++) selected[k] = order[k];
            Array.Sort(selected);

            _adjacencyMatrix = adj;
            _connectionStrengths = strengths;
            _selectedIndices = selected;
            IsFitted = true;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(cols);
            ArrayPool<double>.Shared.Return(centeredCols);
            ArrayPool<double>.Shared.Return(colSums);
            ArrayPool<double>.Shared.Return(colVars);
            ArrayPool<double>.Shared.Return(gram);
            ArrayPool<double>.Shared.Return(corrMat);
            ArrayPool<int>.Shared.Return(nbrBuf);
            ArrayPool<int>.Shared.Return(combPos);
            ArrayPool<int>.Shared.Return(condSet);
            ArrayPool<double>.Shared.Return(aug);
            ArrayPool<double>.Shared.Return(betaI);
            ArrayPool<double>.Shared.Return(betaJ);
            ArrayPool<double>.Shared.Return(residI);
            ArrayPool<double>.Shared.Return(residJ);
            ArrayPool<int>.Shared.Return(order);
        }
    }

    private static double ComputePartialCorrelationFast(
        double[] cols, double[] colSums, double[] gram, int totalVars, int n,
        int varI, int varJ, int[] condSet, int condSize,
        double[] aug, double[] betaI, double[] betaJ, double[] residI, double[] residJ)
    {
        int m = condSize + 1;
        int stride = m + 1;

        SolveOlsFromGram(colSums, gram, totalVars, n, varI, condSet, condSize, aug, stride, betaI);
        SolveOlsFromGram(colSums, gram, totalVars, n, varJ, condSet, condSize, aug, stride, betaJ);

        int offI = varI * n;
        int offJ = varJ * n;
        double sumI = 0.0;
        double sumJ = 0.0;
        for (int k = 0; k < n; k++)
        {
            double predI = betaI[0];
            double predJ = betaJ[0];
            for (int c = 0; c < condSize; c++)
            {
                double xck = cols[condSet[c] * n + k];
                predI += betaI[c + 1] * xck;
                predJ += betaJ[c + 1] * xck;
            }
            double ri = cols[offI + k] - predI;
            double rj = cols[offJ + k] - predJ;
            residI[k] = ri;
            residJ[k] = rj;
            sumI += ri;
            sumJ += rj;
        }

        double invN = 1.0 / n;
        double meanI = sumI * invN;
        double meanJ = sumJ * invN;
        double cov = 0.0, sqI = 0.0, sqJ = 0.0;
        for (int k = 0; k < n; k++)
        {
            double di = residI[k] - meanI;
            double dj = residJ[k] - meanJ;
            cov += di * dj;
            sqI += di * di;
            sqJ += dj * dj;
        }

        return cov / (Math.Sqrt(sqI * sqJ) + 1e-10);
    }

    private static void SolveOlsFromGram(
        double[] colSums, double[] gram, int totalVars, int n, int targetVar,
        int[] condSet, int condSize, double[] aug, int stride, double[] beta)
    {
        int m = condSize + 1;
        aug[0] = n;
        for (int c = 0; c < condSize; c++)
        {
            double s = colSums[condSet[c]];
            aug[c + 1] = s;
            aug[(c + 1) * stride] = s;
        }
        aug[m] = colSums[targetVar];

        for (int r = 0; r < condSize; r++)
        {
            int vr = condSet[r];
            int rowOff = (r + 1) * stride;
            for (int c = 0; c < condSize; c++)
                aug[rowOff + c + 1] = gram[vr * totalVars + condSet[c]];
            aug[rowOff + m] = gram[vr * totalVars + targetVar];
        }

        for (int k = 0; k < m; k++)
        {
            int maxRow = k;
            double maxAbs = Math.Abs(aug[k * stride + k]);
            for (int r = k + 1; r < m; r++)
            {
                double a = Math.Abs(aug[r * stride + k]);
                if (a > maxAbs) { maxAbs = a; maxRow = r; }
            }
            if (maxRow != k)
            {
                int kOff = k * stride;
                int mOff = maxRow * stride;
                for (int j = 0; j <= m; j++)
                {
                    double tmp = aug[kOff + j];
                    aug[kOff + j] = aug[mOff + j];
                    aug[mOff + j] = tmp;
                }
            }

            double pivot = aug[k * stride + k];
            if (Math.Abs(pivot) < 1e-10) continue;

            int kRow = k * stride;
            for (int r = k + 1; r < m; r++)
            {
                int rRow = r * stride;
                double factor = aug[rRow + k] / pivot;
                for (int j = k; j <= m; j++)
                    aug[rRow + j] -= factor * aug[kRow + j];
            }
        }

        for (int r = m - 1; r >= 0; r--)
        {
            int rRow = r * stride;
            double val = aug[rRow + m];
            for (int j = r + 1; j < m; j++)
                val -= aug[rRow + j] * beta[j];
            double diag = aug[rRow + r];
            beta[r] = Math.Abs(diag) > 1e-10 ? val / diag : val;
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
        throw new NotSupportedException("PCAlgorithmSelector does not support inverse transformation.");
    }

    /// <inheritdoc />
    public bool[] GetSupportMask()
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("PCAlgorithmSelector has not been fitted.");

        var mask = new bool[_nInputFeatures];
        foreach (int idx in _selectedIndices)
            mask[idx] = true;

        return mask;
    }

    /// <inheritdoc />
    public override string[] GetFeatureNamesOut(string[]? inputFeatureNames = null)
    {
        if (_selectedIndices is null)
            throw new InvalidOperationException("PCAlgorithmSelector has not been fitted.");

        if (inputFeatureNames is null)
            return _selectedIndices.Select(i => $"Feature{i}").ToArray();

        if (_selectedIndices.Any(i => i >= inputFeatureNames.Length))
            throw new ArgumentException(
                "inputFeatureNames array is shorter than the selected feature indices.",
                nameof(inputFeatureNames));

        return _selectedIndices.Select(i => inputFeatureNames[i]).ToArray();
    }
}
