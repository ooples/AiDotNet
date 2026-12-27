using AiDotNet.Attributes;
using AiDotNet.Finance.Base;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Helpers;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.LinearAlgebra;
using AiDotNet.Optimizers;
using AiDotNet.Validation;

namespace AiDotNet.Finance.Portfolio;

/// <summary>
/// Hierarchical Risk Parity (HRP) portfolio allocation (López de Prado, 2016).
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> HRP groups assets that move together into a tree, orders the assets so that similar ones
/// sit next to each other, and then splits the capital top-down between the two halves of each group in inverse
/// proportion to their risk. Unlike mean-variance optimization it never inverts the covariance matrix, so it stays
/// stable when assets are highly correlated or the covariance is noisy.
/// </para>
/// <para>
/// <see cref="Allocate(Matrix{T})"/>, <see cref="OptimizePortfolio"/> and <see cref="OptimizeWeights"/> implement
/// the paper's three steps exactly, with no training: (1) tree clustering: the correlation distance
/// d<sub>ij</sub> = √(½(1 − ρ<sub>ij</sub>)), the Euclidean distance between the columns of d, and single linkage;
/// (2) quasi-diagonalization: the assets in the order of the dendrogram's leaves; (3) recursive bisection: each
/// cluster is split in two halves, and the weight is split between them by α = 1 − V₀/(V₀ + V₁), where Vᵢ is the
/// variance of the half's inverse-variance portfolio. The result is deterministic for a given covariance matrix.
/// </para>
/// <para>
/// The class is also a neural network (<c>Predict</c>/<c>Train</c>) for callers that learn an allocation
/// end-to-end; that network is not the HRP allocation.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a Hierarchical Risk Parity model for robust portfolio construction
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.OneDimensional,
///     taskType: NeuralNetworkTaskType.Regression,
///     inputHeight: 252, inputWidth: 10, inputDepth: 1, outputSize: 10);
/// var model = new HierarchicalRiskParity&lt;double&gt;(architecture);
///
/// // Or load a pre-trained ONNX model for HRP allocation
/// var onnxModel = new HierarchicalRiskParity&lt;double&gt;(architecture, "hrp.onnx");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Finance)]
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Clustering)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Building Diversified Portfolios that Outperform Out of Sample", "https://doi.org/10.3905/jpm.2016.42.4.059", Year = 2016, Authors = "Marcos Lopez de Prado")]
public partial class HierarchicalRiskParity<T> : PortfolioOptimizerBase<T>
{
    #region Shared Fields

    private static readonly INumericOperations<T> HrpOps = MathHelper.GetNumericOperations<T>();

    // HRP is a sequential host algorithm (pairwise distances, greedy single linkage, recursive bisection) run in
    // double precision for exact agreement with the reference; its inputs and output are converted once, element by
    // element, at the boundary. There is no engine op for the clustering, and the matrices are assets x assets.
    private const string HostConversionReason =
        "one-time conversion of an assets x assets covariance (or returns panel) to double for the sequential HRP "
        + "clustering and bisection, and of the n weights back to T";

    private readonly HierarchicalRiskParityOptions<T> _options;

    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    private readonly ILossFunction<T> _lossFunction;
    private readonly int _hiddenDimension;
    private readonly double _dropout;

    #endregion

    /// <summary>
    /// Initializes a new instance of the HierarchicalRiskParity model.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the HierarchicalRiskParity model, HierarchicalRiskParity sets up the architecture and options. This prepares the model for training or inference.
    /// </para>
    /// </remarks>
    /// <summary>
    /// Initializes a new instance with default architecture settings.
    /// </summary>
    public HierarchicalRiskParity()
        : this(new NeuralNetworkArchitecture<T>(
            inputType: AiDotNet.Enums.InputType.OneDimensional,
            taskType: AiDotNet.Enums.NeuralNetworkTaskType.Regression,
            inputSize: 10,
            // One weight per asset for the default 10 assets (#2147).
            outputSize: 10))
    {
    }

    public HierarchicalRiskParity(
        NeuralNetworkArchitecture<T> architecture,
        HierarchicalRiskParityOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, options?.NumAssets ?? 10, architecture.CalculatedInputSize, lossFunction)
    {
        _options = options ?? new HierarchicalRiskParityOptions<T>();
        Options = _options;
        _lossFunction = lossFunction ?? new MeanSquaredErrorLoss<T>();
        _optimizer = optimizer ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this);
        SetBaseTrainOptimizer(_optimizer);

        _hiddenDimension = _options.HiddenDimension;
        _dropout = _options.DropoutRate;

        InitializeLayers();
    }

    /// <summary>
    /// Initializes a new instance from ONNX.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the HierarchicalRiskParity model, HierarchicalRiskParity sets up the architecture and options. This prepares the model for training or inference.
    /// </para>
    /// </remarks>
    public HierarchicalRiskParity(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        HierarchicalRiskParityOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, onnxModelPath, options?.NumAssets ?? 10, architecture.CalculatedInputSize)
    {
        _options = options ?? new HierarchicalRiskParityOptions<T>();
        Options = _options;
        _lossFunction = lossFunction ?? new MeanSquaredErrorLoss<T>();
        _optimizer = optimizer ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this);
        SetBaseTrainOptimizer(_optimizer);

        _hiddenDimension = _options.HiddenDimension;
        _dropout = _options.DropoutRate;

        InitializeLayers();
    }

    #region Initialization

    /// <summary>
    /// Executes InitializeLayers for the HierarchicalRiskParity.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the HierarchicalRiskParity model, InitializeLayers builds and wires up model components. This sets up the HierarchicalRiskParity architecture before use.
    /// </para>
    /// </remarks>
    protected override void InitializeLayers()
    {
        if (Architecture.Layers is not null && Architecture.Layers.Count > 0)
        {
            Layers.AddRange(Architecture.Layers);
            ValidateCustomLayers(Layers);
        }
        else if (UseNativeMode)
        {
            Layers.AddRange(LayerHelper<T>.CreateDefaultHierarchicalRiskParityLayers(
                NumFeatures,
                _hiddenDimension,
                _numAssets,
                _dropout));
        }
    }

    #endregion

    /// <summary>
    /// The HRP allocation for a panel of asset returns.
    /// </summary>
    /// <param name="marketData">Asset returns, [observations, assets], one column per asset.</param>
    /// <returns>Long-only weights that sum to 1, one per asset.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Returns the percentage of capital to allocate to each asset. The weights are computed
    /// from the sample covariance of the returns by the HRP algorithm (see <see cref="Allocate(Matrix{T})"/>), so
    /// the same returns always give the same weights.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.ScalarKernel(HostConversionReason)]
    public override Vector<T> OptimizePortfolio(Tensor<T> marketData)
    {
        Guard.NotNull(marketData);
        if (marketData.Rank != 2)
            throw new ArgumentException(
                "HRP needs a returns panel of shape [observations, assets]; got rank " + marketData.Rank + ".",
                nameof(marketData));
        int observations = marketData.Shape[0], assets = marketData.Shape[1];
        if (assets != _numAssets)
            throw new ArgumentException(
                $"The returns panel has {assets} assets but the model is configured for {_numAssets}.",
                nameof(marketData));
        if (observations < 2)
            throw new ArgumentException("HRP needs at least two observations to estimate a covariance.", nameof(marketData));

        var returns = new double[observations, assets];
        for (int i = 0; i < observations; i++)
            for (int j = 0; j < assets; j++)
                returns[i, j] = NumOps.ToDouble(marketData[i, j]);
        return ToVector(AllocateCore(SampleCovariance(returns)));
    }

    /// <summary>
    /// The HRP allocation for a covariance matrix; the expected returns are not used (HRP is a risk-only method).
    /// </summary>
    /// <param name="expectedReturns">Ignored.</param>
    /// <param name="covariance">The asset covariance matrix, [assets, assets].</param>
    /// <returns>The weights, [assets].</returns>
    [AiDotNet.Attributes.ScalarKernel(HostConversionReason)]
    public override Tensor<T> OptimizeWeights(Tensor<T> expectedReturns, Tensor<T> covariance)
    {
        Guard.NotNull(covariance);
        if (covariance.Rank != 2 || covariance.Shape[0] != covariance.Shape[1])
            throw new ArgumentException("covariance must be a square [assets, assets] matrix.", nameof(covariance));
        int n = covariance.Shape[0];
        var cov = new double[n, n];
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++)
                cov[i, j] = NumOps.ToDouble(covariance[i, j]);
        var w = AllocateCore(cov);
        var result = new Tensor<T>(new[] { n });
        for (int i = 0; i < n; i++) result[i] = NumOps.FromDouble(w[i]);
        return result;
    }

    /// <summary>
    /// The Hierarchical Risk Parity weights of a covariance matrix (López de Prado, 2016).
    /// </summary>
    /// <param name="covariance">A symmetric covariance matrix with positive variances.</param>
    /// <returns>Long-only weights that sum to 1.</returns>
    [AiDotNet.Attributes.ScalarKernel(HostConversionReason)]
    public static Vector<T> Allocate(Matrix<T> covariance)
    {
        Guard.NotNull(covariance);
        if (covariance.Rows != covariance.Columns)
            throw new ArgumentException("covariance must be square.", nameof(covariance));
        int n = covariance.Rows;
        var cov = new double[n, n];
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++)
                cov[i, j] = HrpOps.ToDouble(covariance[i, j]);
        return ToVector(AllocateCore(cov));
    }

    /// <summary>
    /// The quasi-diagonal order of the assets: the leaves of the single-linkage dendrogram of the paper's
    /// distance-of-distances, left to right.
    /// </summary>
    internal static int[] QuasiDiagonalOrder(double[,] covariance) =>
        QuasiDiagonalize(SingleLinkage(DistanceOfDistances(Correlation(ValidateCovariance(covariance)))),
            covariance.GetLength(0));

    private static double[] AllocateCore(double[,] covariance)
    {
        ValidateCovariance(covariance);
        int n = covariance.GetLength(0);
        if (n == 1) return new[] { 1.0 };
        var order = QuasiDiagonalOrder(covariance);
        return RecursiveBisection(covariance, order);
    }

    private static double[,] ValidateCovariance(double[,] covariance)
    {
        int n = covariance.GetLength(0);
        if (n == 0 || covariance.GetLength(1) != n)
            throw new ArgumentException("covariance must be a non-empty square matrix.", nameof(covariance));
        for (int i = 0; i < n; i++)
        {
            double v = covariance[i, i];
            if (!(v > 0.0) || double.IsInfinity(v))
                throw new ArgumentException(
                    $"Asset {i} has variance {v}; HRP needs a positive, finite variance for every asset.",
                    nameof(covariance));
            for (int j = 0; j < n; j++)
                if (double.IsNaN(covariance[i, j]) || double.IsInfinity(covariance[i, j]))
                    throw new ArgumentException("covariance contains a non-finite entry.", nameof(covariance));
        }

        return covariance;
    }

    private static double[,] SampleCovariance(double[,] returns)
    {
        int t = returns.GetLength(0), n = returns.GetLength(1);
        var mean = new double[n];
        for (int j = 0; j < n; j++)
        {
            for (int i = 0; i < t; i++) mean[j] += returns[i, j];
            mean[j] /= t;
        }

        var cov = new double[n, n];
        for (int a = 0; a < n; a++)
            for (int b = a; b < n; b++)
            {
                double s = 0.0;
                for (int i = 0; i < t; i++) s += (returns[i, a] - mean[a]) * (returns[i, b] - mean[b]);
                cov[a, b] = cov[b, a] = s / (t - 1);
            }

        return cov;
    }

    private static double[,] Correlation(double[,] cov)
    {
        int n = cov.GetLength(0);
        var corr = new double[n, n];
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++)
                corr[i, j] = i == j ? 1.0 : Math.Max(-1.0, Math.Min(1.0, cov[i, j] / Math.Sqrt(cov[i, i] * cov[j, j])));
        return corr;
    }

    // Step 1 (paper, eqs. for d and d-tilde): d_ij = sqrt((1 - rho_ij) / 2), then the Euclidean distance between the
    // columns of d, which is what the paper clusters (its code passes the d matrix to scipy's linkage as observations).
    private static double[,] DistanceOfDistances(double[,] corr)
    {
        int n = corr.GetLength(0);
        var d = new double[n, n];
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++)
                d[i, j] = Math.Sqrt(Math.Max(0.0, 0.5 * (1.0 - corr[i, j])));

        var dd = new double[n, n];
        for (int i = 0; i < n; i++)
            for (int j = i + 1; j < n; j++)
            {
                double s = 0.0;
                for (int k = 0; k < n; k++)
                {
                    double diff = d[k, i] - d[k, j];
                    s += diff * diff;
                }

                dd[i, j] = dd[j, i] = Math.Sqrt(s);
            }

        return dd;
    }

    // Single-linkage agglomeration. Row m of the result merges clusters (Left, Right), Left < Right, into cluster
    // n + m, as scipy's linkage numbers them; ties merge the pair with the smallest indices first.
    private static (int Left, int Right)[] SingleLinkage(double[,] distance)
    {
        int n = distance.GetLength(0);
        var active = new List<int>();
        var dist = new Dictionary<(int, int), double>();
        for (int i = 0; i < n; i++)
        {
            active.Add(i);
            for (int j = i + 1; j < n; j++) dist[(i, j)] = distance[i, j];
        }

        double D(int a, int b) => a < b ? dist[(a, b)] : dist[(b, a)];

        var merges = new (int Left, int Right)[n - 1];
        for (int m = 0; m < n - 1; m++)
        {
            int bestA = -1, bestB = -1;
            double best = double.PositiveInfinity;
            for (int x = 0; x < active.Count; x++)
                for (int y = x + 1; y < active.Count; y++)
                {
                    int a = Math.Min(active[x], active[y]), b = Math.Max(active[x], active[y]);
                    double v = D(a, b);
                    if (v < best || (v == best && (a < bestA || (a == bestA && b < bestB))))
                    {
                        best = v;
                        bestA = a;
                        bestB = b;
                    }
                }

            int merged = n + m;
            merges[m] = (bestA, bestB);
            active.Remove(bestA);
            active.Remove(bestB);
            foreach (int c in active)
                dist[(c, merged)] = Math.Min(D(c, bestA), D(c, bestB)); // single linkage: nearest member
            active.Add(merged);
        }

        return merges;
    }

    // Step 2: replace every cluster by its two children, left child first, until only assets remain.
    private static int[] QuasiDiagonalize((int Left, int Right)[] merges, int n)
    {
        var order = new List<int> { n + merges.Length - 1 };
        bool expanded = true;
        while (expanded)
        {
            expanded = false;
            var next = new List<int>(order.Count * 2);
            foreach (int c in order)
            {
                if (c >= n)
                {
                    next.Add(merges[c - n].Left);
                    next.Add(merges[c - n].Right);
                    expanded = true;
                }
                else
                {
                    next.Add(c);
                }
            }

            order = next;
        }

        return order.ToArray();
    }

    // Step 3: split each cluster of the ordered list into halves (the first half has floor(len/2) assets) and divide
    // its weight between them by alpha = 1 - V0 / (V0 + V1).
    private static double[] RecursiveBisection(double[,] cov, int[] order)
    {
        int n = order.Length;
        var weights = new double[cov.GetLength(0)];
        foreach (int i in order) weights[i] = 1.0;

        var clusters = new List<int[]> { order };
        while (clusters.Count > 0)
        {
            var halves = new List<int[]>();
            foreach (var c in clusters)
            {
                if (c.Length <= 1) continue;
                int mid = c.Length / 2;
                halves.Add(c.Take(mid).ToArray());
                halves.Add(c.Skip(mid).ToArray());
            }

            for (int h = 0; h < halves.Count; h += 2)
            {
                double v0 = ClusterVariance(cov, halves[h]);
                double v1 = ClusterVariance(cov, halves[h + 1]);
                double alpha = 1.0 - v0 / (v0 + v1);
                foreach (int i in halves[h]) weights[i] *= alpha;
                foreach (int i in halves[h + 1]) weights[i] *= 1.0 - alpha;
            }

            clusters = halves;
        }

        return weights;
    }

    // Variance of the inverse-variance portfolio of a cluster: w = diag(1/Var) / sum, V = w' Cov w.
    private static double ClusterVariance(double[,] cov, int[] items)
    {
        var w = new double[items.Length];
        double total = 0.0;
        for (int i = 0; i < items.Length; i++)
        {
            w[i] = 1.0 / cov[items[i], items[i]];
            total += w[i];
        }

        double v = 0.0;
        for (int i = 0; i < items.Length; i++)
            for (int j = 0; j < items.Length; j++)
                v += w[i] / total * cov[items[i], items[j]] * (w[j] / total);
        return v;
    }

    [AiDotNet.Attributes.ScalarKernel(HostConversionReason)]
    private static Vector<T> ToVector(double[] values)
    {
        var v = new Vector<T>(values.Length);
        for (int i = 0; i < values.Length; i++) v[i] = HrpOps.FromDouble(values[i]);
        return v;
    }

    #region NeuralNetworkBase Overrides

    // UpdateParameters re-sliced the flat vector across Layers by hand -- the base walks
    // exactly the same enumeration, so this said nothing the base does not already say.

    #endregion
}
