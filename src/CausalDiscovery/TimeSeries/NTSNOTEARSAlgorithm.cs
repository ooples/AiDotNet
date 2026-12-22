using AiDotNet.Attributes;
using AiDotNet.CausalDiscovery.ContinuousOptimization;
using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.CausalDiscovery.TimeSeries;

/// <summary>
/// NTS-NOTEARS — nonparametric structure learning for time series.
/// </summary>
/// <remarks>
/// <para>
/// One small network per variable predicts its value from the values of all variables at the same time and at the last
/// MaxLag times. The weight of a link is the norm of the weights through which its source enters the network. NOTEARS'
/// constraint keeps the links within one time step free of cycles; links from the past cannot form any. The structure is the
/// same at all times.
/// </para>
/// <para>
/// The data are standardized first. <c>LaggedGraph</c> has the links by lag, including those of a variable to its own past.
/// The weights are strengths without a sign, because a network can respond up and down.
/// </para>
/// <para>
/// <b>For Beginners:</b> Use this when the past influences the present in curved ways, such as demand that rises with the
/// price of the day before only up to a point. DYNOTEARS does the same with straight lines and is faster.
/// </para>
/// <para>
/// Reference: Sun et al. (2021), "NTS-NOTEARS: Learning Nonparametric DBNs With Prior Knowledge".
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelDomain(ModelDomain.Causal)]
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.CausalModel)]
[ModelCategory(ModelCategory.Optimization)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.CausalInference)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Matrix<>), typeof(Matrix<>))]
[ResearchPaper("NTS-NOTEARS: Learning Nonparametric DBNs With Prior Knowledge", "https://doi.org/10.48550/arXiv.2109.04286", Year = 2021, Authors = "Xiangyu Sun, Guiliang Liu, Pascal Poupart, Oliver Schulte")]
public class NTSNOTEARSAlgorithm<T> : TimeSeriesCausalBase<T>
{
    private readonly double _lambda1;
    private readonly double _lambda2;
    private readonly double _threshold;
    private readonly int _hidden;
    private readonly int _maxIterations;
    private readonly double _tolerance;
    private readonly double _maxPenalty;
    private readonly int _seed;

    /// <inheritdoc/>
    public override string Name => "NTS-NOTEARS";

    /// <inheritdoc/>
    public override bool SupportsNonlinear => true;

    private protected override MethodSpecificOptions HonouredOptions => MethodSpecificOptions.WeightDecay;

    /// <summary>
    /// Initializes NTS-NOTEARS with optional configuration.
    /// </summary>
    /// <param name="options">
    /// Used: <see cref="CausalDiscoveryOptions.MaxLag"/> (default 3),
    /// <see cref="CausalDiscoveryOptions.SparsityPenalty"/> (0.005), <see cref="CausalDiscoveryOptions.WeightDecay"/>
    /// (0.01), <see cref="CausalDiscoveryOptions.EdgeThreshold"/> (0.3), <see cref="CausalDiscoveryOptions.HiddenUnits"/>
    /// (10), <see cref="CausalDiscoveryOptions.MaxIterations"/> (100),
    /// <see cref="CausalDiscoveryOptions.AcyclicityTolerance"/> (1e-8), <see cref="CausalDiscoveryOptions.MaxPenalty"/>
    /// (1e16) and <see cref="CausalDiscoveryOptions.Seed"/> for the start values.
    /// </param>
    public NTSNOTEARSAlgorithm(CausalDiscoveryOptions? options = null)
    {
        ApplyTimeSeriesOptions(options);
        _lambda1 = AtLeastZero(options?.SparsityPenalty ?? 0.005, nameof(CausalDiscoveryOptions.SparsityPenalty));
        _threshold = AtLeastZero(options?.EdgeThreshold ?? 0.3, nameof(CausalDiscoveryOptions.EdgeThreshold));
        _tolerance = AtLeastZero(options?.AcyclicityTolerance ?? 1e-8, nameof(CausalDiscoveryOptions.AcyclicityTolerance));
        _lambda2 = NotearsModel.RidgeOf(options?.WeightDecay, nameof(CausalDiscoveryOptions.WeightDecay));
        _maxPenalty = NotearsModel.MaxPenaltyOf(options);
        _hidden = options?.HiddenUnits ?? 10;
        _maxIterations = options?.MaxIterations ?? 100;
        if (_hidden < 1) throw new ArgumentException("HiddenUnits must be at least 1.", nameof(options));
        if (_maxIterations < 1) throw new ArgumentException("MaxIterations must be at least 1.", nameof(options));
        _seed = options?.Seed ?? 42;
    }

    private static double AtLeastZero(double value, string name)
        => value >= 0 && !double.IsInfinity(value)
            ? value
            : throw new ArgumentException($"{name} must be finite and not negative; got {value}.", name);

    /// <inheritdoc/>
    protected override Matrix<T> DiscoverStructureCore(Matrix<T> data)
    {
        int n = data.Rows, d = data.Columns;
        if (n < MaxLag + 2)
            throw new ArgumentException($"{Name} needs at least {MaxLag + 2} samples for lag {MaxLag}; got {n}.", nameof(data));

        var x = CausalTensorHelpers.ToDoubles(Tensor<T>.FromMatrix(data));
        for (int j = 0; j < d; j++)
        {
            double mean = 0, variance = 0;
            for (int k = j; k < x.Length; k += d) mean += x[k] / n;
            for (int k = j; k < x.Length; k += d) variance += (x[k] - mean) * (x[k] - mean) / n;
            double scale = variance > 0 ? Math.Sqrt(variance) : 1;
            for (int k = j; k < x.Length; k += d) x[k] = (x[k] - mean) / scale;
        }

        var model = new NotearsNetworkModel(x, n, d, MaxLag, _hidden, RandomHelper.CreateSeededRandom(_seed))
        {
            Lambda1 = _lambda1,
            Lambda2 = _lambda2,
            MaxIterations = _maxIterations,
            Tolerance = _tolerance,
            MaxPenalty = _maxPenalty,
        };
        model.Solve();

        var graph = NewLaggedGraph(d);
        for (int lag = 0; lag <= MaxLag; lag++)
        {
            var norms = model.WeightNorms(lag).Select(norm => norm >= _threshold ? norm : 0).ToArray();
            if (lag == 0)
            {
                // The threshold removes every cycle when the search converged. This guarantees it otherwise.
                var links = new Tensor<T>(ConversionsHelper.FromDoubles<T>(norms), new[] { d, d }).ToMatrix();
                norms = CausalTensorHelpers.ToDoubles(Tensor<T>.FromMatrix(ProjectToAcyclic(links)));
            }

            for (int k = 0; k < norms.Length; k++)
                if (norms[k] != 0) graph.SetLink(k / d, k % d, lag, norms[k]);
        }

        return ReportLagged(graph);
    }
}
