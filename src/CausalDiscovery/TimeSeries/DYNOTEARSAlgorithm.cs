using AiDotNet.Attributes;
using AiDotNet.CausalDiscovery.ContinuousOptimization;
using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.CausalDiscovery.TimeSeries;

/// <summary>
/// DYNOTEARS — dynamic NOTEARS for time series.
/// </summary>
/// <remarks>
/// <para>
/// Every variable is a weighted sum of the other variables at the same time and of all variables at the last MaxLag times.
/// All weights are found together by least squares with an L1 penalty. NOTEARS' constraint keeps the links within one time
/// step free of cycles; links from the past cannot form any.
/// </para>
/// <para>
/// The model has no constant, so each series is centred first. Set <see cref="CausalDiscoveryOptions.CentreSeries"/> to false
/// for the result of causalnex itself. The series are not scaled: the weights are effects in the units of the data, and the
/// penalty weighs more on variables with small values. <c>LaggedGraph</c> has the links by lag, including those of a variable
/// to its own past.
/// </para>
/// <para>
/// <b>For Beginners:</b> Use this when the past and the present influence each other in straight lines, such as sales that
/// rise with the advertising of the day before and with the weather of the same day. NTS-NOTEARS does the same with curves.
/// </para>
/// <para>
/// Reference: Pamfil et al. (2020), "DYNOTEARS: Structure Learning from Time-Series Data", AISTATS.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelDomain(ModelDomain.Causal)]
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.CausalModel)]
[ModelCategory(ModelCategory.TimeSeriesModel)]
[ModelTask(ModelTask.CausalInference)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Matrix<>), typeof(Matrix<>))]
[ResearchPaper("DYNOTEARS: Structure Learning from Time-Series Data", "https://proceedings.mlr.press/v108/pamfil20a.html", Year = 2020, Authors = "Roxana Pamfil, Nisara Sriwattanaworachai, Shaan Desai, Philip Pilgerstorfer, Konstantinos Georgatzis, Paul Maygsidt, Jesse M. Sheridan")]
public class DYNOTEARSAlgorithm<T> : TimeSeriesCausalBase<T>
{
    /// <summary>The threshold of NOTEARS. Weaker links are reported when no threshold is set.</summary>
    private const double WeakLink = 0.3;

    private readonly double _lambda1;
    private readonly double _laggedLambda1;
    private readonly double? _threshold;
    private readonly int _maxIterations;
    private readonly double _tolerance;
    private readonly double _maxPenalty;
    private readonly bool _centre;

    /// <inheritdoc/>
    public override string Name => "DYNOTEARS";

    /// <inheritdoc/>
    public override bool SupportsNonlinear => false;

    private protected override MethodSpecificOptions HonouredOptions => MethodSpecificOptions.CentreSeries
        | MethodSpecificOptions.SeriesLengths | MethodSpecificOptions.LaggedSparsityPenalty;

    /// <summary>
    /// Initializes DYNOTEARS with optional configuration.
    /// </summary>
    /// <param name="options">
    /// Used: <see cref="CausalDiscoveryOptions.MaxLag"/> (default 3), <see cref="CausalDiscoveryOptions.SparsityPenalty"/>
    /// (0.1), <see cref="CausalDiscoveryOptions.LaggedSparsityPenalty"/> (the same, for the links from the past),
    /// <see cref="CausalDiscoveryOptions.EdgeThreshold"/> (0: weak links stay),
    /// <see cref="CausalDiscoveryOptions.MaxIterations"/> (100), <see cref="CausalDiscoveryOptions.AcyclicityTolerance"/>
    /// (1e-8), <see cref="CausalDiscoveryOptions.MaxPenalty"/> (1e20),
    /// <see cref="CausalDiscoveryOptions.CentreSeries"/> (true) and <see cref="CausalDiscoveryOptions.SeriesLengths"/>.
    /// <see cref="CausalDiscoveryOptions.InnerIterations"/> throws: the search within a step ends by itself.
    /// </param>
    public DYNOTEARSAlgorithm(CausalDiscoveryOptions? options = null)
    {
        ApplyTimeSeriesOptions(options);
        _lambda1 = AtLeastZero(options?.SparsityPenalty ?? 0.1, nameof(CausalDiscoveryOptions.SparsityPenalty));
        _laggedLambda1 = AtLeastZero(options?.LaggedSparsityPenalty ?? _lambda1, nameof(CausalDiscoveryOptions.LaggedSparsityPenalty));
        _threshold = options?.EdgeThreshold is double threshold
            ? AtLeastZero(threshold, nameof(CausalDiscoveryOptions.EdgeThreshold))
            : (double?)null;
        _tolerance = AtLeastZero(options?.AcyclicityTolerance ?? 1e-8, nameof(CausalDiscoveryOptions.AcyclicityTolerance));
        _maxPenalty = options?.MaxPenalty is null ? 1e20 : NotearsModel.MaxPenaltyOf(options);
        _maxIterations = options?.MaxIterations ?? 100;
        if (_maxIterations < 1) throw new ArgumentException("MaxIterations must be at least 1.", nameof(options));
        if (options?.InnerIterations is not null)
            throw new ArgumentException($"{Name} has no InnerIterations. Leave it unset (null).", nameof(options));
        _centre = options?.CentreSeries ?? true;
    }

    /// <inheritdoc/>
    protected override Matrix<T> DiscoverStructureCore(Matrix<T> data)
    {
        int n = data.Rows, d = data.Columns;
        if (n < MaxLag + 2)
            throw new ArgumentException($"{Name} needs at least {MaxLag + 2} samples for lag {MaxLag}; got {n}.", nameof(data));

        var x = CausalTensorHelpers.ToDoubles(Tensor<T>.FromMatrix(data));
        var recordings = RecordingsOf(n);
        if (_centre) recordings.Centre(x, d);
        var model = new NotearsDynamicModel(x, n, d, MaxLag, recordings)
        {
            Lambda1 = _lambda1,
            LaggedLambda1 = _laggedLambda1,
            MaxIterations = _maxIterations,
            Tolerance = _tolerance,
            MaxPenalty = _maxPenalty,
        };
        model.Solve();
        var graph = GraphOf(d, model.Weights, _threshold ?? 0);
        if (_threshold is null)
        {
            int weak = graph.GetLinks().Count(link => Math.Abs(NumOps.ToDouble(link.Weight)) < WeakLink);
            if (weak > 0)
            {
                AddNotice($"{Name} kept {weak} links with a weight below {WeakLink} in the units of the data, because EdgeThreshold "
                    + $"is not set. EdgeThreshold = {WeakLink} leaves such links out.");
            }
        }

        return ReportLagged(graph);
    }
}
