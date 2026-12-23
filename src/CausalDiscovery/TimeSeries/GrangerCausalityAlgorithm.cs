using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Evaluation.Options;
using AiDotNet.Helpers;
using AiDotNet.Models.Options;

namespace AiDotNet.CausalDiscovery.TimeSeries;

/// <summary>
/// Granger Causality — time series causal discovery via predictive improvement.
/// </summary>
/// <remarks>
/// <para>
/// Granger causality tests whether the past values of one variable X improve the prediction
/// of another variable Y beyond what Y's own past values provide. If so, X "Granger-causes" Y.
/// </para>
/// <para>
/// <b>Test for each pair (i → j):</b>
/// <list type="number">
/// <item>Restricted model: X_j on its own last L values and an intercept</item>
/// <item>Full model: the same plus the last L values of X_i</item>
/// <item>F = ((RSS_r - RSS_f) / L) / (RSS_f / (n - k)), where k counts the coefficients of the full model</item>
/// <item>X_i Granger-causes X_j when the p-value of F is at most the significance level</item>
/// </list>
/// F and its p-value are those of statsmodels' <c>grangercausalitytests</c> (<c>ssr_ftest</c>).
/// </para>
/// <para>
/// A pair that passes gets a link at each lag whose own coefficient is significant, or at the lag with the smallest p-value when
/// none is. The weight is the coefficient of the full model: how much the target changes per unit of the cause. A variable that
/// influences both can make a pair pass. With <see cref="CausalDiscoveryOptions.ConditionOnOtherSeries"/>, both models also have
/// the last L values of every other column, which rules out the columns themselves as such a variable.
/// </para>
/// <para>
/// <b>For Beginners:</b> Imagine predicting tomorrow's temperature. If knowing yesterday's
/// humidity helps predict temperature better than just knowing past temperatures alone,
/// then humidity "Granger-causes" temperature. This doesn't prove true causation but
/// indicates a useful predictive relationship.
/// </para>
/// <para>
/// Reference: Granger (1969), "Investigating Causal Relations by Econometric Models
/// and Cross-spectral Methods", Econometrica.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelDomain(ModelDomain.Causal)]
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.CausalModel)]
[ModelCategory(ModelCategory.Statistical)]
[ModelCategory(ModelCategory.Linear)]
[ModelTask(ModelTask.CausalInference)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Matrix<>), typeof(Matrix<>))]
[ResearchPaper("Investigating Causal Relations by Econometric Models and Cross-spectral Methods", "https://doi.org/10.2307/1912791", Year = 1969, Authors = "Clive W. J. Granger")]
public class GrangerCausalityAlgorithm<T> : TimeSeriesCausalBase<T>
{
    private readonly double _significanceLevel;
    private readonly bool _conditionOnOthers;
    private readonly MultipleTestingCorrectionMethod _correction;

    /// <inheritdoc/>
    public override string Name => "Granger Causality";

    /// <inheritdoc/>
    public override bool SupportsNonlinear => false;

    private protected override MethodSpecificOptions HonouredOptions => MethodSpecificOptions.SeriesLengths
        | MethodSpecificOptions.CorrectionMethod | MethodSpecificOptions.ConditionOnOtherSeries;

    /// <summary>
    /// Initializes Granger Causality with optional configuration.
    /// </summary>
    /// <param name="options">
    /// <see cref="CausalDiscoveryOptions.SignificanceLevel"/> (default 0.05) is the level of the tests and
    /// <see cref="CausalDiscoveryOptions.MaxLag"/> (default 3) the number of past values in the models.
    /// <see cref="CausalDiscoveryOptions.CorrectionMethod"/> (default: none) corrects the p-values of the pairs for their
    /// number, <see cref="CausalDiscoveryOptions.ConditionOnOtherSeries"/> (default: false) holds the other columns fixed, and
    /// <see cref="CausalDiscoveryOptions.SeriesLengths"/> separates several recordings.
    /// </param>
    public GrangerCausalityAlgorithm(CausalDiscoveryOptions? options = null)
    {
        ApplyTimeSeriesOptions(options);
        if (MaxLag <= 0) throw new ArgumentOutOfRangeException(nameof(options), "MaxLag must be > 0.");
        _significanceLevel = LevelOf(options, 0.05);
        _correction = CorrectionOf(options);
        _conditionOnOthers = options?.ConditionOnOtherSeries ?? false;
    }

    /// <inheritdoc/>
    protected override Matrix<T> DiscoverStructureCore(Matrix<T> data)
    {
        int d = data.Columns;
        var graph = NewLaggedGraph(d);
        var times = RecordingsOf(data.Rows).Times(MaxLag);
        int predictors = (_conditionOnOthers ? d : 2) * MaxLag;
        int degreesOfFreedom = times.Length - predictors - 1;
        if (d < 2 || degreesOfFreedom < 1) return ReportLagged(graph);

        // Column lag * d + v is variable v, lag steps back.
        var series = CausalTensorHelpers.ToDoubles(Tensor<T>.FromMatrix(data));
        int columns = d * (MaxLag + 1);
        var windows = new double[times.Length * columns];
        for (int t = 0; t < times.Length; t++)
            for (int lag = 0; lag <= MaxLag; lag++)
                Array.Copy(series, (times[t] - lag) * d, windows, t * columns + lag * d, d);
        var statistics = new GaussianStatistics(windows, times.Length, columns);

        var pairs = new List<(int Cause, int Target, double P)>();
        for (int target = 0; target < d; target++)
        {
            for (int cause = 0; cause < d; cause++)
            {
                if (cause == target) continue;
                var full = PastOf(cause, target, d);
                double restricted = statistics.LogResidualVariance(target, full.Skip(MaxLag).ToArray());
                double ratio = Math.Exp(restricted - statistics.LogResidualVariance(target, full));

                // When the target's own past already determines it, what is left is rounding, which a cause cannot explain.
                bool determined = Math.Exp(restricted / 2) <= 1e-6 * statistics.Scale(target);
                double f = determined ? 0 : (ratio - 1) * degreesOfFreedom / MaxLag;
                pairs.Add((cause, target, FDistributionSurvival(f, MaxLag, degreesOfFreedom)));
            }
        }

        var corrected = PValueCorrection.Adjust(pairs.Select(pair => pair.P).ToArray(), _correction);
        for (int k = 0; k < pairs.Count; k++)
            if (corrected[k] <= _significanceLevel) AddLinks(graph, statistics, pairs[k].Cause, pairs[k].Target, d);
        return ReportLagged(graph);
    }

    /// <summary>The columns of the full model: the past of the cause, of the target and, when they are held fixed, of the others.</summary>
    private int[] PastOf(int cause, int target, int d)
    {
        var variables = new List<int> { cause, target };
        if (_conditionOnOthers) variables.AddRange(Enumerable.Range(0, d).Where(v => v != cause && v != target));
        return variables.SelectMany(v => Enumerable.Range(1, MaxLag).Select(lag => lag * d + v)).ToArray();
    }

    /// <summary>
    /// Adds the lags of a pair that passed. The t-test of a coefficient is the t-test of its partial correlation.
    /// </summary>
    private void AddLinks(LaggedCausalGraph<T> graph, GaussianStatistics statistics, int cause, int target, int d)
    {
        var full = PastOf(cause, target, d);
        var slopes = statistics.RegressionCoefficients(target, full);
        var pValues = new double[MaxLag];
        for (int k = 0; k < MaxLag; k++)
        {
            int column = full[k];
            var others = full.Where(other => other != column).ToArray();
            double r = statistics.PartialCorrelation(column, target, others, others.Length);

            // Undefined when the other lags determine this one or the target; then this lag alone shows nothing.
            pValues[k] = double.IsNaN(r) ? 1 : GaussianStatistics.StudentPValue(r, statistics.Samples, others.Length);
        }

        int best = Array.IndexOf(pValues, pValues.Min());
        for (int k = 0; k < MaxLag; k++)
            if ((k == best || pValues[k] <= _significanceLevel) && slopes[k] != 0) graph.SetLink(cause, target, k + 1, slopes[k], pValues[k]);
    }

    /// <summary>The probability that an F-distributed value with these degrees of freedom exceeds <paramref name="f"/>.</summary>
    private static double FDistributionSurvival(double f, double numerator, double denominator)
    {
        if (!(f > 0)) return 1;
        if (double.IsPositiveInfinity(f)) return 0;
        double total = denominator + (numerator * f);
        return StatisticalSpecialFunctions.RegularizedIncompleteBeta(
            denominator / 2, numerator / 2, denominator / total, numerator * f / total);
    }
}
