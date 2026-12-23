using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Evaluation.Options;
using AiDotNet.Helpers;
using AiDotNet.Models.Options;

namespace AiDotNet.CausalDiscovery.TimeSeries;

/// <summary>
/// CCM — convergent cross mapping, which finds causes in nonlinear systems that Granger causality cannot separate.
/// </summary>
/// <remarks>
/// <para>
/// When X drives Y, the past of Y carries traces of X. So the times at which the recent history of Y looked alike should also
/// be times at which X was alike, and the more of these times there are to choose from, the closer X can be estimated.
/// </para>
/// <para>
/// <b>Algorithm for each pair X → Y:</b>
/// <list type="number">
/// <item>Describe each time t by the last E values of Y, with the E that predicts Y one step ahead best</item>
/// <item>Estimate X(t) from the E + 1 most similar other times, weighted by exp(-distance / smallest distance)</item>
/// <item>The skill is the correlation of the estimates with X, using all times as candidates</item>
/// <item>The skill has to grow with the number of candidates: few random sets of E + 2 times may do as well</item>
/// <item>It has to be real: few copies of X, each shifted in time, may be estimated as well</item>
/// </list>
/// The link's weight is the skill, not an effect per unit, so it says nothing about the size of an intervention. Its p-value is
/// the larger one of the two comparisons.
/// </para>
/// <para>
/// Both directions of a pair are tested, and both can hold. When X drives Y so strongly that Y only follows X, the test
/// also finds Y → X; the paper calls this synchrony.
/// </para>
/// <para>
/// <b>For Beginners:</b> Use this for a system whose variables act on each other in a nonlinear and mostly predictable way, such
/// as predators and prey. For noisy data with straight-line effects, PCMCI or Granger causality find more.
/// </para>
/// <para>
/// Reference: Sugihara et al. (2012), "Detecting Causality in Complex Ecosystems", Science.
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelDomain(ModelDomain.Causal)]
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.CausalModel)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.CausalInference)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Matrix<>))]
[ResearchPaper("Detecting Causality in Complex Ecosystems", "https://doi.org/10.1126/science.1227079", Year = 2012, Authors = "George Sugihara, Robert May, Hao Ye, Chih-hao Hsieh, Ethan Deyle, Michael Fogarty, Stephan Munch")]
public class CCMAlgorithm<T> : TimeSeriesCausalBase<T>
{
    /// <summary>The smallest weight of a neighbour, relative to the nearest one.</summary>
    private const double SmallestWeight = 1e-6;

    private readonly double _level;
    private readonly double _smallestGain;
    private readonly double _smallestSkill;
    private readonly double _asymmetry;
    private readonly int? _dimension;
    private readonly int _samples;
    private readonly int _seed;
    private readonly MultipleTestingCorrectionMethod _correction;

    /// <inheritdoc/>
    public override string Name => "CCM";

    /// <inheritdoc/>
    public override bool SupportsNonlinear => true;

    private protected override MethodSpecificOptions HonouredOptions => MethodSpecificOptions.SeriesLengths
        | MethodSpecificOptions.CorrectionMethod | MethodSpecificOptions.EmbeddingDimension
        | MethodSpecificOptions.CrossMapSamples;

    /// <summary>Initializes CCM with optional configuration.</summary>
    /// <param name="options">
    /// <see cref="CausalDiscoveryOptions.SignificanceLevel"/> (default 0.05) is the level of both comparisons and
    /// <see cref="CausalDiscoveryOptions.CrossMapSamples"/> (default 100) the number of random sets and of shifted copies.
    /// <see cref="CausalDiscoveryOptions.EmbeddingDimension"/> sets E for every variable; by default it is chosen for each one from
    /// 1 to <see cref="CausalDiscoveryOptions.MaxLag"/> + 1 (default 10). <see cref="CausalDiscoveryOptions.CorrelationThreshold"/>
    /// (default 0) is the smallest skill, <see cref="CausalDiscoveryOptions.EdgeThreshold"/> (default 0) the smallest gain in skill
    /// over the random sets, and <see cref="CausalDiscoveryOptions.DirectionalityAsymmetryThreshold"/> (default: off) removes the
    /// weaker direction of a pair. <see cref="CausalDiscoveryOptions.CorrectionMethod"/> (default: none) corrects the
    /// p-values, <see cref="CausalDiscoveryOptions.SeriesLengths"/> separates several recordings, and
    /// <see cref="CausalDiscoveryOptions.Seed"/> (default 42) fixes the random choices.
    /// </param>
    public CCMAlgorithm(CausalDiscoveryOptions? options = null)
    {
        MaxLag = 9;
        ApplyTimeSeriesOptions(options);
        _level = LevelOf(options, 0.05);
        _correction = CorrectionOf(options);
        _smallestGain = Share(options?.EdgeThreshold, 0, nameof(options.EdgeThreshold));
        _smallestSkill = Share(options?.CorrelationThreshold, 0, nameof(options.CorrelationThreshold));
        _asymmetry = Share(options?.DirectionalityAsymmetryThreshold, double.PositiveInfinity,
            nameof(options.DirectionalityAsymmetryThreshold));
        _dimension = options?.EmbeddingDimension;
        if (_dimension < 1) throw new ArgumentOutOfRangeException(nameof(options), "EmbeddingDimension must be at least 1.");
        if (_dimension is int dimension) MaxLag = dimension - 1;
        _samples = options?.CrossMapSamples ?? 100;
        if (_samples < 1) throw new ArgumentOutOfRangeException(nameof(options), "CrossMapSamples must be at least 1.");
        if (1.0 / (_samples + 1) > _level)
        {
            throw new ArgumentException(
                $"{_samples} CrossMapSamples cannot show a p-value of {_level}: use at least {Math.Ceiling(1 / _level) - 1}.", nameof(options));
        }

        _seed = options?.Seed ?? 42;
    }

    private static double Share(double? value, double fallback, string name)
        => value is not double set ? fallback
            : set >= 0 && set <= 1 ? set
            : throw new ArgumentOutOfRangeException("options", $"{name} must be from 0 to 1.");

    /// <inheritdoc/>
    protected override Matrix<T> DiscoverStructureCore(Matrix<T> data)
    {
        int d = data.Columns;
        var graph = NewLaggedGraph(d);
        int shortest = RecordingLengths is { Length: > 0 } lengths ? lengths.Min() : data.Rows;
        var transforms = new RecordingTransforms(data.Rows, RecordingLengths);
        if (shortest <= MaxLag && RecordingLengths is not null)
            throw new ArgumentException($"Every entry of SeriesLengths must be larger than MaxLag ({MaxLag}), got {shortest}.", nameof(data));
        var series = Enumerable.Range(0, d).Select(v => CausalTensorHelpers.ToDoubles(data.GetColumn(v).AsTensor())).ToArray();

        var skills = new double[d, d];
        var tests = new List<(int Cause, int Effect, double P)>();
        var results = new List<(int Cause, double Skill, double Gain, double P)>[d];
        Parallel.For(0, d, effect => results[effect] = TestCausesOf(effect, series, transforms, shortest));
        for (int effect = 0; effect < d; effect++)
        {
            foreach (var (cause, skill, gain, p) in results[effect])
            {
                skills[cause, effect] = skill;

                // A pair below the thresholds was tested as well, so it counts for the correction.
                tests.Add((cause, effect, skill > _smallestSkill && gain > _smallestGain ? p : 1));
            }
        }

        var corrected = PValueCorrection.Adjust(tests.Select(test => test.P).ToArray(), _correction);
        var found = new bool[d, d];
        for (int k = 0; k < tests.Count; k++) found[tests[k].Cause, tests[k].Effect] = corrected[k] <= _level;
        for (int k = 0; k < tests.Count; k++)
        {
            var (cause, effect, _) = tests[k];
            double skill = skills[cause, effect], reverse = skills[effect, cause];
            if (!found[cause, effect] || (found[effect, cause] && reverse - skill > 0 && reverse - skill >= _asymmetry * reverse)) continue;
            graph.SetLink(cause, effect, 0, skill, corrected[k]);
        }

        return ReportLagged(graph);
    }

    /// <summary>The skill, the gain in skill and the p-value of every possible cause of a variable.</summary>
    private List<(int Cause, double Skill, double Gain, double P)> TestCausesOf(
        int effect, double[][] series, RecordingTransforms transforms, int shortest)
    {
        var results = new List<(int Cause, double Skill, double Gain, double P)>();
        double[] own = series[effect];
        if (own.All(value => value == own[0])) return results;

        int dimension = _dimension ?? BestDimension(own, shortest);
        if (shortest < dimension) return results;
        var times = TimesOf(own, own.Length, 1, dimension - 1);
        int n = times.Length;
        if (n < dimension + 3) return results;

        var distances = Distances(own, times, dimension);
        var everything = Enumerable.Range(0, n).ToArray();
        var full = Neighbours(distances, n, everything, dimension + 1);

        // The random choices of a variable depend only on the seed and its position.
        var random = RandomHelper.CreateSeededRandom(unchecked((_seed * 397) + effect));
        var few = new (int[] Index, double[] Weight)[_samples];
        for (int s = 0; s < _samples; s++) few[s] = Neighbours(distances, n, Choose(random, n, dimension + 2), dimension + 1);

        // Beyond the values that one state holds, as far as the shortest recording allows it.
        int smallestShift = Math.Max(1, Math.Min(dimension, shortest / 2));

        for (int cause = 0; cause < series.Length; cause++)
        {
            if (cause == effect) continue;
            double[] x = series[cause];
            var actual = Array.ConvertAll(times, t => x[t]);
            if (actual.All(value => value == actual[0]))
            {
                results.Add((cause, 0, 0, 1));
                continue;
            }

            double skill = Skill(full, actual);
            double average = 0;
            int asGood = 0, asReal = 0;
            foreach (var sample in few)
            {
                double other = Skill(sample, actual);
                average += other / _samples;
                if (other >= skill) asGood++;
            }

            for (int s = 0; s < _samples; s++)
            {
                var moved = transforms.ShiftInTime(x, smallestShift, random);
                if (Skill(full, Array.ConvertAll(times, t => moved[t])) >= skill) asReal++;
            }

            results.Add((cause, skill, skill - average, (1.0 + Math.Max(asGood, asReal)) / (_samples + 1)));
        }

        return results;
    }

    /// <summary>The number of past values, up to MaxLag + 1, with which a series predicts its own next value best.</summary>
    private int BestDimension(double[] own, int shortest)
    {
        int best = 1;
        double highest = double.NegativeInfinity;
        for (int dimension = 1; dimension <= MaxLag + 1 && dimension < shortest; dimension++)
        {
            // Every time but the last one of its recording: a time with one more earlier value, moved one step back.
            var times = Array.ConvertAll(TimesOf(own, own.Length, 1, dimension), t => t - 1);
            if (times.Length < dimension + 3) break;
            var neighbours = Neighbours(Distances(own, times, dimension), times.Length, Enumerable.Range(0, times.Length).ToArray(), dimension + 1);
            double skill = Skill(neighbours, Array.ConvertAll(times, t => own[t + 1]));
            if (!(skill > highest)) continue;
            (best, highest) = (dimension, skill);
        }

        return best;
    }

    /// <summary>The Euclidean distance between the last <paramref name="dimension"/> values at every two times.</summary>
    private static double[] Distances(double[] own, int[] times, int dimension)
    {
        int n = times.Length;
        var distances = new double[n * n];
        for (int a = 0; a < n; a++)
        {
            for (int b = 0; b < a; b++)
            {
                double squares = 0;
                for (int back = 0; back < dimension; back++)
                {
                    double difference = own[times[a] - back] - own[times[b] - back];
                    squares += difference * difference;
                }

                distances[(a * n) + b] = distances[(b * n) + a] = Math.Sqrt(squares);
            }
        }

        return distances;
    }

    /// <summary>For every time its <paramref name="count"/> nearest others among <paramref name="library"/>, and their weights.</summary>
    private static (int[] Index, double[] Weight) Neighbours(double[] distances, int n, int[] library, int count)
    {
        var index = new int[n * count];
        var weight = new double[n * count];
        var nearest = new double[count];
        for (int t = 0; t < n; t++)
        {
            int kept = 0, first = t * count;
            foreach (int other in library)
            {
                double distance = distances[(t * n) + other];
                if (other == t || (kept == count && distance >= nearest[count - 1])) continue;
                int place = kept < count ? kept++ : count - 1;
                for (; place > 0 && nearest[place - 1] > distance; place--)
                {
                    nearest[place] = nearest[place - 1];
                    index[first + place] = index[first + place - 1];
                }

                nearest[place] = distance;
                index[first + place] = other;
            }

            double total = 0;
            for (int k = 0; k < kept; k++)
            {
                // Times that match exactly share the weight.
                double relative = nearest[0] > 0 ? Math.Exp(-nearest[k] / nearest[0]) : nearest[k] > 0 ? 0 : 1;
                total += weight[first + k] = Math.Max(relative, SmallestWeight);
            }

            for (int k = 0; k < kept; k++) weight[first + k] /= total;
        }

        return (index, weight);
    }

    /// <summary>The correlation of the weighted averages over the neighbours with the actual values; 0 when either is constant.</summary>
    private static double Skill((int[] Index, double[] Weight) neighbours, double[] actual)
    {
        int n = actual.Length, count = neighbours.Index.Length / n;
        var estimate = new double[n];
        for (int k = 0; k < neighbours.Index.Length; k++) estimate[k / count] += neighbours.Weight[k] * actual[neighbours.Index[k]];
        double meanEstimate = estimate.Average(), meanActual = actual.Average();
        double product = 0, squaresEstimate = 0, squaresActual = 0;
        for (int t = 0; t < n; t++)
        {
            double e = estimate[t] - meanEstimate, a = actual[t] - meanActual;
            product += e * a;
            squaresEstimate += e * e;
            squaresActual += a * a;
        }

        double scale = Math.Sqrt(squaresEstimate) * Math.Sqrt(squaresActual);
        return scale > 0 ? product / scale : 0;
    }

    /// <summary><paramref name="count"/> different numbers below <paramref name="n"/>.</summary>
    private static int[] Choose(Random random, int n, int count)
    {
        var chosen = new HashSet<int>();
        while (chosen.Count < count) chosen.Add(random.Next(n));
        return chosen.OrderBy(k => k).ToArray();
    }
}
