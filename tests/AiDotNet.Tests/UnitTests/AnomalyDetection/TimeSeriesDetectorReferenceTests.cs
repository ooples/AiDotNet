using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Text.Json;
using AiDotNet.AnomalyDetection;
using AiDotNet.AnomalyDetection.TimeSeries;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.UnitTests.TimeSeries;
using Xunit;

namespace AiDotNet.Tests.UnitTests.AnomalyDetection;

/// <summary>
/// The time-series anomaly detectors (AiDotNet.AnomalyDetection.TimeSeries) against independent references
/// (scripts/reference-fixtures/timeseries_detectors.py: pandas, statsmodels, scipy and numpy on real public series).
/// Each referenced detector is fitted on a whole series and must reproduce the reference's scores within the case's
/// stored tolerance (a multiple of the series' population standard deviation, stored with its reason) and its labels
/// exactly. A detector no library in the pinned environment implements carries a written exemption naming what is
/// checked instead and the exact-answer test class that checks it; the coverage gate holds every detector in the
/// namespace to one or the other.
/// </summary>
public class TimeSeriesDetectorReferenceTests
{
    private const string DetectorNamespace = "AiDotNet.AnomalyDetection.TimeSeries";

    /// <summary>The fixture case each referenced detector is checked against (generic type definitions).</summary>
    private static readonly Dictionary<Type, string> ReferenceCases = new()
    {
        [typeof(MovingAverageDetector<>)] = "pandas rolling(window=10).shift(1) z-score",
        [typeof(STLDetector<>)] = "statsmodels STL(period=12, seasonal=7, trend=23) residual z-score",
        [typeof(SeasonalHybridESDDetector<>)] = "S-H-ESD (statsmodels STL periodic robust, scipy.stats.t generalized ESD)",
        [typeof(MatrixProfileDetector<>)] = "matrix profile (numpy brute force, m=12, exclusion zone 3)",
        [typeof(ARIMADetector<>)] = "ARIMA(1,0,1) conditional sum of squares residual z-score (scipy least_squares)",
    };

    /// <summary>A detector with no reference in the pinned environment: why, and the class whose tests check it.</summary>
    private sealed record Exemption(string Reason, Type ExactAnswerTests);

    private static readonly Dictionary<Type, Exemption> Exemptions = new()
    {
        [typeof(SpectralResidualDetector<>)] = new(
            "No library in the pinned reference environment (statsmodels, scipy, scikit-learn, numpy, pandas) " +
            "implements the spectral-residual saliency map of Ren et al. (2019); Microsoft's msanomalydetector, its " +
            "reference code, is not a maintained package. Checked instead: the saliency map on short series against " +
            "the paper's formula evaluated in the test with a direct O(n^2) DFT and inverse DFT.",
            typeof(SpectralResidualDetectorExactAnswerTests)),
        [typeof(LSTMDetector<>)] = new(
            "An LSTM one-step forecaster whose squared forecast error is the anomaly score (Malhotra et al. 2015) is " +
            "implemented by no library in the pinned reference environment (no torch; statsmodels, scipy and " +
            "scikit-learn have no LSTM), and its random initialisation cannot be reproduced elsewhere. Checked " +
            "instead: the closed-form parts - scores without a full window are the squared standardised distance " +
            "from the training mean, and the contamination rule flags the expected count.",
            typeof(LSTMDetectorExactAnswerTests)),
        [typeof(NBEATSDetector<>)] = new(
            "An N-BEATS one-step forecaster whose squared forecast error is the anomaly score is implemented by no " +
            "library in the pinned reference environment (no torch, darts or neuralforecast), and its random " +
            "initialisation cannot be reproduced elsewhere. Checked instead: exact scores where the network's " +
            "output is known in closed form (a constant training series makes every block's input, and so its " +
            "forecast, zero; a spike then scores its squared size) and the zero score of points without a full " +
            "lookback.",
            typeof(NBEATSDetectorExactAnswerTests)),
        [typeof(AnomalyTransformerDetector<>)] = new(
            "The Anomaly Transformer (Xu et al. 2022) is implemented by no library in the pinned reference " +
            "environment (no torch; its authors' code needs it), and its random initialisation cannot be reproduced " +
            "elsewhere. Checked instead: the closed-form score of points no window covers, norm (1 + norm) with norm " +
            "the standardised distance from the training mean, and the contamination rule's anomaly count.",
            typeof(AnomalyTransformerDetectorExactAnswerTests)),
    };

    [Fact]
    public void MovingAverageDetector_MatchesReference()
    {
        var c = Case(typeof(MovingAverageDetector<>));
        AssertMatches(c, new MovingAverageDetector<double>(windowSize: c.Int("window"), stdThreshold: c.Double("std_threshold")));
    }

    /// <summary>
    /// Issue #3010: the scored point was inside its own window, which bounds the score by sqrt(w - 1) (4.359 at w = 20
    /// for a spike of any size). Against the previous 20 values (pandas rolling(20).mean().shift(1) and
    /// rolling(20).std().shift(1), scratch script ma_spike.py) a spike of 1e6 on sin(2 pi t / 25) scores 1.33e6, and
    /// StdThreshold is the threshold.
    /// </summary>
    [Fact]
    public void MovingAverageDetector_ScoresASpikeAgainstItsPreviousWindow()
    {
        var x = new Matrix<double>(200, 1);
        for (int t = 0; t < 200; t++) x[t, 0] = Math.Sin(2 * Math.PI * t / 25);
        x[150, 0] += 1e6;

        var detector = new MovingAverageDetector<double>(windowSize: 20, stdThreshold: 3);
        detector.Fit(x);
        var scores = detector.ScoreAnomalies(x);
        Assert.Equal(1328257.1971476742, scores[150], 1328257.1971476742 * 1e-9);
        Assert.Equal(0.22360492993028905, scores[151], 1e-6);
        Assert.Equal(0.0, scores[19]);
        Assert.Equal(3.0, detector.Threshold);

        // StdThreshold sets the threshold: with 1e7 standard deviations the spike is no longer an anomaly.
        var lenient = new MovingAverageDetector<double>(windowSize: 20, stdThreshold: 1e7);
        lenient.Fit(x);
        Assert.Equal(-1.0, detector.Predict(x)[150]);
        Assert.Equal(1.0, lenient.Predict(x)[150]);
    }

    [Fact]
    public void STLDetector_MatchesReference()
    {
        var c = Case(typeof(STLDetector<>));
        AssertMatches(c, new STLDetector<double>(seasonLength: c.Int("period"), trendSmoothness: c.Int("trend")));
    }

    [Fact]
    public void SeasonalHybridESDDetector_MatchesReference()
    {
        // Twitter's defaults: alpha 0.05, at most 10% of the series.
        var c = Case(typeof(SeasonalHybridESDDetector<>));
        var detector = new SeasonalHybridESDDetector<double>(seasonLength: c.Int("period"), alpha: c.Double("alpha"));
        AssertMatches(c, detector);
        Assert.Equal(c.Int("anomaly_count"), detector.AnomalyCount);
    }

    [Fact]
    public void MatrixProfileDetector_MatchesReference()
    {
        var c = Case(typeof(MatrixProfileDetector<>));
        AssertMatches(c, new MatrixProfileDetector<double>(subsequenceLength: c.Int("subsequence_length"),
            exclusionZone: c.Int("exclusion_zone")));
    }

    [Fact]
    public void ARIMADetector_MatchesReference()
    {
        var c = Case(typeof(ARIMADetector<>));
        AssertMatches(c, new ARIMADetector<double>(p: c.Int("p"), d: c.Int("d"), q: c.Int("q")));
    }

    /// <summary>
    /// Every concrete detector in the namespace has a reference test or a written exemption whose exact-answer class
    /// has tests, and every stored case is checked by a reference test.
    /// </summary>
    [Fact]
    public void EveryTimeSeriesDetector_HasAReferenceOrAnExemption()
    {
        var failures = new List<string>();
        var detectors = Detectors();
        Assert.NotEmpty(detectors);

        foreach (var type in detectors)
        {
            bool referenced = ReferenceCases.ContainsKey(type), exempt = Exemptions.ContainsKey(type);
            if (!referenced && !exempt)
                failures.Add($"{Name(type)} has no reference test and no exemption");
            if (referenced && exempt)
                failures.Add($"{Name(type)} has both a reference test and an exemption");
        }

        foreach (var type in ReferenceCases.Keys.Concat(Exemptions.Keys).Where(t => !detectors.Contains(t)))
            failures.Add($"{Name(type)} is listed but is not a concrete detector in {DetectorNamespace}");

        foreach (var entry in Exemptions)
        {
            if (string.IsNullOrWhiteSpace(entry.Value.Reason))
                failures.Add($"{Name(entry.Key)}'s exemption gives no reason");
            if (!entry.Value.ExactAnswerTests.GetMethods(BindingFlags.Public | BindingFlags.Instance)
                    .Any(m => m.IsDefined(typeof(FactAttribute), inherit: true)))
                failures.Add($"{Name(entry.Key)}'s exemption names {entry.Value.ExactAnswerTests.Name}, which has no [Fact]");
        }

        var cases = Cases();
        foreach (var entry in ReferenceCases)
        {
            string test = Name(entry.Key) + "_MatchesReference";
            var method = typeof(TimeSeriesDetectorReferenceTests).GetMethod(test, BindingFlags.Public | BindingFlags.Instance);
            if (method is null || !method.IsDefined(typeof(FactAttribute), inherit: true))
                failures.Add($"{Name(entry.Key)} has a reference case but no [Fact] {test}");
            if (!cases.TryGetValue(entry.Value, out var stored))
                failures.Add($"{Name(entry.Key)}'s case '{entry.Value}' is not in the fixture");
            else if (stored.GetProperty("detector").GetString() != Name(entry.Key))
                failures.Add($"case '{entry.Value}' is for {stored.GetProperty("detector").GetString()}, not {Name(entry.Key)}");
        }

        foreach (var name in cases.Keys.Where(n => !ReferenceCases.ContainsValue(n)))
            failures.Add($"the fixture's case '{name}' is checked by no reference test");

        Assert.True(failures.Count == 0, string.Join("\n", failures));
    }

    private static void AssertMatches(ReferenceCase reference, AnomalyDetectorBase<double> detector)
    {
        double[] series = reference.Series;
        var x = new Matrix<double>(series.Length, 1);
        for (int i = 0; i < series.Length; i++) x[i, 0] = series[i];
        detector.Fit(x);
        double[] scores = detector.ScoreAnomalies(x).ToArray();
        double[] labels = detector.Predict(x).ToArray();

        double mean = series.Average();
        double sd = Math.Sqrt(series.Sum(v => (v - mean) * (v - mean)) / series.Length);
        double tolerance = reference.Tolerance * sd;

        var failures = new List<string>();
        if (scores.Length != reference.Score.Length)
            failures.Add($"{scores.Length} scores, the reference has {reference.Score.Length}");
        if (labels.Length != reference.Labels.Length)
            failures.Add($"{labels.Length} labels, the reference has {reference.Labels.Length}");
        for (int i = 0; i < Math.Min(scores.Length, reference.Score.Length); i++)
        {
            if (!(Math.Abs(scores[i] - reference.Score[i]) <= tolerance))
                failures.Add($"score[{i}] = {scores[i]:G12}, reference {reference.Score[i]:G12} +/- {tolerance:G3}");
        }

        for (int i = 0; i < Math.Min(labels.Length, reference.Labels.Length); i++)
        {
            if (labels[i] != reference.Labels[i])
                failures.Add($"label[{i}] = {labels[i]}, reference {reference.Labels[i]}");
        }

        Assert.True(failures.Count == 0,
            $"{detector.GetType().Name} does not match '{reference.Name}' ({reference.Reference}) on {reference.Dataset}. " +
            $"Tolerance {reference.Tolerance} x series sd ({reference.ToleranceReason})\n" +
            string.Join("\n", failures.Take(30)));
    }

    private static List<Type> Detectors()
    {
        Type[] types;
        try { types = typeof(AnomalyDetectorBase<>).Assembly.GetTypes(); }
        catch (ReflectionTypeLoadException e) { types = e.Types.Where(t => t is not null).Cast<Type>().ToArray(); }

        return types
            .Where(t => t.IsClass && !t.IsAbstract && t.Namespace == DetectorNamespace && DerivesFromDetectorBase(t))
            .Select(t => t.IsGenericType ? t.GetGenericTypeDefinition() : t)
            .Distinct()
            .OrderBy(t => t.FullName, StringComparer.Ordinal)
            .ToList();
    }

    private static bool DerivesFromDetectorBase(Type type)
    {
        for (var t = type.BaseType; t is not null; t = t.BaseType)
        {
            if (t.IsGenericType && t.GetGenericTypeDefinition() == typeof(AnomalyDetectorBase<>)) return true;
        }

        return false;
    }

    private static string Name(Type type)
    {
        int tick = type.Name.IndexOf('`');
        return tick < 0 ? type.Name : type.Name.Substring(0, tick);
    }

    // ---------------- the fixture ----------------

    private static ReferenceCase Case(Type detector)
    {
        string name = ReferenceCases[detector];
        Assert.True(Cases().TryGetValue(name, out var element), $"the fixture has no case '{name}'");
        return new ReferenceCase(name, element);
    }

    private static Dictionary<string, JsonElement>? _cases;

    private static Dictionary<string, JsonElement> Cases()
    {
        if (_cases is not null) return _cases;
        var cases = new Dictionary<string, JsonElement>(StringComparer.Ordinal);
        foreach (var property in Load().GetProperty("cases").EnumerateObject()) cases[property.Name] = property.Value;
        _cases = cases;
        return cases;
    }

    private static JsonElement Load()
    {
        const string name = "timeseries_detector_reference.json";
        string relative = Path.Combine("UnitTests", "AnomalyDetection", "ReferenceData", name);
        string path = Path.Combine(AppContext.BaseDirectory, relative);
        if (!File.Exists(path))
        {
            var dir = new DirectoryInfo(AppContext.BaseDirectory);
            while (dir is not null && !File.Exists(Path.Combine(dir.FullName, "tests", "AiDotNet.Tests", relative))) dir = dir.Parent;
            path = Path.Combine(dir?.FullName ?? throw new FileNotFoundException(name), "tests", "AiDotNet.Tests", relative);
        }

        return JsonDocument.Parse(File.ReadAllText(path)).RootElement.Clone();
    }

    /// <summary>One stored case: a series, the detector's parameters, the reference scores and labels.</summary>
    private sealed class ReferenceCase
    {
        private readonly JsonElement _e;

        public ReferenceCase(string name, JsonElement e)
        {
            Name = name;
            _e = e;
        }

        public string Name { get; }
        public string Dataset => _e.GetProperty("dataset").GetString() ?? "";
        public string Reference => _e.GetProperty("reference").GetString() ?? "";
        public double[] Series => Doubles("series");
        public double[] Score => Doubles("score");
        public double[] Labels => Doubles("labels");
        public double Tolerance => _e.GetProperty("tolerance").GetProperty("relative_to_series_sd").GetDouble();
        public string ToleranceReason => _e.GetProperty("tolerance").GetProperty("reason").GetString() ?? "";
        public int Int(string parameter) => _e.GetProperty("parameters").GetProperty(parameter).GetInt32();
        public double Double(string parameter) => _e.GetProperty("parameters").GetProperty(parameter).GetDouble();

        private double[] Doubles(string property) => _e.GetProperty(property).EnumerateArray().Select(v => v.GetDouble()).ToArray();
    }

    [Fact]
    public void MovingAverage_ScoresPerCall_ACallWithAtMostWindowSizeRowsScoresZero()
    {
        // Scoring is per call: a call's windows come from its own rows only, so a call with at most windowSize rows
        // has no point with a full history and scores every row 0, even a huge spike.
        const int window = 20;
        var series = new Matrix<double>(200, 1);
        for (int t = 0; t < 200; t++) series[t, 0] = Math.Sin(2 * Math.PI * t / 25.0);
        var detector = new MovingAverageDetector<double>(windowSize: window, stdThreshold: 3);
        detector.Fit(series);

        foreach (int rows in new[] { 2, 5, window })
        {
            var chunk = new Matrix<double>(rows, 1);
            for (int t = 0; t < rows; t++) chunk[t, 0] = series[t, 0];
            chunk[rows - 1, 0] = 1e6;
            Assert.All(detector.ScoreAnomalies(chunk).ToArray(), score => Assert.Equal(0.0, score));
        }

        // One more row gives the last point a full window, and the spike scores.
        var longer = new Matrix<double>(window + 1, 1);
        for (int t = 0; t <= window; t++) longer[t, 0] = series[t, 0];
        longer[window, 0] = 1e6;
        Assert.True(detector.ScoreAnomalies(longer)[window] > 3);
    }
}
