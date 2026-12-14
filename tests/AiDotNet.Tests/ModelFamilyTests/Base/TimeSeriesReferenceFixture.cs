using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.Json;

namespace AiDotNet.Tests.ModelFamilyTests.Base;

/// <summary>
/// The time-series reference fixture (issue #2809): real public series with a stored train/holdout split and, for
/// each reference estimator, what one or more standard estimators of that model produce on it. Written by
/// <c>scripts/reference-fixtures/timeseries.py</c> (statsmodels, SciPy, scikit-learn at pinned versions); nothing
/// runs Python at test time.
/// </summary>
public static class TimeSeriesReferenceFixture
{
    private const string FileName = "timeseries_reference.json";

    private static readonly Lazy<JsonElement> Root = new(Load);

    /// <summary>The cases, keyed by the reference estimator a test class names.</summary>
    public static JsonElement Cases => Root.Value.GetProperty("cases");

    /// <summary>Whether the fixture has a case for <paramref name="reference"/>.</summary>
    public static bool Has(string reference) => Cases.TryGetProperty(reference, out _);

    /// <summary>The case for <paramref name="reference"/>.</summary>
    public static ReferenceCase Get(string reference)
    {
        if (!Cases.TryGetProperty(reference, out var element))
        {
            throw new KeyNotFoundException(
                $"No reference case '{reference}' in {FileName}. Add it to scripts/reference-fixtures/timeseries.py " +
                "and regenerate the fixture.");
        }

        return new ReferenceCase(reference, element);
    }

    private static JsonElement Load()
    {
        string relative = Path.Combine("ModelFamilyTests", "TimeSeries", "ReferenceData", FileName);
        string path = Path.Combine(AppContext.BaseDirectory, relative);
        if (!File.Exists(path))
        {
            var dir = new DirectoryInfo(AppContext.BaseDirectory);
            while (dir is not null && !File.Exists(Path.Combine(dir.FullName, "tests", "AiDotNet.Tests", relative)))
                dir = dir.Parent;
            path = Path.Combine(dir?.FullName ?? throw new FileNotFoundException(FileName), "tests", "AiDotNet.Tests", relative);
        }

        return JsonDocument.Parse(File.ReadAllText(path)).RootElement;
    }

    /// <summary>One reference case: a series, its split, and the alternatives a model may match.</summary>
    public sealed class ReferenceCase
    {
        private readonly JsonElement _e;

        internal ReferenceCase(string reference, JsonElement e)
        {
            Reference = reference;
            _e = e;
        }

        /// <summary>The reference estimator, as the test class names it.</summary>
        public string Reference { get; }

        /// <summary>univariate, exogenous, multivariate, decomposition or spectrum.</summary>
        public string Kind => _e.GetProperty("kind").GetString() ?? "univariate";

        /// <summary>Where the series comes from and how it is split.</summary>
        public string Dataset => _e.GetProperty("dataset").GetString() ?? "";

        /// <summary>The training series (univariate kinds).</summary>
        public double[] Train => Vector(_e.GetProperty("train"));

        /// <summary>The held-out continuation (univariate kinds).</summary>
        public double[] Holdout => Vector(_e.GetProperty("holdout"));

        /// <summary>The training series, one row per time (multivariate kind).</summary>
        public double[][] TrainRows => _e.GetProperty("train").EnumerateArray().Select(Vector).ToArray();

        /// <summary>The held-out continuation, one row per time (multivariate kind).</summary>
        public double[][] HoldoutRows => _e.GetProperty("holdout").EnumerateArray().Select(Vector).ToArray();

        /// <summary>The exogenous inputs over the training span, one row per time.</summary>
        public double[][] ExogTrain => _e.GetProperty("exog_train").EnumerateArray().Select(Vector).ToArray();

        /// <summary>The exogenous inputs over the holdout, one row per time.</summary>
        public double[][] ExogFuture => _e.GetProperty("exog_future").EnumerateArray().Select(Vector).ToArray();

        /// <summary>The number of forecast steps (rows of the holdout).</summary>
        public int Horizon => _e.GetProperty("holdout").GetArrayLength();

        /// <summary>An integer the case records for the model's configuration (e.g. an intervention start).</summary>
        public int Int(string name) => _e.GetProperty(name).GetInt32();

        /// <summary>The standard estimators the model may match, each with its outputs and fitted parameters.</summary>
        public IReadOnlyList<Alternative> Alternatives =>
            _e.GetProperty("alternatives").EnumerateArray().Select(a => new Alternative(a)).ToList();

        /// <summary>The standard deviation of each training variable (one for a univariate case).</summary>
        public double[] TrainStandardDeviations
        {
            get
            {
                if (Kind == "multivariate")
                {
                    var rows = TrainRows;
                    return Enumerable.Range(0, rows[0].Length).Select(j => Sd(rows.Select(r => r[j]).ToArray())).ToArray();
                }

                return new[] { Sd(Train) };
            }
        }

        private static double Sd(double[] v)
        {
            double mean = v.Average();
            return Math.Sqrt(v.Sum(x => (x - mean) * (x - mean)) / v.Length);
        }
    }

    /// <summary>One standard estimator's outputs on a case.</summary>
    public sealed class Alternative
    {
        private readonly JsonElement _e;

        internal Alternative(JsonElement e) => _e = e;

        /// <summary>The estimator's name.</summary>
        public string Estimator => _e.GetProperty("estimator").GetString() ?? "";

        /// <summary>A named output (forecast, trend, seasonal, resid, frequencies, power), or null.</summary>
        public double[]? Output(string name) =>
            _e.TryGetProperty(name, out var v) && v.ValueKind == JsonValueKind.Array ? Vector(v) : null;

        /// <summary>The allowed gap of an output, as a multiple of the training series' standard deviation.</summary>
        public double Tolerance => _e.GetProperty("tolerance").GetProperty("relative_to_train_sd").GetDouble();

        /// <summary>Why the output tolerance is not zero.</summary>
        public string ToleranceReason => _e.GetProperty("tolerance").GetProperty("reason").GetString() ?? "";

        /// <summary>
        /// The allowed gap of a fitted parameter: relative to max(1, |value|), or in standard errors. Null when the
        /// estimator records no parameters.
        /// </summary>
        public double? ParameterGap(string name, double expected)
        {
            if (!_e.TryGetProperty("param_tolerance", out var t)) return null;
            double value = t.GetProperty("value").GetDouble();
            if (t.GetProperty("kind").GetString() == "standard_errors")
            {
                double se = _e.GetProperty("param_se").TryGetProperty(name, out var s) ? s.GetDouble() : double.NaN;
                return double.IsNaN(se) ? null : value * se;
            }

            return value * Math.Max(1.0, Math.Abs(expected));
        }

        /// <summary>Why the parameter tolerance is not zero.</summary>
        public string ParameterToleranceReason =>
            _e.TryGetProperty("param_tolerance", out var t) ? t.GetProperty("reason").GetString() ?? "" : "";

        /// <summary>The fitted parameters, by statsmodels' names.</summary>
        public IReadOnlyDictionary<string, double> Parameters =>
            _e.TryGetProperty("params", out var p)
                ? p.EnumerateObject().ToDictionary(x => x.Name, x => x.Value.GetDouble())
                : new Dictionary<string, double>();
    }

    private static double[] Vector(JsonElement e) => e.EnumerateArray().Select(v => v.GetDouble()).ToArray();

    /// <summary>
    /// Compares a model's outputs with the case's alternatives: every element of every output the model gives
    /// must match the same element of at least one alternative within that alternative's tolerance (a multiple
    /// of <paramref name="scale"/>, the training series' standard deviation). Returns the
    /// failures, empty when the model matches.
    /// </summary>
    public static List<string> Compare(
        ReferenceCase reference, IReadOnlyDictionary<string, double[]> outputs, Func<string, int, double> scale)
    {
        var failures = new List<string>();
        var alternatives = reference.Alternatives;
        foreach (var output in outputs)
        {
            double[] actual = output.Value;
            var expected = alternatives.Select(a => a.Output(output.Key)).Where(v => v is not null).Cast<double[]>().ToList();
            if (expected.Count == 0)
            {
                failures.Add($"the fixture has no '{output.Key}' for this case");
                continue;
            }

            foreach (var e in expected)
            {
                if (e.Length != actual.Length)
                    failures.Add($"{output.Key}: {actual.Length} values, the reference has {e.Length}");
            }

            for (int i = 0; i < actual.Length; i++)
            {
                bool matched = false;
                foreach (var alt in alternatives)
                {
                    double[]? e = alt.Output(output.Key);
                    if (e is null || i >= e.Length) continue;
                    if (Math.Abs(actual[i] - e[i]) <= alt.Tolerance * scale(output.Key, i)) matched = true;
                }

                if (!matched)
                {
                    var sb = new StringBuilder();
                    sb.Append($"{output.Key}[{i}] = {actual[i]:G10} matches no reference:");
                    foreach (var alt in alternatives)
                    {
                        double[]? e = alt.Output(output.Key);
                        if (e is not null && i < e.Length)
                            sb.Append($" {e[i]:G10} +/- {alt.Tolerance * scale(output.Key, i):G3} ({alt.Estimator});");
                    }

                    failures.Add(sb.ToString());
                }
            }
        }

        return failures;
    }

    /// <summary>
    /// Compares a model's fitted parameters with the alternatives that record parameters: one of them must match
    /// every parameter the model exposes within its parameter tolerance. Returns the failures, empty when one
    /// matches.
    /// </summary>
    public static List<string> CompareParameters(ReferenceCase reference, IReadOnlyDictionary<string, double> parameters)
    {
        var report = new List<string>();
        foreach (var alt in reference.Alternatives)
        {
            var fitted = alt.Parameters;
            if (fitted.Count == 0) continue;
            var misses = new List<string>();
            foreach (var p in parameters)
            {
                if (!fitted.TryGetValue(p.Key, out double expected))
                {
                    misses.Add($"{p.Key}: the reference has no such parameter");
                    continue;
                }

                double? allowed = alt.ParameterGap(p.Key, expected);
                if (allowed is null)
                {
                    misses.Add($"{p.Key}: the reference records no tolerance for it");
                    continue;
                }

                if (!(Math.Abs(p.Value - expected) <= allowed.Value))
                    misses.Add($"{p.Key} = {p.Value:G10}, reference {expected:G10} +/- {allowed.Value:G3}");
            }

            if (misses.Count == 0) return new List<string>();
            report.Add($"{alt.Estimator} ({alt.ParameterToleranceReason}): " + string.Join("; ", misses));
        }

        if (report.Count == 0) report.Add("no reference estimator records fitted parameters for this case");
        return report;
    }
}

/// <summary>
/// A model with no reference fixture, allowed only when no reference library (statsmodels, sktime, scipy,
/// pmdarima, prophet, scikit-learn, ...) implements an equivalent algorithm.
/// </summary>
/// <param name="Reason">What was checked and why no library implements an equivalent algorithm.</param>
/// <param name="ExactAnswerTests">The test class that checks the model against an exact answer instead.</param>
public sealed record ReferenceExemption(string Reason, Type ExactAnswerTests);

/// <summary>
/// A model checked against its original implementation by a dedicated reference test (shared weights, recorded
/// outputs of the authors' code), instead of by the forecast fixture.
/// </summary>
/// <param name="Implementation">The reference implementation the fixture was recorded from.</param>
/// <param name="ReferenceTests">The test class holding that check.</param>
public sealed record ExternalReference(string Implementation, Type ReferenceTests);
