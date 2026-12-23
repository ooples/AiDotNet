using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using Newtonsoft.Json.Linq;

namespace AiDotNet.Tests.ModelDone;

/// <summary>
/// Compares how a model's weights start with the official model's start (tools/reference-data/_weight_start.py).
/// </summary>
/// <remarks>
/// <para>
/// Fixed values must be equal. For drawn values the allowed difference follows from how many were drawn: five standard
/// errors of the mean, the scale and the kurtosis (which tells uniform from normal). A small tensor alone proves little, so
/// the tensors that share a rule are also divided by their stated scale and judged together, over as many seeds as it takes
/// to know the scale to <see cref="ScaleLimit"/>.
/// </para>
/// <para>
/// The model's own weight loader says which value belongs to which official weight: it loads tensors that hold their own
/// numbering. Every official weight must be found and every weight of ours must belong to one.
/// </para>
/// </remarks>
internal sealed class WeightStartComparison
{
    /// <summary>How well the scale of each rule must be known: 2.5 percent.</summary>
    public const double ScaleLimit = 0.025;

    private const double StandardErrors = 5;
    private const int FirstTag = 1000;                       // above the 0 and 1 that weights start at

    private readonly List<Official> _official = new();
    private readonly List<string> _wrong = new();
    private readonly int _tags;

    private sealed class Official
    {
        public string Name = "";
        public int Start;
        public int Count;
        public bool Pretrained;
        public double[]? Fixed;                              // NaN where the value is drawn
        public string? Rule;
        public double Mean, Std, Kurtosis, Draws;
        public Statistics Drawn = new();
        public double[] Last = Array.Empty<double>();
    }

    private sealed class Statistics
    {
        private double _sum, _squares, _fourth;

        public double Count { get; private set; }

        public void Add(double z)
        {
            Count++;
            _sum += z;
            _squares += z * z;
            _fourth += z * z * z * z;
        }

        public double Mean => _sum / Count;
        public double Scale => Math.Sqrt(_squares / Count);
        public double Kurtosis => _fourth / Count / Math.Pow(_squares / Count, 2);
    }

    /// <param name="start">The fixture's <c>weights</c> (name to description) and <c>pretrained</c> (name to shape: weights the
    /// official training loads and freezes, which have no start of their own).</param>
    public WeightStartComparison(JObject start)
    {
        int next = FirstTag;
        void Add(Official official, JToken shape)
        {
            official.Count = shape.Aggregate(1, (product, size) => product * (int)size);
            official.Start = next;
            next += official.Count;
            _official.Add(official);
        }

        foreach (var property in ((JObject)TrainingStepComparison.At(start, "weights")).Properties())
        {
            var (official, value) = (new Official { Name = property.Name }, property.Value);
            Add(official, TrainingStepComparison.At(value, "shape"));
            if (value["value"] is { } constant) official.Fixed = Enumerable.Repeat((double)constant, official.Count).ToArray();
            else if (value["values"] is { } values) official.Fixed = TrainingStepComparison.Values(values);
            else
            {
                official.Rule = TrainingStepComparison.At(value, "rule").ToString();
                official.Mean = (double)TrainingStepComparison.At(value, "mean");
                official.Std = (double)TrainingStepComparison.At(value, "std");
                official.Kurtosis = (double)TrainingStepComparison.At(value, "kurtosis");
                official.Draws = (double)TrainingStepComparison.At(value, "draws");
                official.Fixed = Enumerable.Repeat(double.NaN, official.Count).ToArray();
                int width = official.Count / (int)TrainingStepComparison.At(TrainingStepComparison.At(value, "shape"), 0);
                foreach (var row in ((JObject?)value["fixedRows"])?.Properties() ?? Enumerable.Empty<JProperty>())
                    for (int i = 0; i < width; i++) official.Fixed[int.Parse(row.Name, CultureInfo.InvariantCulture) * width + i] = (double)row.Value;
            }

            if (official.Fixed.Length != official.Count) _wrong.Add($"{official.Name}: the fixture's values do not fit its shape");
        }

        foreach (var property in ((JObject?)start["pretrained"])?.Properties() ?? Enumerable.Empty<JProperty>())
            Add(new Official { Name = property.Name, Pretrained = true }, property.Value);
        _tags = next;
    }

    /// <summary>What did not match.</summary>
    public IReadOnlyList<string> Failures => _wrong;

    /// <summary>Builds the model with one seed after another and compares.</summary>
    /// <param name="build">A model of the given seed, as its constructor leaves it: its weights, always in the same order.</param>
    /// <param name="load">A model that loaded its weights from the given source (official name to values in PyTorch's order;
    /// null for a name the fixture lacks): its weights in the order of <paramref name="build"/>.</param>
    /// <param name="maximumSeeds">Where to give up when a rule has too few values.</param>
    public void Run(Func<int, IReadOnlyList<Tensor<double>>> build, Func<Func<string, double[]?>, IReadOnlyList<Tensor<double>>> load,
        int maximumSeeds = 200)
    {
        var byName = _official.ToDictionary(o => o.Name, StringComparer.Ordinal);
        var places = Locate(load(name => byName.TryGetValue(name, out var o)
            ? Enumerable.Range(o.Start, o.Count).Select(tag => (double)tag).ToArray() : null));
        if (_wrong.Count > 0) return;

        var groups = _official.Where(o => o.Rule is not null).GroupBy(o => o.Rule ?? "").ToDictionary(g => g.Key, _ => new Statistics());
        if (groups.Count > 0 && maximumSeeds < 2)
        {
            _wrong.Add("Drawn weights need at least two seeds to check for repeated values.");
            return;
        }
        for (int seed = 1; seed <= maximumSeeds && _wrong.Count == 0; seed++)
        {
            Read(build(seed), places, groups, seed);
            if (groups.Count == 0 || (seed >= 2 && groups.All(g => ScaleError(g.Value.Count, KurtosisOf(g.Key)) <= ScaleLimit))) break;
        }

        if (_wrong.Count > 0) return;
        foreach (var o in _official.Where(o => o.Rule is not null)) Judge(o.Name, o.Drawn, o.Kurtosis, o.Draws, judgeKind: false);
        foreach (var group in groups)
        {
            double kurtosis = KurtosisOf(group.Key);
            if (ScaleError(group.Value.Count, kurtosis) > ScaleLimit)
                _wrong.Add($"{group.Key}: {group.Value.Count} values are too few to know its scale to {ScaleLimit:P1}");
            Judge(group.Key, group.Value, kurtosis, _official.Where(o => o.Rule == group.Key).Sum(o => o.Draws), judgeKind: true);
        }
    }

    private double KurtosisOf(string rule) => _official.First(o => o.Rule == rule).Kurtosis;

    private static double ScaleError(double count, double kurtosis) => StandardErrors * Math.Sqrt((kurtosis - 1) / (4 * count));

    private void Judge(string what, Statistics drawn, double kurtosis, double officialDraws, bool judgeKind)
    {
        double effective = 1 / (1 / drawn.Count + 1 / officialDraws);
        void Near(string quantity, double expected, double actual, double limit)
        {
            if (!(Math.Abs(actual - expected) <= limit))
                _wrong.Add(string.Format(CultureInfo.InvariantCulture, "{0}: {1} {2:G4}, expected {3:G4} within {4:G2} ({5} values, in units of the official scale)",
                    what, quantity, actual, expected, limit, drawn.Count));
        }

        Near("mean", 0, drawn.Mean, StandardErrors / Math.Sqrt(effective));
        Near("scale", 1, drawn.Scale, ScaleError(effective, kurtosis));
        if (judgeKind) Near("kurtosis (1.8 uniform, 3 normal)", kurtosis, drawn.Kurtosis, StandardErrors * Math.Sqrt(24 / drawn.Count));
    }

    /// <summary>For each weight value of ours, the tag of the official value it holds.</summary>
    private int[][] Locate(IReadOnlyList<Tensor<double>> parameters)
    {
        var found = new bool[_tags];
        var places = new int[parameters.Count][];
        for (int p = 0; p < parameters.Count; p++)
        {
            var values = parameters[p].ToArray();
            places[p] = new int[values.Length];
            int foreign = 0;
            for (int i = 0; i < values.Length; i++)
            {
                if (values[i] >= FirstTag && values[i] < _tags && values[i] == Math.Floor(values[i])) found[places[p][i] = (int)values[i]] = true;
                else foreign++;
            }

            if (foreign > 0) _wrong.Add($"our weight {p} [{string.Join(", ", parameters[p].Shape.ToArray())}]: {foreign} of {values.Length} values belong to no official weight");
        }

        foreach (var o in _official.Where(o => !o.Pretrained))
        {
            int lost = Enumerable.Range(o.Start, o.Count).Count(tag => !found[tag]);
            if (lost > 0) _wrong.Add($"{o.Name}: {lost} of {o.Count} values are nowhere in our model");
        }

        return places;
    }

    private void Read(IReadOnlyList<Tensor<double>> parameters, int[][] places, Dictionary<string, Statistics> groups, int seed)
    {
        if (parameters.Count != places.Length)
        {
            _wrong.Add($"seed {seed}: {parameters.Count} weights, but {places.Length} after loading");
            return;
        }

        var values = new double[_tags];
        var seen = new bool[_tags];
        for (int p = 0; p < parameters.Count; p++)
        {
            var ours = parameters[p].ToArray();
            if (ours.Length != places[p].Length)
            {
                _wrong.Add($"seed {seed}: our weight {p} has {ours.Length} values, but {places[p].Length} after loading");
                return;
            }

            for (int i = 0; i < ours.Length; i++)
            {
                int tag = places[p][i];
                // Two weights of ours that hold one official weight are tied, so they must start equal.
                if (seen[tag] && !values[tag].Equals(ours[i]))
                {
                    _wrong.Add($"our weight {p} starts apart from the weight it is tied to");
                    break;
                }

                seen[tag] = true;
                values[tag] = ours[i];
            }
        }

        var starts = new Dictionary<string, string>(StringComparer.Ordinal);
        foreach (var o in _official.Where(o => !o.Pretrained))
        {
            var current = new List<double>();
            var stated = o.Fixed ?? Array.Empty<double>();
            int differ = 0;
            for (int i = 0; i < o.Count; i++)
            {
                double value = values[o.Start + i];
                if (double.IsNaN(stated[i])) current.Add(value);
                else if (!(Math.Abs(value - stated[i]) <= 1e-7 * Math.Max(1, Math.Abs(stated[i])))) differ++;
            }

            if (differ > 0) _wrong.Add($"{o.Name}: {differ} of {o.Count} values do not start at the official fixed value");
            if (o.Rule is null) continue;
            foreach (double value in current)
            {
                double z = (value - o.Mean) / o.Std;
                o.Drawn.Add(z);
                groups[o.Rule].Add(z);
            }

            // Repeated draws would count as evidence without being any.
            if (current.SequenceEqual(o.Last)) _wrong.Add($"{o.Name}: the same values for two seeds");
            o.Last = current.ToArray();
            if (current.Count < 4) continue;
            string first = string.Join(" ", current.Take(4).Select(v => v.ToString("R", CultureInfo.InvariantCulture)));
            if (starts.TryGetValue(first, out var other)) _wrong.Add($"{o.Name} and {other} start with the same values");
            starts[first] = o.Name;
        }
    }
}
