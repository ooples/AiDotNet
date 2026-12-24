using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using AiDotNet.ComputerVision.Weights;
using AiDotNet.Tensors.Engines.Autodiff;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.ModelDone;

/// <summary>
/// Compares a model's gradients and weight updates, tensor by tensor, with a fixture written by one of
/// tools/reference-data's training references, and passes them on to <see cref="ModelDoneEvidence"/>.
/// </summary>
/// <remarks>
/// The model must hold the reference's weights when this is created: each tensor is found by its values, so a layer that
/// stores a matrix transposed needs no mapping. The fixture stores a digest per tensor (<see cref="Digest"/>), which
/// keeps it small and still changes when any one value does.
/// </remarks>
internal sealed class TrainingStepComparison
{
    private readonly ModelDoneEvidence _evidence;
    private readonly List<Trained> _trained;
    private readonly HashSet<string> _zeroGradient;
    private readonly List<string> _wrong = new();

    private sealed class Trained
    {
        public Trained(string name, Tensor<double> tensor, int rows, int columns, bool transposed)
        {
            Name = name;
            Tensor = tensor;
            Rows = rows;
            Columns = columns;
            Transposed = transposed;
        }

        public string Name { get; }
        public Tensor<double> Tensor { get; }
        public int Rows { get; }
        public int Columns { get; }
        public bool Transposed { get; }
        public double[] InTorchOrder(double[] values) => Transposed ? Transpose(values, Rows, Columns) : values;
    }

    /// <param name="evidence">Receives every comparison.</param>
    /// <param name="parameters">The model's tensors; those the reference does not name are ignored.</param>
    /// <param name="loaded">The weights just loaded, in PyTorch's order, by their names in the fixture.</param>
    /// <param name="zeroGradient">Tensors whose gradient is zero but for rounding, which the fixture stores without values.</param>
    public TrainingStepComparison(ModelDoneEvidence evidence, IEnumerable<Tensor<double>> parameters,
        IReadOnlyDictionary<string, (double[] Values, int[] Shape)> loaded, IEnumerable<string>? zeroGradient = null)
    {
        _evidence = evidence;
        _zeroGradient = new HashSet<string>(zeroGradient ?? Enumerable.Empty<string>());
        _trained = Match(parameters.ToList(), loaded);
    }

    /// <summary>The matched tensors whose name starts with <paramref name="prefix"/>.</summary>
    public IReadOnlyList<Tensor<double>> Tensors(string prefix = "") =>
        _trained.Where(t => t.Name.StartsWith(prefix, StringComparison.Ordinal)).Select(t => t.Tensor).ToList();

    /// <summary>Two projections, the norm and two values (_fixture.digest).</summary>
    public static double[] Digest(double[] v)
    {
        double cos = 0, sin = 0, squares = 0;
        for (int i = 0; i < v.Length; i++)
        {
            cos += v[i] * Math.Cos(i + 1);
            sin += v[i] * Math.Sin(2 * i + 1);
            squares += v[i] * v[i];
        }

        return new[] { cos, sin, Math.Sqrt(squares), v[0], v[v.Length / 2] };
    }

    /// <summary>Compares the gradients of <paramref name="objective"/>. A tensor the fixture leaves out must have none.</summary>
    /// <returns>The objective's value.</returns>
    public double Gradients(JToken expected, Func<Tensor<double>> objective, string prefix = "")
    {
        var owned = _trained.Where(t => t.Name.StartsWith(prefix, StringComparison.Ordinal)).ToList();
        using var tape = new GradientTape<double>();
        var loss = objective();
        var computed = tape.ComputeGradients(loss, sources: owned.Select(t => t.Tensor).ToList());
        var gradients = owned.ToDictionary(t => t.Name,
            t => computed.TryGetValue(t.Tensor, out var gradient) && gradient is not null ? gradient.ToArray() : new double[t.Tensor.Length]);
        Compare("gradients", "gradient", owned, expected, t => gradients[t.Name]);
        foreach (var tensor in owned.Where(t => _zeroGradient.Contains(t.Name)))
            Limit(gradients[tensor.Name], 1e-12, $"gradient of {tensor.Name}, which the reference leaves at zero");
        return loss[0];
    }

    /// <summary>Compares gradients the model computed itself. A tensor the fixture leaves out must have none.</summary>
    public void Gradients(JToken expected, IReadOnlyDictionary<Tensor<double>, Tensor<double>> computed, string what) =>
        Compare("gradients", what, _trained, expected,
            t => computed.TryGetValue(t.Tensor, out var gradient) ? gradient.ToArray() : new double[t.Tensor.Length]);

    /// <summary>Compares how far <paramref name="update"/> moves every matched tensor, in units of <paramref name="rate"/>.
    /// A tensor the fixture leaves out must not move.</summary>
    /// <returns>What <paramref name="update"/> returned.</returns>
    public double Update(JToken expected, double rate, string what, Func<double> update)
    {
        var before = _trained.ToDictionary(t => t.Name, t => t.Tensor.ToArray());
        double loss = update();
        double[] Change(Trained t) => t.Tensor.ToArray().Zip(before[t.Name], (after, old) => (after - old) / rate).ToArray();
        Compare("weights", what, _trained, expected, Change);
        // Adam turns the rounding left in these gradients (below 1e-12) into at most 1e-12 / epsilon of a step.
        foreach (var tensor in _trained.Where(t => _zeroGradient.Contains(t.Name)))
            Limit(Change(tensor), 1e-3, $"{what} of {tensor.Name}, which the reference leaves in place");
        return loss;
    }

    /// <summary>Fails, naming every tensor that differed. The caller then completes the evidence.</summary>
    public void Check() => Assert.True(_wrong.Count == 0, $"{_wrong.Count} tensors differ:\n  " + string.Join("\n  ", _wrong.Take(40)));

    private void Compare(string quantity, string what, IReadOnlyList<Trained> tensors, JToken expected, Func<Trained, double[]> values)
    {
        var reference = new List<double>();
        var model = new List<double>();
        foreach (var tensor in tensors.Where(t => !_zeroGradient.Contains(t.Name)))
        {
            var ours = Digest(tensor.InTorchOrder(values(tensor)));
            var stored = expected[tensor.Name] is { } token ? Values(token) : new double[ours.Length];
            Assert.Equal(ours.Length, stored.Length);
            reference.AddRange(stored);
            model.AddRange(ours);
            double error = stored.Zip(ours, (a, b) => Math.Abs(a - b) / Math.Max(1, Math.Abs(a))).Max();
            if (!(error <= ModelDoneEvidence.Tolerance))
                _wrong.Add(string.Format(CultureInfo.InvariantCulture, "{0} of {1}: {2:R}", what, tensor.Name, error));
        }

        // A fixture naming a tensor the model does not have would otherwise go unnoticed.
        var known = new HashSet<string>(tensors.Select(t => t.Name));
        _wrong.AddRange(((JObject)expected).Properties().Where(p => !known.Contains(p.Name))
            .Select(p => $"{what} of {p.Name}: the model has no such tensor"));
        _evidence.Compare(quantity, reference, model);
    }

    private void Limit(double[] values, double limit, string what)
    {
        double largest = values.Max(v => Math.Abs(v));
        if (!(largest < limit)) _wrong.Add(string.Format(CultureInfo.InvariantCulture, "{0}: {1:R}", what, largest));
    }

    private static double[] Transpose(double[] values, int rows, int columns)
    {
        var result = new double[values.Length];
        for (int r = 0; r < rows; r++)
            for (int c = 0; c < columns; c++) result[r * columns + c] = values[c * rows + r];
        return result;
    }

    private static List<Trained> Match(List<Tensor<double>> parameters, IReadOnlyDictionary<string, (double[] Values, int[] Shape)> loaded)
    {
        var result = new List<Trained>();
        foreach (var name in loaded.Keys.OrderBy(k => k, StringComparer.Ordinal))
        {
            var (values, shape) = loaded[name];
            // A convolution's kernel may be stored as a matrix of its outputs by everything else.
            int rows = shape.Length > 1 ? shape[0] : 1, columns = rows > 0 ? values.Length / rows : 0;
            bool matrix = rows > 1 && columns > 1;
            var found = new List<Trained>();
            foreach (var parameter in parameters.Where(p => p.Length == values.Length && p.Length > 0 && p[0] == values[0]))
            {
                var ours = parameter.ToArray();
                if (ours.SequenceEqual(values)) found.Add(new Trained(name, parameter, 1, ours.Length, transposed: false));
                else if (matrix && Transpose(ours, rows, columns).SequenceEqual(values))
                    found.Add(new Trained(name, parameter, rows, columns, transposed: true));
            }

            Assert.True(found.Count == 1, $"{name} matches {found.Count} of the model's tensors.");
            Assert.DoesNotContain(result, t => ReferenceEquals(t.Tensor, found[0].Tensor));
            result.Add(found[0]);
        }

        return result;
    }

    /// <summary>The named value; a missing one is an error in the fixture.</summary>
    public static JToken At(JToken token, object key) => token[key] ?? throw new InvalidDataException($"The fixture has no '{key}'.");

    public static double[] Values(JToken token) => token.Select(v => (double)v).ToArray();

    public static int[] Ints(JToken token) => token.Select(v => (int)v).ToArray();

    public static Tensor<double> Vec(IEnumerable<double> values)
    {
        var array = values.ToArray();
        return new Tensor<double>(new[] { array.Length }, new Vector<double>(array));
    }

    public static Tensor<double> Vec(IEnumerable<int> values) => Vec(values.Select(v => (double)v));

    /// <summary>Reads a fixture by its path from the repository root.</summary>
    public static JObject Fixture(string path)
    {
        var parts = path.Split('/');
        for (var folder = new DirectoryInfo(AppContext.BaseDirectory); folder is not null; folder = folder.Parent)
        {
            string file = Path.Combine(new[] { folder.FullName }.Concat(parts).ToArray());
            if (File.Exists(file)) return JObject.Parse(File.ReadAllText(file));
        }

        throw new FileNotFoundException($"No fixture {path} in a folder above the test output.");
    }

    /// <summary>The tensors of a safetensors file stored as base64; <paramref name="load"/> gets the file's path meanwhile.</summary>
    public static Dictionary<string, (double[] Values, int[] Shape)> Safetensors(JToken encoded, Action<string>? load = null)
    {
        string path = Path.Combine(Path.GetTempPath(), $"training_reference_{Guid.NewGuid():N}.safetensors");
        try
        {
            File.WriteAllBytes(path, Convert.FromBase64String(encoded.ToString()));
            load?.Invoke(path);
            return new WeightLoader().LoadWeights(path).ToDictionary(p => p.Key,
                p => (p.Value.ToArray().Select(v => (double)v).ToArray(), p.Value.Shape.ToArray()));
        }
        finally
        {
            File.Delete(path);
        }
    }

    /// <summary>The same safetensors file with other values: those of <paramref name="values"/>, or the file's own where it
    /// gives null.</summary>
    public static string Replaced(JToken encoded, Func<string, double[]?> values)
    {
        var bytes = Convert.FromBase64String(encoded.ToString());
        int header = checked((int)BitConverter.ToInt64(bytes, 0));
        foreach (var tensor in JObject.Parse(System.Text.Encoding.UTF8.GetString(bytes, 8, header)).Properties())
        {
            if (tensor.Name == "__metadata__" || values(tensor.Name) is not { } replacement) continue;
            bool wide = At(tensor.Value, "dtype").ToString() == "F64";
            if (!wide && At(tensor.Value, "dtype").ToString() != "F32") throw new NotSupportedException($"{tensor.Name}: only F32 and F64.");
            var span = Ints(At(tensor.Value, "data_offsets"));
            if (replacement.Length * (wide ? 8 : 4) != span[1] - span[0]) throw new ArgumentException($"{tensor.Name} has another size.", nameof(values));
            for (int i = 0; i < replacement.Length; i++)
            {
                var value = wide ? BitConverter.GetBytes(replacement[i]) : BitConverter.GetBytes((float)replacement[i]);
                value.CopyTo(bytes, 8 + header + span[0] + i * value.Length);
            }
        }

        return Convert.ToBase64String(bytes);
    }
}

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
        // Neighbouring seeds of .NET's Random give related first draws, so the seeds are scattered.
        var seeds = new Random(1);
        for (int i = 0; i < maximumSeeds && _wrong.Count == 0; i++)
        {
            int seed = seeds.Next();
            Read(build(seed), places, groups, seed);
            if (groups.Count == 0 || (i >= 1 && groups.All(g => ScaleError(g.Value.Count, KurtosisOf(g.Key)) <= ScaleLimit))) break;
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

/// <summary>Answers a model's random draws with the ones its reference used, and fails when the model draws anything else.</summary>
internal sealed class ScriptedRandom : Random
{
    private readonly Queue<(int Bound, double Value)> _draws = new();

    /// <summary>How many answers are left.</summary>
    public int Remaining => _draws.Count;

    /// <summary>Answers the next draw, which must be <c>Next(bound)</c>.</summary>
    public void Integer(int bound, int value) => _draws.Enqueue((bound, value));

    /// <summary>Answers the next draw, which must be <c>NextDouble()</c>.</summary>
    public void Real(double value) => _draws.Enqueue((0, value));

    /// <inheritdoc />
    public override int Next(int maxValue)
    {
        var (bound, value) = _draws.Dequeue();
        Assert.Equal(bound, maxValue);
        return (int)value;
    }

    /// <inheritdoc />
    public override double NextDouble()
    {
        var (bound, value) = _draws.Dequeue();
        Assert.Equal(0, bound);
        return value;
    }

    /// <summary>The seed of a dropout mask. The references train at rate 0, where every mask keeps everything.</summary>
    public override int Next() => 0;

    /// <inheritdoc />
    public override int Next(int minValue, int maxValue) => minValue + Next(maxValue - minValue);

    /// <summary>Puts this in place of the private field a model keeps its training draws in.</summary>
    public void Install(object model, string field)
    {
        for (var type = model.GetType(); type is not null; type = type.BaseType)
            if (type.GetField(field, System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic) is { } found)
            {
                found.SetValue(model, this);
                return;
            }

        throw new InvalidOperationException($"{model.GetType().Name} has no field {field}.");
    }
}
