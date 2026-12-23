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
