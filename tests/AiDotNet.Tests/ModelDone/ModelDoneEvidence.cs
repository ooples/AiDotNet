using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Runtime.CompilerServices;
using System.Security.Cryptography;
using System.Text;
using AiDotNet.Tests.ModelFamilyTests.Base;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.ModelDone;

/// <summary>The points of the definition of done (issue #3182) that a test measures directly.</summary>
public enum ModelDonePoint
{
    /// <summary>The output equals the reference's for the same weights and input.</summary>
    Output,

    /// <summary>One training step gives the reference's loss, gradients and updated weights.</summary>
    TrainingStep,

    /// <summary>The model trains, predicts, saves, loads and clones through <c>AiModelBuilder</c>.</summary>
    Builder,

    /// <summary>An untrained model's weights start as the official training code starts them.</summary>
    Start,
}

/// <summary>Where a reference value comes from, strongest first.</summary>
public enum ModelReferenceKind
{
    /// <summary>The authors' own code, or the library that defines the model.</summary>
    Official,

    /// <summary>A named implementation by someone else.</summary>
    Independent,

    /// <summary>Values derived by hand from the paper's formulas.</summary>
    Paper,

    /// <summary>Our own approximation of a model whose details are not public.</summary>
    Approximation,
}

/// <summary>
/// Measures one point for one model and records the result for tools/ModelDone/Update-ModelRecords.ps1.
/// </summary>
/// <remarks>
/// The comparison happens here, with one tolerance for every model, so a test can state neither its own tolerance nor
/// its own verdict. The record counts only when the test that made it also passed.
/// </remarks>
public sealed class ModelDoneEvidence
{
    /// <summary>The largest allowed difference, relative to the reference value, or absolute below a magnitude of 1.</summary>
    public const double Tolerance = 1e-7;

    private readonly Type _model;
    private readonly ModelDonePoint _point;
    private readonly string _test;
    private readonly ModelReferenceKind? _kind;
    private readonly string? _fixture;
    private readonly SortedSet<string> _quantities = new(StringComparer.Ordinal);
    private readonly List<string> _failures = new();
    private (string Source, string Stated)? _start;

    /// <summary>Starts a measurement against stored reference values.</summary>
    /// <param name="testClass">The test class; use <c>GetType()</c>.</param>
    /// <param name="model">The model's open or closed type.</param>
    /// <param name="point">The point being measured.</param>
    /// <param name="kind">Where the values come from; null for the builder point, which needs no reference.</param>
    /// <param name="fixture">The fixture's path from the repository root, with forward slashes.</param>
    /// <param name="test">The test method; leave it to the compiler.</param>
    public ModelDoneEvidence(Type testClass, Type model, ModelDonePoint point, ModelReferenceKind? kind = null,
        string? fixture = null, [CallerMemberName] string test = "")
    {
        if (testClass is null) throw new ArgumentNullException(nameof(testClass));
        if (point != ModelDonePoint.Builder && (kind is null || string.IsNullOrWhiteSpace(fixture)))
            throw new ArgumentException("Output and training-step measurements need a reference kind and a fixture.", nameof(fixture));
        _model = model ?? throw new ArgumentNullException(nameof(model));
        _point = point;
        _kind = kind;
        _fixture = fixture;
        _test = $"{testClass.FullName}.{test}";
    }

    /// <summary>Measures how a model's weights start. The fixture's <c>start</c> says who states the start: <c>official</c> (the
    /// training code, named in <c>code</c>), <c>paper</c>, or <c>assumed</c> with a <c>reason</c>, which leaves the point open.</summary>
    internal static void Start(Type testClass, Type model, string fixture, Func<int, IReadOnlyList<Tensor<double>>> build,
        Func<Func<string, double[]?>, IReadOnlyList<Tensor<double>>> load, int maximumSeeds = 200, [CallerMemberName] string test = "")
    {
        var start = (JObject)TrainingStepComparison.At(TrainingStepComparison.Fixture(fixture), "start");
        string source = TrainingStepComparison.At(start, "source").ToString();
        var kind = source switch
        {
            "official" => ModelReferenceKind.Official,
            "paper" => ModelReferenceKind.Paper,
            "assumed" => ModelReferenceKind.Approximation,
            _ => throw new InvalidDataException($"{fixture}: unknown source '{source}' of the start."),
        };
        string stated = TrainingStepComparison.At(start, source == "assumed" ? "reason" : "code").ToString();
        if (string.IsNullOrWhiteSpace(stated)) throw new InvalidDataException($"{fixture}: the start does not say where it is stated.");
        var evidence = new ModelDoneEvidence(testClass, model, ModelDonePoint.Start, kind, fixture, test) { _start = (source, stated) };
        var comparison = new WeightStartComparison(start);
        comparison.Run(build, load, maximumSeeds);
        evidence._quantities.Add("weights");
        evidence._failures.AddRange(comparison.Failures);
        evidence.Complete();
    }

    /// <summary>What did not match so far.</summary>
    internal IReadOnlyList<string> Failures => _failures;

    /// <summary>Compares every value of one quantity, such as <c>output</c>, <c>loss</c>, <c>gradients</c> or <c>weights</c>.</summary>
    public void Compare(string quantity, IReadOnlyList<double> expected, IReadOnlyList<double> actual)
    {
        if (expected is null) throw new ArgumentNullException(nameof(expected));
        if (actual is null) throw new ArgumentNullException(nameof(actual));
        _quantities.Add(quantity);
        if (expected.Count == 0)
        {
            _failures.Add($"{quantity}: the reference has no values");
            return;
        }

        if (expected.Count != actual.Count)
        {
            _failures.Add($"{quantity}: the reference has {expected.Count} values, the model {actual.Count}");
            return;
        }

        for (int i = 0; i < expected.Count; i++)
        {
            if (double.IsNaN(expected[i]) || double.IsInfinity(expected[i])
                || double.IsNaN(actual[i]) || double.IsInfinity(actual[i])
                || Math.Abs(expected[i] - actual[i]) > Tolerance * Math.Max(1.0, Math.Abs(expected[i])))
            {
                _failures.Add(string.Format(CultureInfo.InvariantCulture, "{0}[{1}]: reference {2:R}, model {3:R}",
                    quantity, i, expected[i], actual[i]));
                return;
            }
        }
    }

    /// <summary>Requires two results of our own to be bit-identical, for example before and after loading.</summary>
    public void RequireIdentical(string quantity, IReadOnlyList<double> expected, IReadOnlyList<double> actual)
    {
        if (expected is null) throw new ArgumentNullException(nameof(expected));
        if (actual is null) throw new ArgumentNullException(nameof(actual));
        _quantities.Add(quantity);
        if (expected.Count == 0 || !expected.Select(BitConverter.DoubleToInt64Bits).SequenceEqual(actual.Select(BitConverter.DoubleToInt64Bits)))
            _failures.Add($"{quantity}: not bit-identical ({expected.Count} and {actual.Count} values)");
    }

    /// <summary>Records the measurement, then fails the test when anything did not match.</summary>
    public void Complete()
    {
        if (_quantities.Count == 0) _failures.Add("nothing was compared");
        var line = new JObject
        {
            ["check"] = "ModelDone",
            ["model"] = PaperFidelityResultLog.ModelKey(_model),
            ["point"] = CamelCase(_point.ToString()),
            ["test"] = _test,
            ["outcome"] = _failures.Count == 0 ? "Passed" : "Failed",
            ["quantities"] = new JArray(_quantities),
        };
        if (_kind is { } kind) line["referenceKind"] = CamelCase(kind.ToString());
        if (_fixture is not null)
        {
            line["fixture"] = _fixture;
            line["fixtureSha256"] = Hash(_fixture);
        }

        if (_start is { } start)
        {
            line["startSource"] = start.Source;
            line["startStated"] = start.Stated;
        }

        PaperFidelityResultLog.Write(line.ToString(Formatting.None));
        Assert.True(_failures.Count == 0, $"{_model.Name}, {_point}:\n  " + string.Join("\n  ", _failures));
    }

    private static string CamelCase(string name) => char.ToLowerInvariant(name[0]) + name.Substring(1);

    /// <summary>The fixture's SHA-256 with line endings normalized, as the record tool computes it.</summary>
    private static string Hash(string fixture)
    {
        string relative = fixture.Replace('/', Path.DirectorySeparatorChar);
        for (var dir = new DirectoryInfo(AppContext.BaseDirectory); dir is not null; dir = dir.Parent)
        {
            string path = Path.Combine(dir.FullName, relative);
            if (!File.Exists(path)) continue;
            byte[] content = new UTF8Encoding(false).GetBytes(File.ReadAllText(path).Replace("\r\n", "\n"));
            using var sha = SHA256.Create();
            return string.Concat(sha.ComputeHash(content).Select(b => b.ToString("x2", CultureInfo.InvariantCulture)));
        }

        throw new FileNotFoundException($"No fixture {fixture} in a folder above the test output.");
    }
}

/// <summary>
/// Names the public members of a model that a test checks against the paper, or whose documented exception it expects.
/// </summary>
/// <remarks>
/// The test needs <c>[Trait("Category", "ModelDone")]</c>, on itself or its class, so the model-done job runs it. A
/// reviewer still has to judge whether the test asks the right question.
/// </remarks>
[AttributeUsage(AttributeTargets.Method, AllowMultiple = true)]
public sealed class CoversAttribute : Attribute
{
    /// <summary>Declares which members the test checks.</summary>
    /// <param name="model">The model's open type.</param>
    /// <param name="members">The member names; use <c>nameof</c>.</param>
    public CoversAttribute(Type model, params string[] members)
    {
        Model = model;
        Members = members;
    }

    /// <summary>The model's open type.</summary>
    public Type Model { get; }

    /// <summary>The members the test checks.</summary>
    public string[] Members { get; }
}
