using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Text;
using AiDotNet.Models;
using AiDotNet.Tensors.Distributions.Helpers;
using AiDotNet.Tensors.Helpers;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Models;

/// <summary>
/// Files written on .NET and on .NET Framework load on both. The released files come from
/// scripts/reference-fixtures/released_runtime_files, run once on each runtime.
/// </summary>
public sealed class RuntimeFileTests
{
    private const string Unseeded = "System.Random, no seed";

    private static readonly string[] Files =
        ["0.236.1-net10.0.json", "0.236.1-net471.json", "0.237.1-net10.0.json", "0.237.1-net471.json"];

    public static IEnumerable<object[]> States => Files.SelectMany(file => Entries(file, "states"));

    public static IEnumerable<object[]> Models => Files.SelectMany(file => Entries(file, "models"));

    [Theory]
    [MemberData(nameof(States))]
    public void AReleasedGenerator_ContinuesOnEitherRuntime(string file, string name)
    {
        var document = Document(file);
        var entry = Entry(document, "states", name);
        byte[] saved = Convert.FromBase64String(Text(entry, "saved"));
        int[] expected = entry["next"]?.ToObject<int[]>() ?? throw new InvalidOperationException("No numbers were saved.");

        // Only .NET Framework has no generator like the one an unseeded Random has on .NET.
        bool restarts = name == Unseeded && Text(document, "runtime") == ".NET" && RuntimeFileModels.Runtime == ".NET Framework";
        var (first, warnings) = Load(saved);
        if (!restarts)
        {
            Assert.Equal(expected, Draw(first, expected.Length));
            Assert.DoesNotContain("random generator 'rng'", warnings, StringComparison.Ordinal);
            return;
        }

        Assert.Contains("random generator 'rng'", warnings, StringComparison.Ordinal);
        int[] numbers = Draw(first, expected.Length);
        Assert.NotEqual(expected, numbers);
        Assert.Equal(numbers, Draw(Load(saved).Random, expected.Length));
    }

    [Theory]
    [MemberData(nameof(Models))]
    public void AReleasedModel_PredictsTheSameOnEitherRuntime(string file, string name)
    {
        var entry = Entry(Document(file), "models", name);
        double[] expected = entry["output"]?.ToObject<double[]>() ?? throw new InvalidOperationException("No predictions were saved.");

        double[] actual = RuntimeFileModels.LoadAndPredict(name, Convert.FromBase64String(Text(entry, "saved")));

        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], actual[i], 12);
    }

    [Theory]
    [InlineData("FeedForwardNeuralNetwork")]
    [InlineData("RandomForestRegression")]
    [InlineData("ConvolutionalNeuralNetwork")]
    [InlineData("Transformer")]
    public void AModelSavedNow_PredictsTheSameAfterLoading(string name)
    {
        var (saved, output) = RuntimeFileModels.TrainAndSave(name);

        Assert.Equal(output, RuntimeFileModels.LoadAndPredict(name, saved));
    }

    [Fact]
    public void AGeneratorInsideAGenerator_IsSavedWithoutRuntimeFields()
    {
        var source = new TwoGenerators(5);
        Draw(source, 100);
        byte[] saved = Save(source);

        var destination = new TwoGenerators(1);
        Restore(saved, destination);

        Assert.Equal(Draw(source, 64), Draw(destination, 64));
        string text = Encoding.UTF8.GetString(saved);
        Assert.DoesNotContain("_impl", text, StringComparison.Ordinal);
        Assert.DoesNotContain("SeedArray", text, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public void AGeneratorWithItsOwnState_Continues()
    {
        var source = new PhiloxGenerator(9);
        Draw(source, 101);
        var destination = new PhiloxGenerator(1);

        Restore(Save(source), destination);

        Assert.Equal(Draw(source, 64), Draw(destination, 64));
    }

    [Fact]
    public void AGeneratorOfAnotherKind_IsRefused()
    {
        byte[] saved = Save(RandomHelper.CreateSeededRandom(3));

        Assert.Throws<InvalidDataException>(() => Restore(saved, new PhiloxGenerator(1)));
    }

    private static int[] Draw(Random random, int count) => Enumerable.Range(0, count).Select(_ => random.Next()).ToArray();

    private static byte[] Save(Random random)
    {
        var registry = new ModelStateRegistry<double>();
        registry.DeclareRandom("rng", () => random);
        using var stream = new MemoryStream();
        using (var writer = new BinaryWriter(stream)) registry.WriteAll(writer);
        return stream.ToArray();
    }

    private static void Restore(byte[] saved, Random destination)
    {
        var registry = new ModelStateRegistry<double>();
        registry.DeclareRandom("rng", () => destination);
        using var reader = new BinaryReader(new MemoryStream(saved));
        registry.ReadAll(reader);
    }

    private static (Random Random, string Warnings) Load(byte[] saved)
    {
        Random? random = null;
        var registry = new ModelStateRegistry<double>();
        registry.DeclareRandom("rng", () => random, value => random = value);
        using var log = new StringWriter();
        using var listener = new TextWriterTraceListener(log);
        Trace.Listeners.Add(listener);
        try
        {
            using var reader = new BinaryReader(new MemoryStream(saved));
            registry.ReadAll(reader);
            listener.Flush();
        }
        finally
        {
            Trace.Listeners.Remove(listener);
        }

        return (random ?? throw new InvalidOperationException("No generator was loaded."), log.ToString());
    }

    private static IEnumerable<object[]> Entries(string file, string list) =>
        (Document(file)[list] ?? throw new InvalidOperationException($"{file} has no {list}."))
            .Select(entry => new object[] { file, Text(entry, "name") });

    private static JToken Entry(JObject document, string list, string name) =>
        (document[list] ?? throw new InvalidOperationException($"The file has no {list}.")).Single(entry => Text(entry, "name") == name);

    private static string Text(JToken entry, string field) =>
        entry[field]?.Value<string>() ?? throw new InvalidOperationException($"The entry has no {field}.");

    private static JObject Document(string file) => JObject.Parse(File.ReadAllText(
        Path.Combine(AppContext.BaseDirectory, "UnitTests", "Models", "ReferenceData", file)));

    private sealed class TwoGenerators : Random
    {
        private readonly Random _inner;
        private int _count;

        internal TwoGenerators(int seed) : base(seed) => _inner = new Random(seed + 1);

        public override int Next()
        {
            _count++;
            return (base.Next() ^ _inner.Next() ^ _count) & int.MaxValue;
        }
    }
}
