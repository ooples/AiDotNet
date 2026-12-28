using AiDotNet.Interfaces;
using AiDotNet.Models;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Models;

public sealed class ModelStateRegistryTests
{
    [Fact]
    public void AssignableChild_RestoresModelWithOneRequiredVectorConstructor()
    {
        var coefficients = new Vector<double>(new[] { 1.25, -2.5, 3.75 });
        using var source = new VectorModel<double>(coefficients);
        var writingRegistry = new ModelStateRegistry<double>();
        writingRegistry.DeclareChild<IModelSerializer>("child", () => source, _ => { });
        using var payload = Write(writingRegistry);

        IModelSerializer? destination = null;
        var readingRegistry = new ModelStateRegistry<double>();
        readingRegistry.DeclareChild<IModelSerializer>(
            "child",
            () => destination,
            value => destination = value);
        using var reader = new BinaryReader(
            payload, System.Text.Encoding.UTF8, leaveOpen: true);
        readingRegistry.ReadAll(reader);

        using var restored = Assert.IsType<VectorModel<double>>(destination);
        Assert.Equal(payload.Length, payload.Position);
        Assert.Equal(coefficients.Length, restored.Coefficients.Length);
        for (int i = 0; i < coefficients.Length; i++)
            Assert.Equal(coefficients[i], restored.Coefficients[i]);
    }

    [Fact]
    public void RandomState_RestoresSeededContinuationIntoIndependentInstance()
    {
        var source = RandomHelper.CreateSeededRandom(173);
        for (int i = 0; i < 257; i++)
            _ = source.Next();

        var destination = RandomHelper.CreateSeededRandom(173);
        RoundTripRandom(source, destination);

        Assert.NotSame(source, destination);
        for (int i = 0; i < 128; i++)
        {
            Assert.Equal(source.Next(), destination.Next());
            Assert.Equal(source.NextDouble(), destination.NextDouble());
        }
    }

    [Fact]
    public void RandomState_RestoresSecureRuntimeImplementation()
    {
        var source = RandomHelper.CreateSecureRandom();
        for (int i = 0; i < 257; i++)
            _ = source.Next();

        var destination = RandomHelper.CreateSecureRandom();
        RoundTripRandom(source, destination);

        Assert.NotSame(source, destination);
        for (int i = 0; i < 128; i++)
            Assert.Equal(source.Next(), destination.Next());
    }

    [Fact]
    public void RandomState_MaterializesSeededContinuationForAssignableNullDestination()
    {
        var source = RandomHelper.CreateSeededRandom(347);
        for (int i = 0; i < 257; i++)
            _ = source.Next();

        Random? destination = RoundTripRandomIntoNullDestination(source);

        Assert.NotNull(destination);
        Assert.NotSame(source, destination);
        for (int i = 0; i < 128; i++)
            Assert.Equal(source.Next(), destination.Next());
    }

    [Fact]
    public void RandomState_MaterializesSecureContinuationForAssignableNullDestination()
    {
        var source = RandomHelper.CreateSecureRandom();
        for (int i = 0; i < 257; i++)
            _ = source.Next();

        Random? destination = RoundTripRandomIntoNullDestination(source);

        Assert.NotNull(destination);
        Assert.NotSame(source, destination);
        for (int i = 0; i < 128; i++)
            Assert.Equal(source.Next(), destination.Next());
    }

    [Fact]
    public void RandomState_NameFramingRemainsCompatibleWhenEitherSideLacksTheEntry()
    {
        var source = RandomHelper.CreateSeededRandom(41);
        var writingRegistry = new ModelStateRegistry<double>();
        writingRegistry.DeclareRandom("rng", () => source);

        using var newPayload = Write(writingRegistry);
        var legacyReader = new ModelStateRegistry<double>();
        using (var reader = new BinaryReader(
                   newPayload, System.Text.Encoding.UTF8, leaveOpen: true))
        {
            legacyReader.ReadAll(reader);
            Assert.Equal(newPayload.Length, newPayload.Position);
        }

        var oldWriter = new ModelStateRegistry<double>();
        using var oldPayload = Write(oldWriter);
        var destination = RandomHelper.CreateSeededRandom(73);
        var untouched = RandomHelper.CreateSeededRandom(73);
        var currentReader = new ModelStateRegistry<double>();
        currentReader.DeclareRandom("rng", () => destination);
        using (var reader = new BinaryReader(
                   oldPayload, System.Text.Encoding.UTF8, leaveOpen: true))
        {
            currentReader.ReadAll(reader);
            Assert.Equal(oldPayload.Length, oldPayload.Position);
        }

        for (int i = 0; i < 32; i++)
            Assert.Equal(untouched.Next(), destination.Next());
    }

    [Fact]
    public void Options_WithAForwardingSetter_StageLeavesTheLiveOptionsUntouchedAndReportsAFallibleCommit()
    {
        // The dry run writes to a shallow copy, which shares Inner with the live options, so the
        // forwarding setter reaches the live object through it. Staging must undo that and say the
        // commit is no longer side-effect free.
        var restored = RoundTripOptions(
            new ForwardingOptions { Label = "checkpoint" }, new ForwardingOptions { Label = "live" },
            out var commit, out bool hasFallibleCommit);

        Assert.Equal("live", restored.Label);
        Assert.True(hasFallibleCommit);
        commit();
        Assert.Equal("checkpoint", restored.Label);
    }

    [Fact]
    public void Options_WithPlainSetters_StageIsSideEffectFreeAndNotFallible()
    {
        // Control: detection must not mark every options restore fallible, or every restore would
        // pay for a rollback snapshot.
        var restored = RoundTripOptions(
            new PlainOptions { Label = "checkpoint" }, new PlainOptions { Label = "live" },
            out var commit, out bool hasFallibleCommit);

        Assert.Equal("live", restored.Label);
        Assert.False(hasFallibleCommit);
        commit();
        Assert.Equal("checkpoint", restored.Label);
    }

    [Fact]
    public void Options_WithArrays_RoundTripAsCopies()
    {
        var source = new ArrayOptions
        {
            Numbers = new[] { 1.5, -2.0 }, Counts = new[] { 3, 4 }, Switches = new[] { true, false },
            Days = new[] { DayOfWeek.Friday, DayOfWeek.Monday }, Names = new[] { "a", string.Empty },
            Nested = new[] { new[] { 1 }, Array.Empty<int>() },
        };
        var restored = RoundTripOptions(source, new ArrayOptions(), out var commit, out bool hasFallibleCommit);
        commit();

        Assert.False(hasFallibleCommit);
        Assert.Equal(source.Numbers, restored.Numbers);
        Assert.NotSame(source.Numbers, restored.Numbers);
        Assert.Equal(source.Counts, restored.Counts);
        Assert.Equal(source.Switches, restored.Switches);
        Assert.Equal(source.Days, restored.Days);
        Assert.Equal(source.Names, restored.Names);
        Assert.Equal(source.Nested, restored.Nested);
    }

    [Fact]
    public void Options_KeepANullArrayApartFromAnEmptyOne()
    {
        var live = new ArrayOptions { Numbers = new[] { 9.0 }, Names = new[] { "live" } };
        var restored = RoundTripOptions(new ArrayOptions { Numbers = null, Names = Array.Empty<string>() }, live, out var commit, out _);
        commit();
        Assert.Null(restored.Numbers);
        Assert.Empty(Assert.IsType<string[]>(restored.Names));
    }

    [Fact]
    public void Options_OfAFileWithoutArrays_KeepTheLiveArraysAndSaySo()
    {
        var live = new ArrayOptions { Numbers = new[] { 9.0 } };
        string notice = NoticeOf(() => RoundTrip(new PlainOptions { Label = "checkpoint" }, live));
        Assert.Equal("checkpoint", live.Label);
        Assert.Equal(new[] { 9.0 }, live.Numbers);
        Assert.Contains(nameof(ArrayOptions.Numbers), notice);
    }

    [Fact]
    public void Options_LeaveOutMarkedSettings_AndNameThem()
    {
        var source = new ArrayOptions { RowNumbers = new[] { 5 }, Marked = "saved model", Dates = new[] { DateTime.MinValue } };
        var live = new ArrayOptions { RowNumbers = new[] { 1 } };
        string notice = NoticeOf(() => RoundTrip(source, live));
        Assert.Equal(new[] { 1 }, live.RowNumbers);
        Assert.Null(live.Marked);
        Assert.Null(live.Dates);
        Assert.Contains(nameof(ArrayOptions.RowNumbers), notice);
        Assert.Contains(nameof(ArrayOptions.Marked), notice);
        Assert.Contains(nameof(ArrayOptions.Dates), notice);
        Assert.DoesNotContain(nameof(ArrayOptions.Counts), notice);
    }

    private sealed class UnmarkedOptions
    {
        public int[]? RowNumbers { get; set; }
        public string? Marked { get; set; }
    }

    [Fact]
    public void Options_ExcludeNullSettingsOnBothWriteAndRead()
    {
        // Use different types so a reader-side guard cannot hide a writer that emits OptionNull.
        var saved = new ArrayOptions();
        var target = new UnmarkedOptions { RowNumbers = new[] { 4 }, Marked = "live" };
        string notice = NoticeOf(() => RoundTrip(saved, target));
        Assert.Equal(new[] { 4 }, target.RowNumbers);
        Assert.Equal("live", target.Marked);
        Assert.Contains(nameof(ArrayOptions.RowNumbers), notice);
        Assert.Contains(nameof(ArrayOptions.Marked), notice);

        // Older files could carry a null for a setting excluded by the destination.
        var live = new ArrayOptions { RowNumbers = new[] { 7 }, Marked = "configured" };
        RoundTrip(new UnmarkedOptions(), live);
        Assert.Equal(new[] { 7 }, live.RowNumbers);
        Assert.Equal("configured", live.Marked);
    }

    [Fact]
    public void Options_DeclaredTwice_RestoreTheSharedArrayOnce()
    {
        var source = new ArrayOptions { Numbers = new[] { 2.0, 3.0 } };
        var live = new ArrayOptions { Numbers = new[] { 1.0 } };
        ModelStateRegistry<double> Registry(ArrayOptions options)
        {
            var registry = new ModelStateRegistry<double>();
            registry.DeclareOptions("base", () => options);
            registry.DeclareOptions("own", () => options);
            return registry;
        }

        using var payload = Write(Registry(source));
        using var reader = new BinaryReader(payload, System.Text.Encoding.UTF8, leaveOpen: true);
        Registry(live).ReadAll(reader);
        Assert.Equal(source.Numbers, live.Numbers);
        Assert.Equal(payload.Length, payload.Position);
    }

    /// <summary>Lists and dictionaries used to be left out, so a loaded network had the default layer sizes.</summary>
    [Fact]
    public void Options_KeepListsAndDictionaries()
    {
        var source = new CollectionOptions
        {
            Layers = { 3, 20, 5 },
            Widths = new[] { 0.5, 1.5 },
            Names = new List<string> { "a", "b" },
            Days = new List<DayOfWeek> { DayOfWeek.Friday },
            Weights = new Dictionary<double, double> { [0] = 1.5, [1] = 4 },
            Edges = new Dictionary<int, double[]> { [2] = new[] { 1.0, 2.0 } },
        };
        var live = new CollectionOptions { Layers = { 9 } };
        RoundTrip(source, live);
        Assert.Equal(source.Layers, live.Layers);
        Assert.Equal(source.Widths, live.Widths);
        Assert.Equal(source.Names, live.Names);
        Assert.Equal(source.Days, live.Days);
        Assert.Equal(source.Weights, live.Weights);
        Assert.Equal(new[] { 1.0, 2.0 }, live.Edges?[2]);
        Assert.Null(live.Unset);

        // The loaded settings are the model's own.
        source.Layers.Add(7);
        Assert.Equal(new[] { 3, 20, 5 }, live.Layers);
    }

    [Fact]
    public void Options_FromAFileWithoutLists_KeepTheirValueAndAreNamed()
    {
        var live = new CollectionOptions { Label = "live", Layers = { 9, 1 } };
        string notice = NoticeOf(() => RoundTrip(new PlainOptions { Label = "saved" }, live));
        Assert.Equal("saved", live.Label);
        Assert.Equal(new[] { 9, 1 }, live.Layers);
        Assert.Contains(nameof(CollectionOptions.Layers), notice);
    }

    [Fact]
    public void Options_WithADictionaryThatIgnoresCase_AreNotRestoredWithoutIt()
    {
        var source = new CollectionOptions { Ids = new Dictionary<string, int>(StringComparer.OrdinalIgnoreCase) { ["A"] = 1 } };
        var live = new CollectionOptions();
        string notice = NoticeOf(() => RoundTrip(source, live));
        Assert.Null(live.Ids);
        Assert.Contains(nameof(CollectionOptions.Ids), notice);
    }

    /// <summary>
    /// The wrapped model's file ends in a state block of its own. A wrapper that declares no state wrote none, and used to
    /// take that block off when loading.
    /// </summary>
    [Fact]
    public void ShardedModel_LoadsTheWrappedModelsState()
    {
        var (x, y) = Line();
        AiDotNet.Regression.MultilayerPerceptronRegression<double> Network() => new(
            new AiDotNet.Models.Options.MultilayerPerceptronOptions<double, Matrix<double>, Vector<double>>
            {
                LayerSizes = new List<int> { 2, 4, 1 },
                MaxEpochs = 5,
            });
        AiDotNet.DistributedTraining.DDPModel<double, Matrix<double>, Vector<double>> Sharded(
            AiDotNet.Regression.MultilayerPerceptronRegression<double> network)
        {
            var backend = new AiDotNet.DistributedTraining.InMemoryCommunicationBackend<double>(0, 1, Guid.NewGuid().ToString());
            backend.Initialize();
            return new(network, new AiDotNet.DistributedTraining.ShardingConfiguration<double>(backend));
        }

        var trained = Network();
        trained.Train(x, y);
        var saved = Sharded(trained);
        double[] expected = saved.Predict(x).ToArray();
        var loaded = Sharded(Network());
        loaded.Deserialize(saved.Serialize());

        Assert.Equal(expected, loaded.Predict(x).ToArray());
    }

    [Fact]
    public void GeneticAlgorithm_LoadsItsBestModel()
    {
        var (x, y) = Line();
        AiDotNet.Genetics.StandardGeneticAlgorithm<double, Matrix<double>, Vector<double>> Search() => new(
            () => new VectorModel<double>(new Vector<double>(2)),
            new AiDotNet.FitnessCalculators.MeanSquaredErrorFitnessCalculator<double, Matrix<double>, Vector<double>>());
        var search = Search();
        var parameters = search.GetGeneticParameters();
        parameters.PopulationSize = 6;
        search.ConfigureGeneticParameters(parameters);
        search.Evolve(2, new AiDotNet.Models.Inputs.OptimizationInputData<double, Matrix<double>, Vector<double>>
        {
            XTrain = x, YTrain = y, XValidation = x, YValidation = y, XTest = x, YTest = y,
        });
        double[] expected = search.Predict(x).ToArray();

        var loaded = Search();
        loaded.Deserialize(search.Serialize());

        Assert.Equal(expected, loaded.Predict(x).ToArray());
        var before = search.GetPopulation().ToArray();
        var after = loaded.GetPopulation().ToArray();
        Assert.Equal(parameters.PopulationSize, after.Length);
        Assert.Equal(before.Length, after.Length);
        for (int i = 0; i < before.Length; i++)
        {
            Assert.NotSame(before[i], after[i]);
            Assert.Equal(before[i].GetFitness(), after[i].GetFitness());
            Assert.Equal(before[i].GetParameters().ToArray(), after[i].GetParameters().ToArray());
        }
    }

    private sealed class PopulationReader : AiDotNet.Genetics.StandardGeneticAlgorithm<double, Matrix<double>, Vector<double>>
    {
        internal PopulationReader() : base(
            () => new VectorModel<double>(new Vector<double>(2)),
            new AiDotNet.FitnessCalculators.MeanSquaredErrorFitnessCalculator<double, Matrix<double>, Vector<double>>())
        {
        }

        internal void ReadState(BinaryReader reader) => DeclaredState.ReadAll(reader);
    }

    [Fact]
    public void GeneticAlgorithm_ReadsLegacyPopulationFromInnerModelBytes()
    {
        var source = new PopulationReader();
        var members = source.InitializePopulation(3, source.GetGeneticParameters().InitializationMethod).ToList();
        Assert.Equal(3, members.Count);
        var legacy = new ModelStateRegistry<double>();
        legacy.DeclareChildList("GeneticBase.Population", () => members);
        using var payload = Write(legacy);
        using var reader = new BinaryReader(payload);
        var restored = new PopulationReader();
        restored.ReadState(reader);
        var decoded = restored.GetPopulation().ToArray();
        Assert.Equal(members.Count, decoded.Length);
        for (int i = 0; i < members.Count; i++)
            Assert.Equal(members[i].GetParameters().ToArray(), decoded[i].GetParameters().ToArray());
    }

    private static (Matrix<double> X, Vector<double> Y) Line()
    {
        var random = new Random(3);
        var x = new Matrix<double>(40, 2);
        var y = new Vector<double>(40);
        for (int i = 0; i < x.Rows; i++)
        {
            x[i, 0] = random.NextDouble();
            x[i, 1] = random.NextDouble();
            y[i] = 1 + (2 * x[i, 0]) - x[i, 1];
        }

        return (x, y);
    }

    public sealed class CollectionOptions
    {
        public string Label { get; set; } = string.Empty;
        public List<int> Layers { get; set; } = new();
        public IReadOnlyList<double>? Widths { get; set; }
        public IList<string>? Names { get; set; }
        public List<DayOfWeek>? Days { get; set; }
        public Dictionary<double, double>? Weights { get; set; }
        public Dictionary<int, double[]>? Edges { get; set; }
        public Dictionary<string, int>? Ids { get; set; }
        public List<int>? Unset { get; set; }
    }

    private static void RoundTrip<TSource, TLive>(TSource source, TLive live)
        where TSource : class where TLive : class
    {
        var writing = new ModelStateRegistry<double>();
        writing.DeclareOptions("options", () => source);
        using var payload = Write(writing);
        var reading = new ModelStateRegistry<double>();
        reading.DeclareOptions("options", () => live);
        using var reader = new BinaryReader(payload, System.Text.Encoding.UTF8, leaveOpen: true);
        reading.ReadAll(reader);
    }

    private static string NoticeOf(Action action)
    {
        using var text = new StringWriter();
        using var listener = new System.Diagnostics.TextWriterTraceListener(text);
        System.Diagnostics.Trace.Listeners.Add(listener);
        try
        {
            action();
            listener.Flush();
        }
        finally
        {
            System.Diagnostics.Trace.Listeners.Remove(listener);
        }

        return text.ToString();
    }

    public sealed class ArrayOptions
    {
        public string Label { get; set; } = string.Empty;
        public double[]? Numbers { get; set; }
        public int[]? Counts { get; set; }
        public bool[]? Switches { get; set; }
        public DayOfWeek[]? Days { get; set; }
        public string[]? Names { get; set; }
        public int[][]? Nested { get; set; }
        public DateTime[]? Dates { get; set; }

        [AiDotNet.Attributes.NotSavedWithModel]
        public int[]? RowNumbers { get; set; }

        [AiDotNet.Attributes.NotSavedWithModel]
        public string? Marked { get; set; }
    }

    private static TOptions RoundTripOptions<TOptions>(
        TOptions source, TOptions destination, out Action commit, out bool hasFallibleCommit)
        where TOptions : class
    {
        var writingRegistry = new ModelStateRegistry<double>();
        writingRegistry.DeclareOptions("options", () => source);
        using var payload = Write(writingRegistry);

        var readingRegistry = new ModelStateRegistry<double>();
        readingRegistry.DeclareOptions("options", () => destination);
        using var reader = new BinaryReader(
            payload, System.Text.Encoding.UTF8, leaveOpen: true);
        commit = readingRegistry.StageAll(reader, restoreAfterParameters: null, out hasFallibleCommit);
        Assert.Equal(payload.Length, payload.Position);
        return destination;
    }

    public sealed class ForwardingOptions
    {
        public LabelHolder Inner { get; set; } = new LabelHolder();
        public string Label { get => Inner.Value; set => Inner.Value = value; }
    }

    public sealed class LabelHolder
    {
        public string Value { get; set; } = string.Empty;
    }

    public sealed class PlainOptions
    {
        public string Label { get; set; } = string.Empty;
    }
    private static void RoundTripRandom(Random source, Random destination)
    {
        var writingRegistry = new ModelStateRegistry<double>();
        writingRegistry.DeclareRandom("rng", () => source);
        using var payload = Write(writingRegistry);

        var readingRegistry = new ModelStateRegistry<double>();
        readingRegistry.DeclareRandom("rng", () => destination);
        using var reader = new BinaryReader(
            payload, System.Text.Encoding.UTF8, leaveOpen: true);
        readingRegistry.ReadAll(reader);
        Assert.Equal(payload.Length, payload.Position);
    }

    private static Random? RoundTripRandomIntoNullDestination(Random source)
    {
        var writingRegistry = new ModelStateRegistry<double>();
        writingRegistry.DeclareRandom("rng", () => source);
        using var payload = Write(writingRegistry);

        Random? destination = null;
        var readingRegistry = new ModelStateRegistry<double>();
        readingRegistry.DeclareRandom("rng", () => destination, value => destination = value);
        using var reader = new BinaryReader(
            payload, System.Text.Encoding.UTF8, leaveOpen: true);
        readingRegistry.ReadAll(reader);
        Assert.Equal(payload.Length, payload.Position);
        return destination;
    }

    [Fact]
    public void HalfState_RoundTripsThroughTheDoublePayload()
    {
        // Half is not IConvertible, so Convert.ToDouble threw for every Half vector, matrix, tensor and scalar.
        var vector = new Vector<Half>(new[] { (Half)1.5, (Half)(-2.25), (Half)0.125 });
        var tensor = new Tensor<Half>(new[] { 2, 2 }, new Vector<Half>(new[] { (Half)1, (Half)2, (Half)(-3), (Half)0.5 }));
        Half scalar = (Half)0.75;
        var writing = new ModelStateRegistry<Half>();
        writing.Declare("v", () => (Vector<Half>?)vector, (Vector<Half>? _) => { });
        writing.Declare("t", () => (Tensor<Half>?)tensor, (Tensor<Half>? _) => { });
        writing.DeclareScalar("s", () => scalar, _ => { });

        var stream = new MemoryStream();
        using (var writer = new BinaryWriter(stream, System.Text.Encoding.UTF8, leaveOpen: true))
        {
            writing.WriteAll(writer);
            writer.Flush();
        }

        stream.Position = 0;
        Vector<Half>? restoredVector = null;
        Tensor<Half>? restoredTensor = null;
        Half restoredScalar = default;
        var reading = new ModelStateRegistry<Half>();
        reading.Declare("v", () => restoredVector, (Vector<Half>? value) => restoredVector = value);
        reading.Declare("t", () => restoredTensor, (Tensor<Half>? value) => restoredTensor = value);
        reading.DeclareScalar("s", () => restoredScalar, value => restoredScalar = value);
        using (var reader = new BinaryReader(stream, System.Text.Encoding.UTF8, leaveOpen: true))
        {
            reading.ReadAll(reader);
        }

        Assert.NotNull(restoredVector);
        Assert.NotNull(restoredTensor);
        Assert.Equal(vector.ToArray(), restoredVector?.ToArray());
        Assert.Equal(tensor.ToArray(), restoredTensor?.ToArray());
        Assert.Equal(new[] { 2, 2 }, restoredTensor?.Shape.ToArray());
        Assert.Equal(scalar, restoredScalar);
    }

    [Fact]
    public void TensorView_IsWrittenInLogicalOrder()
    {
        // A transposed view shares the [[1, 2, 3], [4, 5, 6]] storage; its logical order is 1, 4, 2, 5, 3, 6.
        // The payload converted the backing storage, so the restored tensor came back as 1, 2, 3, 4, 5, 6.
        var source = new Tensor<double>(new[] { 2, 3 }, new Vector<double>(new[] { 1.0, 2.0, 3.0, 4.0, 5.0, 6.0 }));
        var view = source.Transpose(new[] { 1, 0 });
        var writing = new ModelStateRegistry<double>();
        writing.Declare("t", () => (Tensor<double>?)view, (Tensor<double>? _) => { });
        var stream = Write(writing);

        stream.Position = 0;
        Tensor<double>? restored = null;
        var reading = new ModelStateRegistry<double>();
        reading.Declare("t", () => restored, (Tensor<double>? value) => restored = value);
        using (var reader = new BinaryReader(stream, System.Text.Encoding.UTF8, leaveOpen: true))
        {
            reading.ReadAll(reader);
        }

        Assert.NotNull(restored);
        Assert.Equal(new[] { 3, 2 }, restored?.Shape.ToArray());
        Assert.Equal(new[] { 1.0, 4.0, 2.0, 5.0, 3.0, 6.0 }, restored?.ToArray());
    }

    [Fact]
    public void MalformedSeed_IsRejectedBeforeEarlierValuesAreInstalled()
    {
        var writer = new ModelStateRegistry<double>();
        writer.DeclareInt32("earlier", () => 10, _ => { });
        writer.DeclareString("seed", () => "bad-seed", _ => { });
        using var payload = Write(writer);

        int earlier = 3;
        int? seed = 7;
        var registry = new ModelStateRegistry<double>();
        registry.DeclareInt32("earlier", () => earlier, value => earlier = value);
        AiDotNet.Helpers.FitSeed.Declare(registry, "seed", () => seed, value => seed = value);
        using var binary = new BinaryReader(payload);
        Assert.Throws<FormatException>(() => registry.ReadAll(binary));
        Assert.Equal(3, earlier);
        Assert.Equal(7, seed);
    }

    [Fact]
    public void RequiredEntry_MissingFromThePayload_IsRejectedBeforeAnythingIsInstalled()
    {
        // A payload with the optional entry but not the required one.
        var writer = new ModelStateRegistry<double>();
        writer.Declare("optional", () => new Vector<double>(new[] { 1.0, 2.0 }), _ => { });
        using var payload = Write(writer);

        Vector<double>? optional = null;
        Vector<double>? required = null;
        var reader = new ModelStateRegistry<double>();
        reader.Declare("optional", () => optional, value => optional = value);
        reader.Declare("required", () => required, value => required = value);
        reader.RequiredInPayload("required");

        using var binary = new BinaryReader(payload, System.Text.Encoding.UTF8, leaveOpen: true);
        var error = Assert.Throws<InvalidDataException>(() => reader.ReadAll(binary));
        Assert.Contains("'required'", error.Message);
        // Staged, not installed: the entry the payload did carry was not applied either.
        Assert.Null(optional);
    }

    [Fact]
    public void RequiredEntry_PresentInThePayload_Restores_AndUnmarkedEntriesStayOptional()
    {
        var writer = new ModelStateRegistry<double>();
        writer.Declare("required", () => new Vector<double>(new[] { 3.0 }), _ => { });
        using var payload = Write(writer);

        Vector<double>? required = null;
        Vector<double>? unmarked = null;
        var reader = new ModelStateRegistry<double>();
        reader.Declare("required", () => required, value => required = value);
        reader.Declare("unmarked", () => unmarked, value => unmarked = value);
        reader.RequiredInPayload("required");

        using (var binary = new BinaryReader(payload, System.Text.Encoding.UTF8, leaveOpen: true))
        {
            reader.ReadAll(binary);
        }

        Assert.Equal(new[] { 3.0 }, required!.ToArray());
        Assert.Null(unmarked);
        Assert.Throws<ArgumentException>(() => reader.RequiredInPayload("undeclared"));
    }

    [Fact]
    public void ChildList_WithAnUnreadableMember_LeavesTheListAsItWas()
    {
        var first = new NumberModel { Value = 7 };
        var second = new NumberModel { Value = 8 };
        var children = new List<IModelSerializer> { first, second };
        using var payload = WriteChildren(new OtherNumberModel { Value = 1 }, new OtherNumberModel { Value = OtherNumberModel.Unreadable });

        Assert.Throws<InvalidDataException>(() => ReadChildren(payload, children));

        Assert.Equal(new IModelSerializer[] { first, second }, children);
        Assert.Equal(7, first.Value);
        Assert.Equal(8, second.Value);
    }

    [Fact]
    public void ChildList_WithMembersOfAnotherType_ReplacesThemAndLeavesTheOldOnesUsable()
    {
        var kept = new NumberModel { Value = 7 };
        var replaced = new NumberModel { Value = 8 };
        var children = new List<IModelSerializer> { kept, replaced, new NumberModel() };
        using var payload = WriteChildren(new NumberModel { Value = 1 }, new OtherNumberModel { Value = 2 });

        ReadChildren(payload, children);

        Assert.Equal(2, children.Count);
        Assert.Same(kept, children[0]);
        Assert.Equal(1, kept.Value);
        Assert.Equal(2, Assert.IsType<OtherNumberModel>(children[1]).Value);
        Assert.False(replaced.Disposed);
        Assert.Equal(8, replaced.Value);
    }

    private static MemoryStream WriteChildren(params IModelSerializer[] children)
    {
        var registry = new ModelStateRegistry<double>();
        registry.DeclareChildList("children", () => children.ToList());
        return Write(registry);
    }

    private static void ReadChildren(MemoryStream payload, List<IModelSerializer> children)
    {
        var registry = new ModelStateRegistry<double>();
        registry.DeclareChildList("children", () => children);
        using var reader = new BinaryReader(payload, System.Text.Encoding.UTF8, leaveOpen: true);
        registry.ReadAll(reader);
    }

    private class NumberModel : IModelSerializer, IDisposable
    {
        public int Value { get; set; }

        public bool Disposed { get; private set; }

        public byte[] Serialize() => BitConverter.GetBytes(Value);

        public virtual void Deserialize(byte[] data) => Value = BitConverter.ToInt32(data, 0);

        public void SaveModel(string filePath) => throw new NotSupportedException();

        public void LoadModel(string filePath) => throw new NotSupportedException();

        public void Dispose() => Disposed = true;
    }

    private sealed class OtherNumberModel : NumberModel
    {
        public const int Unreadable = -1;

        public override void Deserialize(byte[] data)
        {
            base.Deserialize(data);
            if (Value == Unreadable) throw new InvalidDataException("This member cannot be read.");
        }
    }

    private static MemoryStream Write(ModelStateRegistry<double> registry)
    {
        var stream = new MemoryStream();
        using (var writer = new BinaryWriter(
                   stream, System.Text.Encoding.UTF8, leaveOpen: true))
        {
            registry.WriteAll(writer);
            writer.Flush();
        }
        stream.Position = 0;
        return stream;
    }
}
