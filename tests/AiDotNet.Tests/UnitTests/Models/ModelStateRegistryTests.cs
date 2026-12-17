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

    // A payload saved before an entry was declared: the old registry knew only "other".
    private static MemoryStream OlderPayload()
    {
        var older = new ModelStateRegistry<double>();
        older.DeclareInt32("other", () => 7, _ => { });
        return Write(older);
    }

    [Fact]
    public void AbsentInt32_InstallsItsOlderPayloadValue_AndAPresentValueWins()
    {
        int version = -1;
        var current = new ModelStateRegistry<double>();
        current.DeclareInt32("other", () => 7, _ => { });
        current.DeclareInt32("version", () => 1, v => version = v, whenAbsent: 0);

        using (var older = OlderPayload())
        using (var reader = new BinaryReader(older, System.Text.Encoding.UTF8, leaveOpen: true))
        {
            current.ReadBeforeParameters(reader);
        }

        Assert.Equal(0, version);

        using (var payload = Write(current))
        using (var reader = new BinaryReader(payload, System.Text.Encoding.UTF8, leaveOpen: true))
        {
            current.ReadBeforeParameters(reader);
        }

        Assert.Equal(1, version);
    }

    [Fact]
    public void AbsentRepair_RunsOnlyWhenDeclaredToRunForOlderPayloads()
    {
        int migrations = 0, plainRepairs = 0;
        var current = new ModelStateRegistry<double>();
        current.DeclareInt32("other", () => 7, _ => { });
        current.DeclareAfterParameterRestore("migrate", () => migrations++, runWhenAbsent: true);
        current.DeclareAfterParameterRestore("repair", () => plainRepairs++);

        using (var older = OlderPayload())
        using (var reader = new BinaryReader(older, System.Text.Encoding.UTF8, leaveOpen: true))
        {
            current.ReadBeforeParameters(reader);
            older.Position = 0;
            current.ReadAfterParameters(reader);
        }

        // Absent: the migration runs once, in the after-parameters phase only; the plain repair does not run.
        Assert.Equal(1, migrations);
        Assert.Equal(0, plainRepairs);

        using (var payload = Write(current))
        using (var reader = new BinaryReader(payload, System.Text.Encoding.UTF8, leaveOpen: true))
        {
            current.ReadAfterParameters(reader);
        }

        // Present: each runs once.
        Assert.Equal(2, migrations);
        Assert.Equal(1, plainRepairs);
    }

    [Fact]
    public void PayloadWithoutStateBlock_InstallsOlderPayloadValuesPerPhase()
    {
        int version = -1, migrations = 0;
        var current = new ModelStateRegistry<double>();
        current.DeclareInt32("version", () => 1, v => version = v, whenAbsent: 0);
        current.DeclareAfterParameterRestore("migrate", () => migrations++, runWhenAbsent: true);

        current.ReadWithoutStateBlock(restoreAfterParameters: false);
        Assert.Equal(0, version);
        Assert.Equal(0, migrations);

        current.ReadWithoutStateBlock(restoreAfterParameters: true);
        Assert.Equal(1, migrations);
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
