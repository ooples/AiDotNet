using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using AiDotNet.Models;
using AiDotNet.NeuralNetworks;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Xunit;

namespace AiDotNet.Tests.Generators;

public sealed class ModelStateOwnershipContractTests
{
    public enum StorageMutability { Mutable, Readonly }
    public enum LegacyEnvelope { Absent, MissingRawFields }

    public interface IStateProbe : IDisposable
    {
        NeuralNetworkBase<float> GetModel();
        void SetRawState();
        float[] ReadRawState();
        double ReadScale();
        object[] ReadRawReferences();
    }

    public ModelStateOwnershipContractTests() => TestModuleInitializer.EnsureInitialized();

    [Theory]
    [InlineData(StorageMutability.Mutable)]
    [InlineData(StorageMutability.Readonly)]
    public void NeuralStateGenerationPersistsRawStorageButNotCanonicalLayerAliases(StorageMutability mutability)
    {
        var (_, generated) = CompileProbe(mutability);
        Assert.Contains("RawStateNetwork._tensor", generated, StringComparison.Ordinal);
        Assert.Contains("RawStateNetwork._vector", generated, StringComparison.Ordinal);
        Assert.Contains("RawStateNetwork._matrix", generated, StringComparison.Ordinal);
        Assert.DoesNotContain("RawStateNetwork._canonical", generated, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData(StorageMutability.Mutable)]
    [InlineData(StorageMutability.Readonly)]
    public void ActualGeneratedNeuralStateRoundTripsTensorVectorMatrixAndNativePrecision(StorageMutability mutability)
    {
        var (factory, _) = CompileProbe(mutability);
        using var source = factory();
        source.SetRawState();
        var expected = source.ReadRawState();
        double expectedScale = source.ReadScale();
        var bytes = source.GetModel().Serialize();
        using var restored = factory();
        var references = restored.ReadRawReferences();
        _ = restored.GetModel().GetParameters(); // Exercise a previously materialized parameter layout too.
        Assert.False(expected.SequenceEqual(restored.ReadRawState()));
        restored.GetModel().Deserialize(bytes);
        Assert.Equal(expected, restored.ReadRawState());
        Assert.Equal(expectedScale, restored.ReadScale());
        Assert.Equal(source.GetModel().GetParameters().ToArray(), restored.GetModel().GetParameters().ToArray());
        Assert.Single(restored.GetModel().Layers);
        if (mutability == StorageMutability.Readonly)
            for (int index = 0; index < references.Length; index++)
                Assert.Same(references[index], restored.ReadRawReferences()[index]);
    }

    [Theory]
    [InlineData(StorageMutability.Mutable, LegacyEnvelope.Absent)]
    [InlineData(StorageMutability.Readonly, LegacyEnvelope.Absent)]
    [InlineData(StorageMutability.Mutable, LegacyEnvelope.MissingRawFields)]
    [InlineData(StorageMutability.Readonly, LegacyEnvelope.MissingRawFields)]
    public void LegacyCheckpointsKeepConstructorValuesForRawFieldsTheyNeverStored(
        StorageMutability mutability, LegacyEnvelope envelope)
    {
        var (factory, _) = CompileProbe(mutability);
        using var source = factory();
        source.SetRawState();
        // Strip the additive envelope without altering the real layer-format payload. This
        // deliberately models missing historical state, not recovery of values never saved.
        byte[] legacy = ModelStateEnvelope.Extract(new ModelStateRegistry<float>(), source.GetModel().Serialize());
        if (envelope == LegacyEnvelope.MissingRawFields)
        {
            var partialState = new ModelStateRegistry<float>();
            partialState.DeclareDouble("RawStateNetwork._scale", source.ReadScale, _ => { });
            legacy = ModelStateEnvelope.Append(partialState, legacy);
        }

        using var restored = factory();
        var constructorValues = restored.ReadRawState();
        var constructorReferences = restored.ReadRawReferences();
        restored.GetModel().Deserialize(legacy);
        Assert.Equal(constructorValues, restored.ReadRawState());
        Assert.Equal(envelope == LegacyEnvelope.MissingRawFields ? source.ReadScale() : 0.25, restored.ReadScale());
        Assert.Equal(source.GetModel().Layers[0].GetParameters().ToArray(),
            restored.GetModel().Layers[0].GetParameters().ToArray());
        for (int index = 0; index < constructorReferences.Length; index++)
            Assert.Same(constructorReferences[index], restored.ReadRawReferences()[index]);
    }

    [Fact]
    public void FlatCheckpointOwnerPersistsRawStorageExactlyOnceThroughItsParameterRegistry()
    {
        const string source = """
            using AiDotNet.Attributes;
            using AiDotNet.Models;
            using AiDotNet.Tensors.LinearAlgebra;
            namespace AiDotNet.Tests.GeneratedOwnership;
            public partial class FlatStateModel : VectorModel<float>
            {
                [TrainableParameter] private readonly Tensor<float> _tensor = new(new[] { 3 });
                [TrainableParameter] private readonly Vector<float> _vector = new(2);
                [TrainableParameter] private readonly Matrix<float> _matrix = new(2, 2);
                public FlatStateModel() : base(new Vector<float>(3)) { }
            }
            """;
        var (assembly, generated) = CompileSource(source);
        Assert.DoesNotContain("FlatStateModel._tensor", generated, StringComparison.Ordinal);
        Assert.DoesNotContain("FlatStateModel._vector", generated, StringComparison.Ordinal);
        Assert.DoesNotContain("FlatStateModel._matrix", generated, StringComparison.Ordinal);
        Type type = assembly.GetType("AiDotNet.Tests.GeneratedOwnership.FlatStateModel")
            ?? throw new InvalidOperationException("The generated flat-state model was not compiled.");
        using var model = Assert.IsAssignableFrom<VectorModel<float>>(Activator.CreateInstance(type));
        var values = model.GetParameters();
        Assert.True(values.Length >= 12, "The flat registry must actually contain all three raw storage fields.");
        for (int index = 0; index < values.Length; index++) values[index] = 20 + index;
        model.SetParameters(values);
        using var restored = Assert.IsAssignableFrom<VectorModel<float>>(Activator.CreateInstance(type));
        Assert.False(model.GetParameters().ToArray().SequenceEqual(restored.GetParameters().ToArray()));
        restored.Deserialize(model.Serialize());
        Assert.Equal(model.GetParameters().ToArray(), restored.GetParameters().ToArray());
    }

    [Fact]
    public void APartialTypeWhoseDeclarationsEachNameABaseIsEmittedOnce()
    {
        // A type may declare an interface in a second partial file with its own base list. The
        // generator emitted state once per such declaration, and the second AddSource of the same hint
        // name failed the generator for the whole compilation.
        const string source = """
            using AiDotNet.Enums;
            using AiDotNet.LossFunctions;
            using AiDotNet.NeuralNetworks;
            using AiDotNet.Tensors.LinearAlgebra;
            namespace AiDotNet.Tests.GeneratedOwnership;
            public interface ISecondFacet { int Facet { get; } }
            public partial class SplitStateNetwork : NeuralNetworkBase<float>
            {
                [AiDotNet.Attributes.TrainableParameter] private Tensor<float> _tensor = new(new[] { 3 });
                public SplitStateNetwork() : base(new NeuralNetworkArchitecture<float>(
                    inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.Regression,
                    inputSize: 4, outputSize: 1), new MeanSquaredErrorLoss<float>()) { }
                protected override void InitializeLayers() { }
                public override AiDotNet.Models.ModelMetadata<float> GetModelMetadata() => new() { Name = nameof(SplitStateNetwork) };
            }
            public partial class SplitStateNetwork : ISecondFacet
            {
                public int Facet => 1;
            }
            """;
        var (_, generated) = CompileSource(source);
        Assert.Contains("SplitStateNetwork._tensor", generated, StringComparison.Ordinal);
    }

    [Fact]
    public void NeuralStateGenerationLeavesRegisteredParameterComponentsToTheParameterRegistry()
    {
        // StableVideoSR registers its diffusion core as a parameter component. Carrying that
        // component as declared child state as well restored it twice, and its trained clone
        // failed on the chunk layout. The raw tensor beside it must still be declared.
        const string source = """
            using AiDotNet.Enums;
            using AiDotNet.Interfaces;
            using AiDotNet.LossFunctions;
            using AiDotNet.NeuralNetworks;
            using AiDotNet.Tensors.LinearAlgebra;
            namespace AiDotNet.Tests.GeneratedOwnership;
            public sealed class ProbeComponent : IParameterSource<float>
            {
                private Vector<float> _values = new(2);
                public long ParameterCount => _values.Length;
                public Vector<float> GetParameters() => _values;
                public void SetParameters(Vector<float> parameters) => _values = parameters;
            }
            public partial class ComponentNetwork : NeuralNetworkBase<float>
            {
                [AiDotNet.Attributes.TrainableParameter] private Tensor<float> _tensor = new(new[] { 3 });
                private ProbeComponent? _core = new();
                public ComponentNetwork() : base(new NeuralNetworkArchitecture<float>(
                    inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.Regression,
                    inputSize: 4, outputSize: 1), new MeanSquaredErrorLoss<float>()) { }
                protected override void RegisterComponents()
                {
                    if (_core is not null) RegisterParameterComponent("probe/core", _core);
                }
                protected override void InitializeLayers() { }
                public override AiDotNet.Models.ModelMetadata<float> GetModelMetadata() => new() { Name = nameof(ComponentNetwork) };
            }
            """;
        var (_, generated) = CompileSource(source);
        Assert.Contains("ComponentNetwork._tensor", generated, StringComparison.Ordinal);
        Assert.DoesNotContain("ComponentNetwork._core", generated, StringComparison.Ordinal);
    }

    [Fact]
    public void NonNeuralNonpartialReadonlyBuffersRetainTheirExistingPersistenceBoundary()
    {
        const string source = """
            using AiDotNet.Attributes;
            using AiDotNet.Models;
            using AiDotNet.Tensors.LinearAlgebra;
            namespace AiDotNet.Tests.GeneratedOwnership;
            // Like WeightedRegression's per-observation training buffer, this is not the
            // neural layer-checkpoint trunk corrected by this change. It is not migrated here.
            public class NonNeuralBufferModel : VectorModel<float>
            {
                [Buffer] private readonly Vector<float> _sampleWeights = new(3);
                public NonNeuralBufferModel() : base(new Vector<float>(3)) { }
            }
            """;
        var (_, generated) = CompileSource(source);
        Assert.DoesNotContain("NonNeuralBufferModel._sampleWeights", generated, StringComparison.Ordinal);
    }

    public interface IConstructorValueProbe
    {
        string ReadValues();
    }

    /// <summary>
    /// A constructor's copy of a size or setting must follow the file. DocOwl kept the sizes of the instance it was
    /// loaded into, because its copies were readonly and the generator passed over every readonly number.
    /// </summary>
    [Fact]
    public void ReadonlyValuesOfTheConstructorComeFromTheFile()
    {
        const string source = """
            using AiDotNet.Attributes;
            using AiDotNet.Enums;
            using AiDotNet.LossFunctions;
            using AiDotNet.NeuralNetworks;
            using AiDotNet.Tensors.LinearAlgebra;
            namespace AiDotNet.Tests.GeneratedOwnership;
            public partial class SizedNetwork<T> : NeuralNetworkBase<T>,
                AiDotNet.Tests.Generators.ModelStateOwnershipContractTests.IConstructorValueProbe
            {
                private readonly int _width;
                private readonly bool _causal;
                private readonly double _threshold;
                private readonly float _ratio;
                private readonly InputType _kind;
                private readonly int[] _stages;
                private readonly bool _useNativeMode;
                [External] private readonly int _device;
                public int Heads { get; }
                public int Twice => _width * 2;
                public SizedNetwork(int width, InputType kind) : base(new NeuralNetworkArchitecture<T>(
                    inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.Regression,
                    inputSize: 4, outputSize: 1), new MeanSquaredErrorLoss<T>())
                {
                    _width = width; _causal = width > 4; _threshold = width / 8.0; _ratio = width / 4f; _kind = kind;
                    _stages = new[] { width, 2 }; _useNativeMode = width > 4; _device = width; Heads = width + 1;
                }
                protected override void InitializeLayers() { }
                public override AiDotNet.Models.ModelMetadata<T> GetModelMetadata() => new() { Name = "SizedNetwork" };
                public string ReadValues() => string.Join("|", _width, _causal, _threshold * 8, _ratio * 4, _kind,
                    string.Join(",", _stages), Heads, Twice, _useNativeMode, _device);
            }
            """;
        var (assembly, generated) = CompileSource(source);
        Assert.DoesNotContain("SizedNetwork.Twice", generated, StringComparison.Ordinal);
        Type type = (assembly.GetType("AiDotNet.Tests.GeneratedOwnership.SizedNetwork`1")
            ?? throw new InvalidOperationException("The generated sized network was not compiled.")).MakeGenericType(typeof(float));

        using var saved = Assert.IsAssignableFrom<NeuralNetworkBase<float>>(
            Activator.CreateInstance(type, 6, AiDotNet.Enums.InputType.ThreeDimensional));
        using var loaded = Assert.IsAssignableFrom<NeuralNetworkBase<float>>(
            Activator.CreateInstance(type, 3, AiDotNet.Enums.InputType.OneDimensional));
        loaded.Deserialize(saved.Serialize());

        // The last two describe the receiving instance: how it runs, and a member marked as not the model's own.
        Assert.Equal("6|True|6|6|ThreeDimensional|6,2|7|12|False|3",
            Assert.IsAssignableFrom<IConstructorValueProbe>(loaded).ReadValues());
    }

    private static (Func<IStateProbe> Factory, string StateSource) CompileProbe(StorageMutability mutability)
    {
        string fieldModifier = mutability == StorageMutability.Readonly ? "readonly " : string.Empty;
        string source = $$"""
            using System;
            using System.Linq;
            using AiDotNet.Attributes;
            using AiDotNet.Enums;
            using AiDotNet.LossFunctions;
            using AiDotNet.NeuralNetworks;
            using AiDotNet.NeuralNetworks.Layers;
            using AiDotNet.Tensors.LinearAlgebra;

            namespace AiDotNet.Tests.GeneratedOwnership;

            public partial class RawStateNetwork : NeuralNetworkBase<float>,
                AiDotNet.Tests.Generators.ModelStateOwnershipContractTests.IStateProbe
            {
                [TrainableParameter] private {{fieldModifier}}Tensor<float> _tensor = new(new[] { 3 });
                [TrainableParameter] private {{fieldModifier}}Vector<float> _vector = new(2);
                [TrainableParameter] private {{fieldModifier}}Matrix<float> _matrix = new(2, 2);
                [TrainableParameter] private double _scale = 0.25;
                private readonly DenseLayer<float> _canonical;

                public RawStateNetwork() : base(new NeuralNetworkArchitecture<float>(
                    inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.Regression,
                    inputSize: 4, outputSize: 1), new MeanSquaredErrorLoss<float>())
                {
                    _canonical = new DenseLayer<float>(1, (AiDotNet.Interfaces.IActivationFunction<float>?)null);
                    Layers.Add(_canonical);
                    _ = _canonical.Forward(new Tensor<float>(new[] { 1, 4 }));
                }

                public NeuralNetworkBase<float> GetModel() => this;
                protected override void InitializeLayers() { }
                public override AiDotNet.Models.ModelMetadata<float> GetModelMetadata() => new() { Name = nameof(RawStateNetwork) };
                public void SetRawState()
                {
                    for (int index = 0; index < _tensor.Length; index++) _tensor[index] = 10.0f + index;
                    for (int index = 0; index < _vector.Length; index++) _vector[index] = 20.0f + index;
                    for (int row = 0; row < 2; row++)
                        for (int column = 0; column < 2; column++) _matrix[row, column] = 30.0f + row * 2 + column;
                    _scale = 16777217.125;
                }
                public float[] ReadRawState() => _tensor.ToArray().Concat(_vector.ToArray())
                    .Concat(new[] { _matrix[0, 0], _matrix[0, 1], _matrix[1, 0], _matrix[1, 1] }).ToArray();
                public double ReadScale() => _scale;
                public object[] ReadRawReferences() => new object[] { _tensor, _vector, _matrix };
            }
            """;

        var (loaded, state) = CompileSource(source);
        var type = loaded.GetType("AiDotNet.Tests.GeneratedOwnership.RawStateNetwork", throwOnError: true)
            ?? throw new InvalidOperationException("The real generated state probe was not emitted.");
        IStateProbe Factory() => Activator.CreateInstance(type) as IStateProbe
            ?? throw new InvalidOperationException("The generated state probe has the wrong runtime contract.");
        return (Factory, state);
    }

    private static (Assembly Assembly, string StateSource) CompileSource(string source)
    {
        var paths = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        var references = new List<MetadataReference>();
        var trusted = AppContext.GetData("TRUSTED_PLATFORM_ASSEMBLIES") as string;
        if (trusted is not null)
            foreach (string path in trusted.Split(Path.PathSeparator))
                if (paths.Add(path)) references.Add(global::AiDotNet.Tests.Generators.CachedMetadataReference.FromFile(path));
        foreach (var assembly in AppDomain.CurrentDomain.GetAssemblies())
            if (!assembly.IsDynamic && !string.IsNullOrEmpty(assembly.Location) && paths.Add(assembly.Location))
                references.Add(global::AiDotNet.Tests.Generators.CachedMetadataReference.FromFile(assembly.Location));
        // Generated in-library models use internal ownership helpers. Reuse the repository's
        // existing test-friend identity without changing or widening that production boundary.
        var compilation = CSharpCompilation.Create("AiDotNetTestConsole",
            new[] { CSharpSyntaxTree.ParseText(source) }, references,
            new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary, nullableContextOptions: NullableContextOptions.Enable));
        var stateGenerator = new AiDotNet.Generators.ModelStateGenerator().AsSourceGenerator();
        GeneratorDriver driver = CSharpGeneratorDriver.Create(
            new AiDotNet.Generators.ModelParameterGenerator().AsSourceGenerator(), stateGenerator);
        driver = driver.RunGeneratorsAndUpdateCompilation(compilation, out var output, out var generatorDiagnostics);
        Assert.Empty(generatorDiagnostics.Where(diagnostic => diagnostic.Severity == DiagnosticSeverity.Error));
        // A generator that throws is reported only as warning CS8785 here and contributes nothing, so
        // a probe would silently test a compilation the generator never reached.
        Assert.All(driver.GetRunResult().Results, result => Assert.True(result.Exception is null,
            $"{result.Generator.GetGeneratorType().Name} threw: {result.Exception}"));
        Assert.Empty(output.GetDiagnostics().Where(diagnostic => diagnostic.Severity == DiagnosticSeverity.Error));
        using var stream = new MemoryStream();
        var emitted = output.Emit(stream);
        Assert.True(emitted.Success, string.Join(Environment.NewLine, emitted.Diagnostics));
        var loaded = Assembly.Load(stream.ToArray());
        string state = string.Join(Environment.NewLine, Assert.Single(driver.GetRunResult().Results,
                result => ReferenceEquals(result.Generator, stateGenerator)).GeneratedSources
            .Select(result => result.SourceText.ToString()));
        return (loaded, state);
    }
}
