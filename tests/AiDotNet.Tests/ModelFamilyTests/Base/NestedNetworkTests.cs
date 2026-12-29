using System.Reflection;
using System.Runtime.ExceptionServices;
using AiDotNet.Diffusion.Conditioning;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Models;
using AiDotNet.NeuralNetworks;
using AiDotNet.SelfSupervisedLearning;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Generated;
using AiDotNet.Tokenization;
using AiDotNet.VisionLanguage.Encoders;
using AiDotNet.VisionLanguage.Interfaces;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.Base;

/// <summary>A model family fixture that can say what its model answers.</summary>
internal interface INestedNetworkFixture : IAsyncLifetime
{
    Type NumericType { get; }

    object CreateFixtureModel();

    /// <summary>An input the fixture's model takes.</summary>
    object CreateFixtureInput();

    double[] Answer(object model);
}

public abstract partial class NeuralNetworkModelTestBase<T> : INestedNetworkFixture
{
    Type INestedNetworkFixture.NumericType => typeof(T);

    object INestedNetworkFixture.CreateFixtureModel() => CreateNetwork();

    object INestedNetworkFixture.CreateFixtureInput() => CreateRandomTensor(EffectiveInputShape, ModelTestHelpers.CreateSeededRandom());

    double[] INestedNetworkFixture.Answer(object model)
    {
        var network = (INeuralNetworkModel<T>)model;
        network.SetTrainingMode(false);
        return network.Predict(CreateRandomTensor(EffectiveInputShape, ModelTestHelpers.CreateSeededRandom())).ToArray()
            .Select(value => ConvertToDouble(value)).ToArray();
    }
}

public abstract partial class DiffusionModelTestBase<TNum> : INestedNetworkFixture
{
    Type INestedNetworkFixture.NumericType => typeof(TNum);

    object INestedNetworkFixture.CreateFixtureModel() => CreateModel();

    object INestedNetworkFixture.CreateFixtureInput() => CreateRandomTensor(InputShape, ModelTestHelpers.CreateSeededRandom());

    double[] INestedNetworkFixture.Answer(object model)
        => PredictModel((IDiffusionModel<TNum>)model, CreateRandomTensor(InputShape, ModelTestHelpers.CreateSeededRandom())).ToArray()
            .Select(value => Convert.ToDouble(value, System.Globalization.CultureInfo.InvariantCulture)).ToArray();
}

/// <summary>The small Bark of its own tests, whose class compares it with the reference and shares no base class.</summary>
internal sealed class BarkModelFixture : INestedNetworkFixture
{
    public Type NumericType => typeof(float);

    public object CreateFixtureModel() => new AiDotNet.TextToSpeech.CodecBased.BarkModel<float>(AiDotNet.TextToSpeech.CodecBased.BarkOptions.TinyForTests());

    public object CreateFixtureInput() => new Tensor<float>(new[] { 1, 4 }, new Vector<float>(new float[] { 1, 2, 3, 4 }));

    public double[] Answer(object model)
    {
        var bark = (AiDotNet.TextToSpeech.CodecBased.BarkModel<float>)model;
        bark.SetTrainingMode(false);
        return bark.PredictSemanticLogits(new[] { 1, 2, 3, 4 }).ToArray().Select(value => (double)value).ToArray();
    }

    public Task InitializeAsync() => Task.CompletedTask;

    public Task DisposeAsync() => Task.CompletedTask;
}

public abstract partial class SelfSupervisedLearningMethodTestBase : INestedNetworkFixture
{
    Type INestedNetworkFixture.NumericType => typeof(double);

    object INestedNetworkFixture.CreateFixtureModel() => CreateMethod();

    object INestedNetworkFixture.CreateFixtureInput() => Batch(CreateMethod(), seed: 3);

    double[] INestedNetworkFixture.Answer(object model)
    {
        var method = (ISelfSupervisedLearningMethod<double>)model;
        return method.Encode(Batch(method, seed: 3)).ToArray();
    }

    Task IAsyncLifetime.InitializeAsync() => Task.CompletedTask;

    Task IAsyncLifetime.DisposeAsync() => Task.CompletedTask;
}

/// <summary>
/// A model that was given a trained network (a text encoder, a codec, a teacher) must answer the same after it was saved and
/// loaded in a new instance, or refuse the file with an error that names that network.
/// </summary>
public class NestedNetworkTests
{
    private const BindingFlags Instance = BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic;

    public static IEnumerable<object[]> Models() => GeneratedNestedNetworkModels.Rows;

    [Fact]
    public void Models_IncludeTheKnownOnes()
    {
        var names = new HashSet<string>(Models().Select(row => ((string)row[0]).Split('.').Last().Split('`')[0]), StringComparer.Ordinal);
        foreach (string known in new[] { "CATSeg", "LISA", "StableDiffusion15Model", "SDXLModel", "Qwen2Audio", "BYOL" })
            Assert.Contains(known, names);
    }

    /// <summary>What a new program does: it has the file and no network.</summary>
    [ScaledSkippableTheory(BaseTimeoutMilliseconds = 300000)]
    [MemberData(nameof(Models))]
    public Task LoadedFromTheFile_AnswersTheSameOrNamesTheNetwork(string model, string parameter)
        => CheckAsync(model, parameter, fromFile: true);

    /// <summary>What a program does that builds the model in code: its network has other weights until the file is loaded.</summary>
    [ScaledSkippableTheory(BaseTimeoutMilliseconds = 300000)]
    [MemberData(nameof(Models))]
    public Task LoadedIntoAModelWithAnotherNetwork_AnswersTheSameOrNamesTheNetwork(string model, string parameter)
        => CheckAsync(model, parameter, fromFile: false);

    public static IEnumerable<object[]> TextEncoderModels() => Models().Where(row => (string)row[1] == "textEncoder");

    /// <summary>The encoder is given with neither a loss nor an optimizer, which must not make the copy forget it.</summary>
    [ScaledSkippableTheory(BaseTimeoutMilliseconds = 300000)]
    [MemberData(nameof(TextEncoderModels))]
    public async Task Clone_KeepsTheTextEncoder(string model, string parameter)
    {
        await Task.Yield();
        var type = typeof(NeuralNetworkBase<>).Assembly.GetType(model, throwOnError: true)!;
        var fixture = Fixture(type);
        await fixture.InitializeAsync();
        object? copy = null;
        var (source, network) = BuildWith(fixture.CreateFixtureModel(), parameter, wanted => Network(wanted, fixture.NumericType, 1, type));
        try
        {
            copy = Unwrap(() => source.GetType().GetMethod("DeepCopy", Type.EmptyTypes)!.Invoke(source, null)!);
            var field = FieldHolding(source, network);
            Assert.NotNull(field);
            object? copied = field!.GetValue(copy);
            Assert.True(copied is not null, $"The copy of {type.Name} has no {parameter}.");
            Assert.Null(SavedAnswersTests.Difference(Probe(network, fixture.NumericType), Probe(copied!, fixture.NumericType)));
        }
        finally
        {
            (copy as IDisposable)?.Dispose();
            (source as IDisposable)?.Dispose();
            await fixture.DisposeAsync();
        }
    }

    public static IEnumerable<object[]> DiffusionModels()
        => typeof(NeuralNetworkBase<>).Assembly.GetTypes()
            .Where(type => type is { IsAbstract: false, IsPublic: true, IsGenericTypeDefinition: true } && IsDiffusionModel(type))
            .Select(type => type.FullName!).OrderBy(name => name, StringComparer.Ordinal).Select(name => new object[] { name });

    private static bool IsDiffusionModel(Type type)
    {
        for (var current = type.BaseType; current is not null; current = current.BaseType)
            if (current.IsGenericType && current.GetGenericTypeDefinition() == typeof(AiDotNet.Diffusion.DiffusionModelBase<>)) return true;
        return false;
    }

    /// <summary>The fixtures have small networks of their own, so a model the constructor makes by default does not fit the file.</summary>
    [ScaledSkippableTheory(BaseTimeoutMilliseconds = 300000)]
    [MemberData(nameof(DiffusionModels))]
    public async Task DiffusionModel_LoadedFromItsFile_AnswersTheSame(string model)
    {
        await Task.Yield();
        var fixture = Fixture(typeof(NeuralNetworkBase<>).Assembly.GetType(model, throwOnError: true)!);
        await fixture.InitializeAsync();
        object? saved = null, loaded = null;
        try
        {
            saved = fixture.CreateFixtureModel();
            double[] answers = fixture.Answer(saved);
            byte[] file = ((IModelSerializer)saved).Serialize();
            using var payload = new MemoryStream(file, writable: false);
            loaded = Generic(nameof(CreateFromFile), fixture.NumericType, saved.GetType(), payload)!;
            ((IModelSerializer)loaded).Deserialize(file);
            Assert.Null(SavedAnswersTests.Difference(answers, fixture.Answer(loaded)));
        }
        finally
        {
            (loaded as IDisposable)?.Dispose();
            (saved as IDisposable)?.Dispose();
            await fixture.DisposeAsync();
        }
    }

    private static async Task CheckAsync(string model, string parameter, bool fromFile)
    {
        await Task.Yield();
        var type = typeof(NeuralNetworkBase<>).Assembly.GetType(model, throwOnError: true)!;
        var fixture = Fixture(type);
        await fixture.InitializeAsync();
        object? trained = null, loaded = null;
        try
        {
            (trained, object network) = BuildWith(fixture.CreateFixtureModel(), parameter, wanted => Network(wanted, fixture.NumericType, 1, type));
            double[] answers = fixture.Answer(trained);
            double[] nested = Probe(network, fixture.NumericType);
            byte[] file = ((IModelSerializer)trained).Serialize();
            if (!fromFile)
            {
                // Setup and warm-up failures are not refusals to read the saved network.
                (loaded, object otherNetwork) = BuildWith(fixture.CreateFixtureModel(), parameter,
                    wanted => Network(wanted, fixture.NumericType, 2, trained.GetType()));
                fixture.Answer(loaded);
                Probe(otherNetwork, fixture.NumericType);
            }
            try
            {
                if (fromFile)
                {
                    using var payload = new MemoryStream(file, writable: false);
                    loaded = Generic(nameof(CreateFromFile), fixture.NumericType, trained.GetType(), payload) ?? throw new InvalidOperationException($"No saved instance of {type.Name} was constructed.");
                    using (SerializedArchitectureAdoption.Begin()) ((IModelSerializer)loaded).Deserialize(file);
                }
                else
                {
                    if (loaded is not IModelSerializer receiver) throw new InvalidOperationException($"Missing receiver for {type.Name}.");
                    receiver.Deserialize(file);
                }
            }
            catch (Exception refusal) when (Names(refusal, parameter, network))
            {
                return;
            }

            Assert.Null(SavedAnswersTests.Difference(answers, fixture.Answer(loaded)));
            // A prompt or a codec is not part of every prediction, so the network itself is asked as well.
            if (FieldHolding(trained, network) is not { } field) return;
            object? restored = field.GetValue(loaded);
            Assert.True(restored is not null, $"{type.Name} was loaded without its {parameter} and gave no error.");
            string? difference = SavedAnswersTests.Difference(nested, Probe(restored!, fixture.NumericType));
            Assert.True(difference is null, $"The {parameter} of the loaded {type.Name} answers differently: {difference}");
        }
        finally
        {
            (loaded as IDisposable)?.Dispose();
            (trained as IDisposable)?.Dispose();
            await fixture.DisposeAsync();
        }
    }

    // The message must tell the reader which network is missing. A crash inside the load does not.
    private static bool Names(Exception refusal, string parameter, object network)
        => refusal is InvalidOperationException or NotSupportedException or ArgumentException
            // A fixture's own stub, which no file can hold.
            && (refusal.Message.IndexOf(" AiDotNet.Tests.", StringComparison.Ordinal) >= 0
                || refusal.Message.IndexOf(parameter, StringComparison.OrdinalIgnoreCase) >= 0
                || refusal.Message.IndexOf(network.GetType().Name.Split('`')[0], StringComparison.Ordinal) >= 0);

    private static INestedNetworkFixture Fixture(Type model)
    {
        // Two models of one name differ in their namespace: the second fixture has its last part in front.
        string bare = model.Name.Split('`')[0];
        string[] names = { bare + "Tests", model.Namespace!.Split('.').Last() + bare + "Tests", bare + "Fixture" };
        foreach (var type in typeof(NestedNetworkTests).Assembly.GetTypes()
            .Where(type => !type.IsAbstract && names.Contains(type.Name) && typeof(INestedNetworkFixture).IsAssignableFrom(type)))
        {
            var fixture = (INestedNetworkFixture)Activator.CreateInstance(type)!;
            object created = fixture.CreateFixtureModel();
            bool fits = created.GetType().IsGenericType && created.GetType().GetGenericTypeDefinition() == model;
            (created as IDisposable)?.Dispose();
            if (fits) return fixture;
        }

        throw new InvalidOperationException($"{model.FullName} takes a network and has no model family fixture, so nothing checks what it saves of it.");
    }

    /// <summary>Builds the fixture's model once more, with a network of the test in place of <paramref name="parameter"/>.</summary>
    private static (object Model, object Network) BuildWith(object source, string parameter, Func<Type, object> create)
    {
        var type = source.GetType();
        foreach (var candidate in CloneRegistry.GetPlan(type).ConstructorCandidates)
        {
            var arguments = new object?[candidate.Count];
            bool readable = true;
            for (int i = 0; i < arguments.Length && readable; i++)
            {
                if (candidate[i] == CloneEngine.UseDefault) arguments[i] = Type.Missing;
                else readable = CloneEngine.TryReadMember(type, candidate[i], source, out arguments[i]);
            }

            if (!readable || CloneEngine.MatchConstructor(type, candidate, arguments) is not { } constructor) continue;
            int index = Array.FindIndex(constructor.GetParameters(), p => p.Name == parameter);
            if (index < 0) continue;
            object network = create(constructor.GetParameters()[index].ParameterType);
            arguments[index] = network;
            return (Unwrap(() => constructor.Invoke(BindingFlags.OptionalParamBinding, null, arguments, null)), network);
        }

        // A recorded constructor is not replayed with a missing optimizer or loss, which a caller may well pass as null.
        // One that takes the options first: without them the model has its published size.
        foreach (var constructor in type.GetConstructors().OrderBy(c => c.GetParameters().All(p => p.Name != "options")).ThenBy(c => c.GetParameters().Length))
        {
            var parameters = constructor.GetParameters();
            int index = Array.FindIndex(parameters, p => p.Name == parameter);
            // One with a required path reads an ONNX file, which has no network of its own to save.
            if (index < 0 || parameters.Any(p => p.ParameterType == typeof(string) && !p.HasDefaultValue)) continue;
            // The optimizer and loss it holds are its own defaults, which a caller does not pass either.
            var arguments = parameters.Select(p => (p.Name is "optimizer" or "lossFunction" ? null : HeldFor(type, p, source))
                ?? (p.HasDefaultValue ? Type.Missing : null)).ToArray();
            object network = create(parameters[index].ParameterType);
            arguments[index] = network;
            return (Unwrap(() => constructor.Invoke(BindingFlags.OptionalParamBinding, null, arguments, null)), network);
        }

        throw new InvalidOperationException($"No public constructor of {type.Name} takes {parameter}.");
    }

    private static object? HeldFor(Type type, ParameterInfo parameter, object source)
    {
        string name = parameter.Name ?? string.Empty;
        if (name.Length == 0) return null;
        foreach (string member in new[] { char.ToUpperInvariant(name[0]) + name.Substring(1), "_" + name })
            if (CloneEngine.TryReadMember(type, member, source, out object? value) && parameter.ParameterType.IsInstanceOfType(value)) return value;
        return null;
    }

    private static FieldInfo? FieldHolding(object model, object network)
    {
        for (var type = model.GetType(); type is not null; type = type.BaseType)
            foreach (var field in type.GetFields(Instance | BindingFlags.DeclaredOnly))
                if (!field.FieldType.IsValueType && ReferenceEquals(field.GetValue(model), network)) return field;
        return null;
    }

    private static object Network(Type wanted, Type numeric, int variant, Type owner) => Generic(nameof(CreateNetwork), numeric, wanted, variant, owner)!;

    private static double[] Probe(object network, Type numeric) => (double[])Generic(nameof(Ask), numeric, network)!;

    private static object? Generic(string method, Type numeric, params object[] arguments)
        => Unwrap(() => typeof(NestedNetworkTests).GetMethod(method, BindingFlags.Static | BindingFlags.NonPublic)!
            .MakeGenericMethod(numeric).Invoke(null, arguments)!);

    internal static object Unwrap(Func<object> call)
    {
        try
        {
            return call();
        }
        catch (TargetInvocationException error) when (error.InnerException is { } inner)
        {
            ExceptionDispatchInfo.Capture(inner).Throw();
            throw;
        }
    }

    private static object CreateFromFile<T>(Type model, Stream payload) => ModelTypeRegistry.CreateInstance<T>(model, payload);

    private static object CreateNetwork<T>(Type wanted, int variant, Type owner)
    {
        // The widths these models, or the small ones of their fixtures, insist on: of the text states or of the pooled prompt.
        string ownerName = owner.Name.Split('`')[0];
        int hidden = ownerName == "UpscaleAVideoModel" ? 1024 : 16;
        int projection = ownerName switch
        {
            "Qwen2Audio" or "YuE" or "AudioFlamingo2" => 32,
            "Pengi" => 128,
            "ACEStep" => 768,
            "SDXLModel" => 1280,
            "MusicFlamingo" => 2048,
            "SALMONN" => 4096,
            _ => 16,
        };
        object network = new Func<object>[]
            {
                () => new CLIPTextConditioner<T>(ClipTokenizerFactory.CreateSimple(), options: new CLIPTextConditionerOptions
                    { HiddenSize = hidden, NumLayers = 1, NumHeads = 2, IntermediateSize = 32, ProjectionSize = projection }),
                () => new MedCLIP<T>(
                    new NeuralNetworkArchitecture<T>(InputType.ThreeDimensional, NeuralNetworkTaskType.ImageClassification,
                        inputHeight: 32, inputWidth: 32, inputDepth: 3, outputSize: 16),
                    new MedCLIPOptions
                    {
                        ImageSize = 32, TextEmbeddingDim = 16, ProjectionDim = 16, VocabSize = 200,
                        NumTextLayers = 2, NumTextHeads = 2, MaxSequenceLength = 32, DropoutRate = 0,
                    }),
                // The MAE fixture encodes a flattened 2x2 patch and reconstructs four values.
                () => ownerName == "MAE" ? SslFixtureParts.Encoder(4, 4) : SslFixtureParts.Encoder(),
                () => new AiDotNet.ProgramSynthesis.Engines.CodeBERT<T>(new AiDotNet.ProgramSynthesis.Models.CodeSynthesisArchitecture<T>(
                    AiDotNet.ProgramSynthesis.Enums.SynthesisType.Neural, AiDotNet.ProgramSynthesis.Enums.ProgramLanguage.Python,
                    AiDotNet.ProgramSynthesis.Enums.CodeTask.Completion, numEncoderLayers: 1, numDecoderLayers: 0, numHeads: 2, modelDimension: 16,
                    feedForwardDimension: 32, maxSequenceLength: 32, vocabularySize: 128, dropoutRate: 0.0)),
            }
            .Zip(new[] { typeof(CLIPTextConditioner<T>), typeof(MedCLIP<T>), typeof(NeuralNetwork<double>), typeof(AiDotNet.ProgramSynthesis.Engines.CodeBERT<T>) },
                (create, type) => (Create: create, Type: type))
            // A conditioner is a network too, but not one that takes an image or a feature vector.
            .Where(choice => wanted.IsAssignableFrom(choice.Type) && (choice.Type == typeof(NeuralNetwork<double>) || wanted != typeof(INeuralNetwork<T>))).Select(choice => choice.Create()).FirstOrDefault()
            ?? HeldByFixture(wanted, owner) ?? FromFixture<T>(wanted);

        // Layers get their weights on the first use; then every weight is moved, so that no new network has the same ones.
        // In inference mode, so that the tests see what is saved and not what training mode changes.
        (network as NeuralNetworkBase<T>)?.SetTrainingMode(false);
        Ask<T>(network);
        if (network is not IParameterSource<T> weights) return network;
        var values = weights.GetParameters();
        var numbers = MathHelper.GetNumericOperations<T>();
        for (int i = 0; i < values.Length; i++)
            values[i] = numbers.FromDouble((0.7 * numbers.ToDouble(values[i])) + (0.05 * Math.Sin((0.37 * i) + variant)));
        weights.SetParameters(values);
        return network;
    }

    // A network of one certain class has to fit its owner's other parts, as the one the owner's fixture makes does.
    private static object? HeldByFixture(Type wanted, Type owner)
    {
        if (wanted.IsInterface || wanted.IsAbstract) return null;
        object model = Fixture(owner.IsGenericType ? owner.GetGenericTypeDefinition() : owner).CreateFixtureModel();
        for (var type = model.GetType(); type is not null; type = type.BaseType)
            foreach (var field in type.GetFields(Instance | BindingFlags.DeclaredOnly))
                if (wanted.IsAssignableFrom(field.FieldType) && field.GetValue(model) is { } held) return held;
        return null;
    }

    // An own network for a role only few networks have, such as an OCR model or a codec: the small one of its family fixture.
    private static object FromFixture<T>(Type wanted)
    {
        foreach (var type in typeof(NeuralNetworkBase<>).Assembly.GetTypes()
            .Where(type => type is { IsAbstract: false, IsPublic: true, IsGenericTypeDefinition: true } && type.GetGenericArguments().Length == 1
                && type.GetGenericArguments()[0].GetGenericParameterConstraints().Length == 0
                && wanted.IsAssignableFrom(type.MakeGenericType(typeof(T))))
            .OrderBy(type => type.FullName, StringComparer.Ordinal))
        {
            var fixture = typeof(NestedNetworkTests).Assembly.GetTypes()
                .FirstOrDefault(candidate => !candidate.IsAbstract && candidate.Name == type.Name.Split('`')[0] + "Tests"
                    && typeof(INestedNetworkFixture).IsAssignableFrom(candidate));
            if (fixture is null) continue;
            var maker = (INestedNetworkFixture)Activator.CreateInstance(fixture)!;
            object network = maker.CreateFixtureModel();
            if (wanted.IsInstanceOfType(network))
            {
                // Its layers get their sizes and weights from the first input.
                maker.Answer(network);
                return network;
            }

            (network as IDisposable)?.Dispose();
        }

        throw new InvalidOperationException($"No model family fixture makes a {wanted}. Add a small one to {nameof(CreateNetwork)}.");
    }

    /// <summary>What a network answers in its own role; of one without a known role, its weights.</summary>
    private static double[] Ask<T>(object network)
    {
        const string text = "a small red car";
        var numbers = MathHelper.GetNumericOperations<T>();
        var answers = network switch
        {
            IConditioningModule<T> conditioner => conditioner.EncodeText(conditioner.Tokenize(text)).ToArray(),
            ITextEncoder<T> encoder => encoder.EncodeText(text).ToArray(),
            IParameterSource<T> weights => weights.GetParameters().ToArray(),
            _ => Array.Empty<T>(),
        };
        return answers.Select(value => numbers.ToDouble(value)).ToArray();
    }

    [Fact]
    public void InvalidSegmentTableRestoresTheCallersDiffusionContext()
    {
        var flag = typeof(CloneEngine).GetField("t_diffusionFile", BindingFlags.Static | BindingFlags.NonPublic)
            ?? throw new MissingFieldException("t_diffusionFile");
        var previous = flag.GetValue(null);
        try
        {
            flag.SetValue(null, false);
            using var data = new MemoryStream();
            NestedNetworkSegments.Write(data, new Action<Stream>[] { stream => stream.WriteByte(1) });
            var bytes = data.ToArray();
            bytes[1] = 200; // The first segment now claims more bytes than precede the table.
            var registry = new ModelStateRegistry<float>();
            registry.DeclareString("label", () => "one", _ => { });
            using var damaged = new MemoryStream(ModelStateEnvelope.AppendOwned(registry, bytes));
            Assert.Throws<InvalidDataException>(() =>
                CloneEngine.BuildFromFile(Array.Empty<byte>(), typeof(IDiffusionModel<float>), damaged));
            Assert.False(Assert.IsType<bool>(flag.GetValue(null)));
        }
        finally
        {
            flag.SetValue(null, previous);
        }
    }

    [Fact]
    public void SharedLayersDoNotCoverTheChildsLearnedLabels()
    {
        using var owner = new LabelNetwork(includeLayer: true);
        using var child = new LabelNetwork();
        Assert.True(((INestedWeightOwner)child).HasWeights);
        child.Layers.Add(owner.Layers[0]);
        try
        {
            Assert.False(((INestedWeightOwner)owner).SavesWeightsOf(child));
        }
        finally
        {
            child.Layers.Clear();
        }
    }

    [Fact]
    public void SharedChildRequiresMatchingLabelsButAllowsDifferentFitSeeds()
    {
        static MemoryStream Saved(string label, int seed)
        {
            var registry = new ModelStateRegistry<float>();
            registry.DeclareString("label", () => label, _ => { });
            registry.DeclareSeed("UsedSeed", () => seed, _ => { });
            return new MemoryStream(ModelStateEnvelope.AppendOwned(registry, Array.Empty<byte>()));
        }

        using var child = new LabelNetwork();
        using var first = Saved("car", 1);
        using var equivalent = Saved("car", 2);
        using var different = Saved("bus", 1);
        Assert.True(child.HasSameNestedState(first, equivalent));
        Assert.False(child.HasSameNestedState(first, different));
    }

    [Fact]
    public void RebuildDropsCachedChildrenInsideOptionsListsAndMaps()
    {
        // Exercise the private serialized graph without requiring a particular model's optimizer to trigger a rebuild.
        var type = typeof(CloneEngine).GetNestedType("SavedReference", BindingFlags.NonPublic)
            ?? throw new TypeLoadException("SavedReference");
        PropertyInfo Property(string name) => type.GetProperty(name) ?? throw new MissingMemberException(type.FullName, name);
        var kind = Property("Kind").PropertyType;
        object Reference(string name) => Activator.CreateInstance(type, Enum.Parse(kind, name), "child")
            ?? throw new InvalidOperationException("Could not create a construction reference.");
        var options = Reference("Options");
        var part = Reference("PartWithWeights");
        var model = Reference("ModelWithWeights");
        var cache = Property("Restored");
        cache.SetValue(part, new object());
        cache.SetValue(model, new object());
        var properties = Assert.IsType<List<KeyValuePair<string, object?>>>(Property("Properties").GetValue(options));
        var hidden = Assert.IsType<List<KeyValuePair<string, object?>>>(Property("Hidden").GetValue(options));
        properties.Add(new("parts", new List<object?> { part }));
        hidden.Add(new("models", new List<KeyValuePair<string, object?>> { new("model", model) }));

        var clear = typeof(CloneEngine).GetMethod("ClearRestored", BindingFlags.NonPublic | BindingFlags.Static)
            ?? throw new MissingMethodException("ClearRestored");
        clear.Invoke(null, new[] { options });
        Assert.Null(cache.GetValue(part));
        Assert.Null(cache.GetValue(model));
    }

    [AiDotNet.Attributes.TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = AiDotNet.Attributes.TensorLayoutDirection.Input, BatchOptional = true)]
    [AiDotNet.Attributes.TensorLayout(TensorAxis.Batch, TensorAxis.Features, Direction = AiDotNet.Attributes.TensorLayoutDirection.Output, BatchOptional = true)]
    private sealed class LabelNetwork : NeuralNetworkBase<float>
    {
        private string? _label = "car";

        public LabelNetwork(bool includeLayer = false) : base(new AiDotNet.LossFunctions.MeanSquaredErrorLoss<float>())
        {
            if (includeLayer) InitializeLayers();
        }

        protected override void InitializeLayers() => Layers.Add(new AiDotNet.NeuralNetworks.Layers.DenseLayer<float>(1));

        public override ModelMetadata<float> GetModelMetadata() => new();

        protected override void RegisterState(ModelStateRegistry<float> state)
        {
            base.RegisterState(state);
            state.DeclareString("label", () => _label, value => _label = value);
        }
    }
}
