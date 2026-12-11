using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using AiDotNet.Diffusion;
using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Diffusion.VAE;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.ReinforcementLearning.Agents.DuelingDQN;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Serialization;

/// <summary>
/// A model's weights have one persistence owner. The noise-predictor, diffusion and VAE bases write every
/// layer and registered component in their parameter payload, so the generated declared-state block must
/// not carry those same weights again. It did: each save wrote them twice and built a flat copy of each.
/// These tests pin the single owner, prove every affected model still round-trips, and prove files written
/// with the duplicated block still load.
/// </summary>
public class DeclaredStateOwnershipTests
{
    private const int Timestep = 5;

    // One small configuration per concrete noise predictor. The row list comes from reflection, not from
    // this table, so a new predictor without an entry here fails the round-trip theory by name.
    private static readonly Dictionary<Type, Func<int, (NoisePredictorBase<double> Model, int[] Input)>> PredictorFactories = new()
    {
        [typeof(UNetNoisePredictor<>)] = seed => (new UNetNoisePredictor<double>(
            inputChannels: 4, outputChannels: 4, baseChannels: 8, channelMultipliers: new[] { 1, 2 }, numResBlocks: 1,
            attentionResolutions: new[] { 1 }, contextDim: 0, numHeads: 2, inputHeight: 8, seed: seed), new[] { 1, 4, 8, 8 }),
        [typeof(DiTNoisePredictor<>)] = seed => (new DiTNoisePredictor<double>(
            inputChannels: 4, hiddenSize: 16, numLayers: 1, numHeads: 2, patchSize: 2, contextDim: 16,
            latentSpatialSize: 8, seed: seed), new[] { 1, 4, 8, 8 }),
        [typeof(SiTPredictor<>)] = seed => (new SiTPredictor<double>(
            inputChannels: 4, hiddenSize: 16, numLayers: 1, numHeads: 2, seed: seed), new[] { 1, 4, 32, 32 }),
        [typeof(UViTNoisePredictor<>)] = seed => (new UViTNoisePredictor<double>(
            inputChannels: 4, hiddenSize: 16, numLayers: 2, numHeads: 2, patchSize: 2, contextDim: 0,
            latentSpatialSize: 8, seed: seed), new[] { 1, 4, 8, 8 }),
        [typeof(FlagDiTPredictor<>)] = seed => (new FlagDiTPredictor<double>(
            inputChannels: 4, hiddenSize: 32, numLayers: 1, numHeads: 4, numKVHeads: 2, contextDim: 32,
            latentSize: 8, seed: seed), new[] { 1, 4, 8, 8 }),
        [typeof(MMDiTNoisePredictor<>)] = seed => (new MMDiTNoisePredictor<double>(
            inputChannels: 4, hiddenSize: 32, numJointLayers: 1, numSingleLayers: 1, numHeads: 4, patchSize: 2,
            contextDim: 32, seed: seed), new[] { 1, 4, 8, 8 }),
        [typeof(AsymmDiTPredictor<>)] = seed => (new AsymmDiTPredictor<double>(
            inputChannels: 4, hiddenSize: 32, numLayers: 1, numHeads: 4, contextDim: 32, seed: seed), new[] { 1, 4, 8, 8 }),
        [typeof(MMDiTXNoisePredictor<>)] = seed => (new MMDiTXNoisePredictor<double>(
            MMDiTXVariant.Medium, inputChannels: 4, patchSize: 2, contextDim: 32, seed: seed,
            hiddenSizeOverride: 32, numLayersOverride: 1, numHeadsOverride: 4), new[] { 1, 4, 8, 8 }),
        [typeof(EMMDiTPredictor<>)] = seed => (new EMMDiTPredictor<double>(
            inputChannels: 4, contextDim: 32, seed: seed, hiddenSizeOverride: 32, numLayersOverride: 1,
            numHeadsOverride: 4), new[] { 1, 4, 8, 8 }),
        [typeof(FluxDoubleStreamPredictor<>)] = seed => (new FluxDoubleStreamPredictor<double>(
            inputChannels: 4, hiddenSize: 32, numJointLayers: 1, numSingleLayers: 1, numHeads: 4, patchSize: 2,
            contextDim: 32, seed: seed), new[] { 1, 4, 8, 8 }),
        [typeof(VideoUNetPredictor<>)] = seed => (new VideoUNetPredictor<double>(
            inputChannels: 2, outputChannels: 2, baseChannels: 8, channelMultipliers: new[] { 1 }, numResBlocks: 1,
            attentionResolutions: new int[0], numTemporalLayers: 1, contextDim: 0, numHeads: 1,
            supportsImageConditioning: false, inputHeight: 4, inputWidth: 4, numFrames: 3, clipTokenLength: 1,
            seed: seed), new[] { 1, 2, 3, 4, 4 }),
    };

    /// <summary>Every concrete NoisePredictorBase in the library, found by reflection.</summary>
    public static TheoryData<string> AllNoisePredictors()
    {
        var data = new TheoryData<string>();
        foreach (var type in ConcreteSubclassesOf(typeof(NoisePredictorBase<>)))
            data.Add(type.FullName ?? type.Name);
        return data;
    }

    [Theory]
    [MemberData(nameof(AllNoisePredictors))]
    public void NoisePredictor_SaveThenLoadIntoAFreshInstance_PredictsIdentically(string typeName)
    {
        var definition = ConcreteSubclassesOf(typeof(NoisePredictorBase<>)).Single(t => (t.FullName ?? t.Name) == typeName);
        Assert.True(PredictorFactories.TryGetValue(definition, out var factory),
            $"{typeName} has no small configuration in {nameof(PredictorFactories)}; add one so its save/load is covered.");

        var (source, inputShape) = factory(1);
        var input = Filled(inputShape, seed: 3);
        source.PredictNoise(input, Timestep); // resolve lazily-shaped layers before reading the surface
        Randomize(source, seed: 11);
        var expected = source.PredictNoise(input, Timestep);
        Assert.True(MaxAbs(expected) > 0, $"{typeName}: the prediction is all zeros, so equality would be vacuous.");

        string path = Path.Combine(Path.GetTempPath(), $"declared-state-{Guid.NewGuid():N}.aimf");
        try
        {
            source.SaveModel(path);
            var (loaded, _) = factory(2);
            loaded.LoadModel(path);

            AssertSameValues(source.GetParameters(), loaded.GetParameters(), typeName + " parameters");
            var actual = loaded.PredictNoise(input, Timestep);
            Assert.Equal(expected.Length, actual.Length);
            for (int i = 0; i < expected.Length; i++)
                Assert.Equal(expected[i], actual[i], 12);
        }
        finally
        {
            if (File.Exists(path)) File.Delete(path);
        }
    }

    /// <summary>
    /// The structural guarantee, over every concrete model on the three registry-owning diffusion bases: no
    /// declared-state entry names a layer or parameter-source component, because the payload already owns it.
    /// </summary>
    [Fact]
    public void DiffusionVaeAndPredictorBases_DeclareNoLayerOrComponentWeightsAsState()
    {
        var violations = new List<string>();
        int inspected = 0;
        foreach (var openBase in new[] { typeof(NoisePredictorBase<>), typeof(DiffusionModelBase<>), typeof(VAEModelBase<>) })
        {
            foreach (var definition in ConcreteSubclassesOf(openBase))
            {
                var closed = definition.IsGenericTypeDefinition ? definition.MakeGenericType(typeof(double)) : definition;
                foreach (var name in DeclaredEntryNames(closed))
                {
                    var field = ResolveDeclaredField(closed, name);
                    if (field is not null && IsComponentWeights(field.FieldType))
                        violations.Add($"{closed.Name}: {name} ({field.FieldType.Name})");
                }
                inspected++;
            }
        }

        Assert.True(inspected > 50, $"Only {inspected} models were inspected; the reflection scan is not finding the bases.");
        Assert.True(violations.Count == 0,
            "Declared state repeats weights the parameter payload already writes:\n" + string.Join("\n", violations));
    }

    [Fact]
    public void Predictor_FileWithTheOldDuplicatedEntries_StillLoads()
    {
        var (source, inputShape) = PredictorFactories[typeof(UNetNoisePredictor<>)](1);
        var input = Filled(inputShape, seed: 3);
        source.PredictNoise(input, Timestep);
        Randomize(source, seed: 13);
        var expected = source.PredictNoise(input, Timestep);
        int cleanLength = source.Serialize().Length;

        // Reproduce what the old generated code wrote: the same four layers declared again, by their old names.
        var legacy = AddLegacyLayerEntries(source, typeof(NoisePredictorBase<double>), "UNetNoisePredictor",
            "_inputConv", "_outputConv", "_timeEmbedMlp1", "_timeEmbedMlp2");
        byte[] oldFormat = source.Serialize();
        Assert.True(oldFormat.Length >= cleanLength + legacy * sizeof(double),
            $"The legacy payload ({oldFormat.Length:N0} bytes) does not carry the {legacy:N0} duplicated weights.");

        var (loaded, _) = PredictorFactories[typeof(UNetNoisePredictor<>)](2);
        loaded.Deserialize(oldFormat);

        var actual = loaded.PredictNoise(input, Timestep);
        for (int i = 0; i < expected.Length; i++)
            Assert.Equal(expected[i], actual[i], 12);
    }

    private static SDXLVAEModel<double> SmallSdxlVae(int seed) =>
        new SDXLVAEModel<double>(inputChannels: 3, latentChannels: 4, baseChannels: 32,
            channelMultipliers: new[] { 1, 1 }, seed: seed);

    [Fact]
    public void SdxlVae_SaveThenLoad_DecodesIdentically_AndCarriesItsConvolutionsOnce()
    {
        var source = SmallSdxlVae(1);
        var latent = Filled(new[] { 1, 4, 8, 8 }, seed: 5);
        source.Decode(latent);
        Randomize(source, seed: 17);
        var expected = source.Decode(latent);

        Assert.DoesNotContain(DeclaredEntryNames(source), name => name.StartsWith("SDXLVAEModel._", StringComparison.Ordinal)
            && IsComponentWeights(ResolveDeclaredField(source.GetType(), name)?.FieldType));

        long parameterBytes = source.GetParameters().Length * (long)sizeof(double);
        long trailer = source.Serialize().Length - SaveStateLength(source.SaveState);
        Assert.True(trailer < parameterBytes / 10,
            $"The declared-state block is {trailer:N0} bytes against {parameterBytes:N0} bytes of weights.");

        var loaded = SmallSdxlVae(2);
        loaded.Deserialize(source.Serialize());
        AssertSameValues(source.GetParameters(), loaded.GetParameters(), "SDXL VAE parameters");
        var actual = loaded.Decode(latent);
        for (int i = 0; i < expected.Length; i++)
            Assert.Equal(expected[i], actual[i], 12);
    }

    [Fact]
    public void SdxlVae_FileWithTheOldDuplicatedEntries_StillLoads()
    {
        var source = SmallSdxlVae(1);
        var latent = Filled(new[] { 1, 4, 8, 8 }, seed: 5);
        source.Decode(latent);
        Randomize(source, seed: 19);
        var expected = source.Decode(latent);

        AddLegacyLayerEntries(source, typeof(VAEModelBase<double>), "SDXLVAEModel",
            "_inputConv", "_logVarConv", "_meanConv", "_outputConv", "_postQuantConv");
        byte[] oldFormat = source.Serialize();

        var loaded = SmallSdxlVae(2);
        loaded.Deserialize(oldFormat);
        var actual = loaded.Decode(latent);
        for (int i = 0; i < expected.Length; i++)
            Assert.Equal(expected[i], actual[i], 12);
    }

    private static DuelingDQNAgent<double> SmallDuelingAgent() =>
        new(new DuelingDQNOptions<double>
        {
            StateSize = 4,
            ActionSize = 2,
            SharedLayers = new List<int> { 8 },
            ValueStreamLayers = new List<int> { 4 },
            AdvantageStreamLayers = new List<int> { 4 },
        });

    [Fact]
    public void DuelingDqn_SaveThenLoad_RestoresTheTargetNetworkOnce()
    {
        var source = SmallDuelingAgent();
        Randomize(source, seed: 23); // the agent's surface includes the target network, as a buffer
        var targetValues = ((IParameterSource<double>)GetField(source, "_targetNetwork")).GetParameters();

        Assert.DoesNotContain("DuelingDQNAgent._targetNetwork", DeclaredEntryNames(source));

        var loaded = SmallDuelingAgent();
        loaded.Deserialize(source.Serialize());
        AssertSameValues(source.GetParameters(), loaded.GetParameters(), "agent parameters");
        AssertSameValues(targetValues, ((IParameterSource<double>)GetField(loaded, "_targetNetwork")).GetParameters(),
            "target network");
    }

    [Fact]
    public void DuelingDqn_FileWithTheOldDuplicatedEntry_StillLoads()
    {
        var source = SmallDuelingAgent();
        var targetValues = ((IParameterSource<double>)GetField(source, "_targetNetwork")).GetParameters();
        var state = DeclaredStateOf(source, typeof(AiDotNet.ReinforcementLearning.Agents.ReinforcementLearningAgentBase<double>));
        var targetNetwork = (IParameterSource<double>)GetField(source, "_targetNetwork");
        state.DeclareParameterSource("DuelingDQNAgent._targetNetwork", () => targetNetwork);
        byte[] oldFormat = source.Serialize();

        var loaded = SmallDuelingAgent();
        loaded.Deserialize(oldFormat);
        AssertSameValues(targetValues, ((IParameterSource<double>)GetField(loaded, "_targetNetwork")).GetParameters(),
            "target network");
    }

    // ---- helpers ----

    private static IEnumerable<Type> ConcreteSubclassesOf(Type openBase)
    {
        Type[] types;
        try { types = openBase.Assembly.GetTypes(); }
        catch (ReflectionTypeLoadException ex) { types = ex.Types.Where(t => t is not null).Cast<Type>().ToArray(); }

        foreach (var type in types)
        {
            if (type.IsAbstract || type.IsInterface) continue;
            if (type.IsGenericTypeDefinition && type.GetGenericArguments().Length != 1) continue;
            if (!type.IsGenericTypeDefinition && type.ContainsGenericParameters) continue;
            for (var current = type.BaseType; current is not null; current = current.BaseType)
            {
                if (current.IsGenericType && current.GetGenericTypeDefinition() == openBase)
                {
                    yield return type;
                    break;
                }
            }
        }
    }

    /// <summary>The names the generated state hook declares, read from an uninitialized instance: declarations are lazy.</summary>
    private static IReadOnlyList<string> DeclaredEntryNames(Type closed)
    {
#if NET
        var instance = System.Runtime.CompilerServices.RuntimeHelpers.GetUninitializedObject(closed);
#else
        var instance = System.Runtime.Serialization.FormatterServices.GetUninitializedObject(closed);
#endif
        var registry = new ModelStateRegistry<double>();
        var hook = FindMethod(closed, "RegisterGeneratedState");
        Assert.True(hook is not null, $"{closed.Name} has no RegisterGeneratedState hook.");
        hook.Invoke(instance, new object[] { registry });
        return EntryNames(registry);
    }

    private static IReadOnlyList<string> DeclaredEntryNames(object model) =>
        EntryNames(DeclaredStateOf(model, null));

    private static IReadOnlyList<string> EntryNames(ModelStateRegistry<double> registry)
    {
        var entries = (System.Collections.IEnumerable)(typeof(ModelStateRegistry<double>)
            .GetField("_entries", BindingFlags.Instance | BindingFlags.NonPublic)?.GetValue(registry)
            ?? throw new InvalidOperationException("ModelStateRegistry no longer keeps an _entries list."));
        var names = new List<string>();
        foreach (var entry in entries)
        {
            var name = entry.GetType().GetField("Name")?.GetValue(entry) as string;
            if (name is not null) names.Add(name);
        }
        return names;
    }

    private static ModelStateRegistry<double> DeclaredStateOf(object model, Type? declaringBase)
    {
        for (var type = declaringBase ?? model.GetType(); type is not null; type = type.BaseType)
        {
            var property = type.GetProperty("DeclaredState", BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.DeclaredOnly);
            if (property?.GetValue(model) is ModelStateRegistry<double> state) return state;
        }
        throw new InvalidOperationException($"{model.GetType().Name} exposes no DeclaredState.");
    }

    private static MethodInfo? FindMethod(Type type, string name)
    {
        for (var current = type; current is not null; current = current.BaseType)
        {
            var method = current.GetMethod(name, BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public | BindingFlags.DeclaredOnly);
            if (method is not null) return method;
        }
        return null;
    }

    /// <summary>Generated names are "DeclaringType.member"; find that member on that type in the hierarchy.</summary>
    private static FieldInfo? ResolveDeclaredField(Type type, string declaredName)
    {
        int dot = declaredName.IndexOf('.');
        if (dot <= 0) return null;
        string owner = declaredName.Substring(0, dot);
        string member = declaredName.Substring(dot + 1);
        for (var current = type; current is not null; current = current.BaseType)
        {
            string simple = current.Name;
            int tick = simple.IndexOf('`');
            if (tick >= 0) simple = simple.Substring(0, tick);
            if (simple != owner) continue;
            return current.GetField(member, BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public | BindingFlags.DeclaredOnly);
        }
        return null;
    }

    /// <summary>A layer or parameter-source component: weights the parameter payload owns. Not raw storage, not a nested model.</summary>
    private static bool IsComponentWeights(Type? type)
    {
        if (type is null) return false;
        if (typeof(IModelSerializer).IsAssignableFrom(type)) return false;
        if (type.IsGenericType)
        {
            var definition = type.GetGenericTypeDefinition();
            if (definition == typeof(Tensor<>) || definition == typeof(Vector<>) || definition == typeof(Matrix<>)) return false;
        }
        return typeof(ILayer<double>).IsAssignableFrom(type) || typeof(IParameterSource<double>).IsAssignableFrom(type);
    }

    /// <summary>Declares the given layer fields again under the old generated names; returns how many weights that adds.</summary>
    private static long AddLegacyLayerEntries(object model, Type declaringBase, string typeName, params string[] fields)
    {
        var state = DeclaredStateOf(model, declaringBase);
        long weights = 0;
        foreach (var field in fields)
        {
            var source = (IParameterSource<double>)GetField(model, field);
            weights += source.GetParameters().Length;
            state.DeclareParameterSource($"{typeName}.{field}", () => source);
        }
        return weights;
    }

    private static object GetField(object model, string name)
    {
        for (var type = model.GetType(); type is not null; type = type.BaseType)
        {
            var field = type.GetField(name, BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.DeclaredOnly);
            if (field is not null)
                return field.GetValue(model) ?? throw new InvalidOperationException($"{name} is null.");
        }
        throw new InvalidOperationException($"{model.GetType().Name} has no field {name}.");
    }

    private static long SaveStateLength(Action<Stream> save)
    {
        using var stream = new MemoryStream();
        save(stream);
        return stream.Length;
    }

    private static void Randomize(IParameterSource<double> model, int seed)
    {
        var current = model.GetParameters();
        var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(seed);
        var values = new Vector<double>(current.Length);
        for (int i = 0; i < values.Length; i++) values[i] = (rng.NextDouble() * 2 - 1) * 0.05;
        model.SetParameters(values);
    }

    private static Tensor<double> Filled(int[] shape, int seed)
    {
        var tensor = new Tensor<double>(shape);
        var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(seed);
        for (int i = 0; i < tensor.Length; i++) tensor[i] = rng.NextDouble() * 2 - 1;
        return tensor;
    }

    private static double MaxAbs(Tensor<double> tensor)
    {
        double max = 0;
        for (int i = 0; i < tensor.Length; i++) max = Math.Max(max, Math.Abs(tensor[i]));
        return max;
    }

    private static void AssertSameValues(Vector<double> expected, Vector<double> actual, string what)
    {
        Assert.True(expected.Length == actual.Length, $"{what}: {expected.Length} values saved, {actual.Length} loaded.");
        for (int i = 0; i < expected.Length; i++)
            Assert.True(expected[i] == actual[i], $"{what}: value {i} is {actual[i]}, expected {expected[i]}.");
    }
}
