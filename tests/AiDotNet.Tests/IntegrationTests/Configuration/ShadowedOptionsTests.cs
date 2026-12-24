using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using System.Threading.Tasks;
using AiDotNet.Clustering.DistanceMetrics;
using AiDotNet.Clustering.Options;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.ReinforcementLearning.Agents;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.Configuration;

/// <summary>
/// Options classes must not hide an inherited property with <c>new</c>.
/// </summary>
/// <remarks>
/// <para>
/// A hiding property splits one setting into two storage slots. Code that holds the options as the derived type
/// reads one, code that holds them as the base type (an optimizer base clamping its learning rate, a clustering
/// base choosing its metric, cloning and AutoML setting <c>Seed</c>) reads the other, and a value set through
/// either is invisible to the other. Sixty such properties existed; each was either turned into an override of a
/// virtual base property or deleted with its default moved into the derived constructor.
/// </para>
/// <para>
/// <see cref="NoOptionsPropertyHidesAnInheritedOne"/> keeps the count at zero.
/// <see cref="InheritedOption_KeepsTheDerivedDefaultAndIsOneSlot"/> checks each repaired class: the default the
/// shadow used to carry is what the BASE-typed property now reports, and a value written through the base is read
/// back through the derived type.
/// </para>
/// </remarks>
public class ShadowedOptionsTests
{
    [Fact(Timeout = 120000)]
    public async Task NoOptionsPropertyHidesAnInheritedOne()
    {
        await Task.Yield();
        var hiding = new List<string>();
        foreach (var type in SafeTypes(typeof(ModelOptions).Assembly).Where(t => t.IsClass && typeof(ModelOptions).IsAssignableFrom(t)))
        {
            foreach (var property in type.GetProperties(BindingFlags.Public | BindingFlags.Instance | BindingFlags.DeclaredOnly))
            {
                var accessor = property.GetGetMethod() ?? property.GetSetMethod();
                if (accessor is null || accessor.GetBaseDefinition().DeclaringType != accessor.DeclaringType) continue;
                for (var ancestor = type.BaseType; ancestor is not null && ancestor != typeof(object); ancestor = ancestor.BaseType)
                {
                    if (ancestor.GetProperty(property.Name, BindingFlags.Public | BindingFlags.Instance | BindingFlags.DeclaredOnly) is not null)
                    {
                        hiding.Add($"{type.Name}.{property.Name} hides {ancestor.Name}.{property.Name}");
                        break;
                    }
                }
            }
        }

        Assert.True(hiding.Count == 0,
            "Options properties hiding an inherited one (override the virtual base property, or delete the shadow and set "
            + "its default in the constructor):\n  " + string.Join("\n  ", hiding));
    }

    public static IEnumerable<object?[]> RepairedOptions()
    {
        // Overrides of the virtual OptimizationAlgorithmOptions learning-rate bounds.
        yield return Case<OptimizationAlgorithmOptions<double, Matrix<double>, Vector<double>>>(new AdaMaxOptimizerOptions<double, Matrix<double>, Vector<double>>(), "MinLearningRate", 1e-5, 2e-5);
        yield return Case<OptimizationAlgorithmOptions<double, Matrix<double>, Vector<double>>>(new AdaMaxOptimizerOptions<double, Matrix<double>, Vector<double>>(), "MaxLearningRate", 0.1, 0.2);
        yield return Case<OptimizationAlgorithmOptions<double, Matrix<double>, Vector<double>>>(new AMSGradOptimizerOptions<double, Matrix<double>, Vector<double>>(), "MinLearningRate", 1e-5, 2e-5);
        yield return Case<OptimizationAlgorithmOptions<double, Matrix<double>, Vector<double>>>(new AMSGradOptimizerOptions<double, Matrix<double>, Vector<double>>(), "MaxLearningRate", 0.1, 0.2);
        yield return Case<OptimizationAlgorithmOptions<double, Matrix<double>, Vector<double>>>(new BFGSOptimizerOptions<double, Matrix<double>, Vector<double>>(), "MinLearningRate", 1e-6, 2e-6);
        yield return Case<OptimizationAlgorithmOptions<double, Matrix<double>, Vector<double>>>(new BFGSOptimizerOptions<double, Matrix<double>, Vector<double>>(), "MaxLearningRate", 10.0, 5.0);
        yield return Case<OptimizationAlgorithmOptions<double, Matrix<double>, Vector<double>>>(new ConjugateGradientOptimizerOptions<double, Matrix<double>, Vector<double>>(), "MinLearningRate", 1e-6, 2e-6);
        yield return Case<OptimizationAlgorithmOptions<double, Matrix<double>, Vector<double>>>(new ConjugateGradientOptimizerOptions<double, Matrix<double>, Vector<double>>(), "MaxLearningRate", 1.0, 0.5);
        yield return Case<OptimizationAlgorithmOptions<double, Matrix<double>, Vector<double>>>(new DFPOptimizerOptions<double, Matrix<double>, Vector<double>>(), "MinLearningRate", 1e-6, 2e-6);
        yield return Case<OptimizationAlgorithmOptions<double, Matrix<double>, Vector<double>>>(new DFPOptimizerOptions<double, Matrix<double>, Vector<double>>(), "MaxLearningRate", 10.0, 5.0);
        yield return Case<OptimizationAlgorithmOptions<double, Matrix<double>, Vector<double>>>(new FTRLOptimizerOptions<double, Matrix<double>, Vector<double>>(), "MaxLearningRate", 0.1, 0.2);
        yield return Case<OptimizationAlgorithmOptions<double, Matrix<double>, Vector<double>>>(new LBFGSOptimizerOptions<double, Matrix<double>, Vector<double>>(), "MinLearningRate", 1e-6, 2e-6);
        yield return Case<OptimizationAlgorithmOptions<double, Matrix<double>, Vector<double>>>(new LBFGSOptimizerOptions<double, Matrix<double>, Vector<double>>(), "MaxLearningRate", 10.0, 5.0);
        yield return Case<OptimizationAlgorithmOptions<double, Matrix<double>, Vector<double>>>(new MiniBatchGradientDescentOptions<double, Matrix<double>, Vector<double>>(), "MaxLearningRate", 0.1, 0.2);
        yield return Case<OptimizationAlgorithmOptions<double, Matrix<double>, Vector<double>>>(new MomentumOptimizerOptions<double, Matrix<double>, Vector<double>>(), "MaxLearningRate", 0.1, 0.2);
        yield return Case<OptimizationAlgorithmOptions<double, Matrix<double>, Vector<double>>>(new NadamOptimizerOptions<double, Matrix<double>, Vector<double>>(), "MinLearningRate", 1e-5, 2e-5);
        yield return Case<OptimizationAlgorithmOptions<double, Matrix<double>, Vector<double>>>(new NadamOptimizerOptions<double, Matrix<double>, Vector<double>>(), "MaxLearningRate", 0.1, 0.2);

        // Shadows deleted, default moved into the derived constructor.
        yield return Case<OptimizationAlgorithmOptions<double, Matrix<double>, Vector<double>>>(new MomentumOptimizerOptions<double, Matrix<double>, Vector<double>>(), "MomentumIncreaseFactor", 1.02, 1.03);
        yield return Case<OptimizationAlgorithmOptions<double, Matrix<double>, Vector<double>>>(new MomentumOptimizerOptions<double, Matrix<double>, Vector<double>>(), "MomentumDecreaseFactor", 0.98, 0.97);
        yield return Case<OptimizationAlgorithmOptions<double, Matrix<double>, Vector<double>>>(new NesterovAcceleratedGradientOptimizerOptions<double, Matrix<double>, Vector<double>>(), "MomentumIncreaseFactor", 1.02, 1.03);
        yield return Case<OptimizationAlgorithmOptions<double, Matrix<double>, Vector<double>>>(new NesterovAcceleratedGradientOptimizerOptions<double, Matrix<double>, Vector<double>>(), "MomentumDecreaseFactor", 0.98, 0.97);
        yield return Case<GeneticAlgorithmOptimizerOptions<double, Matrix<double>, Vector<double>>>(new CMAESOptimizerOptions<double, Matrix<double>, Vector<double>>(), "PopulationSize", 4 + (int)(3 * Math.Log(100)), 30);
        yield return Case<GeneticAlgorithmOptimizerOptions<double, Matrix<double>, Vector<double>>>(new CMAESOptimizerOptions<double, Matrix<double>, Vector<double>>(), "MaxGenerations", 100, 7);
        yield return Case<GeneticAlgorithmOptimizerOptions<double, Matrix<double>, Vector<double>>>(new DifferentialEvolutionOptions<double, Matrix<double>, Vector<double>>(), "CrossoverRate", 0.5, 0.6);
        yield return Case<GeneticAlgorithmOptimizerOptions<double, Matrix<double>, Vector<double>>>(new DifferentialEvolutionOptions<double, Matrix<double>, Vector<double>>(), "MutationRate", 0.8, 0.7);
        yield return Case<GeneticAlgorithmOptimizerOptions<double, Matrix<double>, Vector<double>>>(new DifferentialEvolutionOptions<double, Matrix<double>, Vector<double>>(), "PopulationSize", 50, 60);
        yield return Case<GeneticAlgorithmOptimizerOptions<double, Matrix<double>, Vector<double>>>(new TabuSearchOptions<double, Matrix<double>, Vector<double>>(), "MutationRate", 0.1, 0.2);
        yield return Case<GeneticAlgorithmOptimizerOptions<double, Matrix<double>, Vector<double>>>(new TabuSearchOptions<double, Matrix<double>, Vector<double>>(), "MinMutationRate", 0.01, 0.02);
        yield return Case<GeneticAlgorithmOptimizerOptions<double, Matrix<double>, Vector<double>>>(new TabuSearchOptions<double, Matrix<double>, Vector<double>>(), "MaxMutationRate", 0.5, 0.4);
        yield return Case<TimeSeriesRegressionOptions<double>>(new SARIMAOptions<double>(), "SeasonalPeriod", 12, 4);
        yield return Case<TimeSeriesRegressionOptions<double>>(new STLDecompositionOptions<double>(), "SeasonalPeriod", 12, 4);
        // Zero is the valid no-seasonality default; period one is rejected by TimeSeriesModelBase.
        yield return Case<TimeSeriesRegressionOptions<double>>(new UnobservedComponentsOptions<double, Matrix<double>, Vector<double>>(), "SeasonalPeriod", 0, 4);
        yield return Case<DecisionTreeOptions>(new NGBoostRegressionOptions<double>(), "MinSamplesSplit", 2, 5);
        yield return Case<ReinforcementLearningOptions<double>>(new TD3Options<double>(), "WarmupSteps", 25000, 100);

        // Seed: every repaired class keeps the inherited null default.
        yield return Case<ModelOptions>(new ResidualBootstrapFitDetectorOptions(), "Seed", null, 7);
        yield return Case<ModelOptions>(new FinancialDQNAgentOptions<double>(), "Seed", null, 7);
        yield return Case<ModelOptions>(new AiDotNet.Audio.AudioGen.AudioGenOptions(), "Seed", null, 7);
        yield return Case<ModelOptions>(new AiDotNet.ReinforcementLearning.Policies.BetaPolicyOptions<double>(), "Seed", null, 7);
        yield return Case<ModelOptions>(new AiDotNet.ReinforcementLearning.Policies.ContinuousPolicyOptions<double>(), "Seed", null, 7);
        yield return Case<ModelOptions>(new AiDotNet.ReinforcementLearning.Policies.DeterministicPolicyOptions<double>(), "Seed", null, 7);
        yield return Case<ModelOptions>(new AiDotNet.ReinforcementLearning.Policies.DiscretePolicyOptions<double>(), "Seed", null, 7);
        yield return Case<ModelOptions>(new AiDotNet.ReinforcementLearning.Policies.MixedPolicyOptions<double>(), "Seed", null, 7);
        yield return Case<ModelOptions>(new AiDotNet.ReinforcementLearning.Policies.MultiModalPolicyOptions<double>(), "Seed", null, 7);

        // DistanceMetric: the clustering base reads the inherited property; every repaired class shares it.
        foreach (var options in new ClusteringOptions<double>[]
        {
            new AffinityPropagationOptions<double>(), new BIRCHOptions<double>(), new CLARANSOptions<double>(),
            new DBSCANOptions<double>(), new DenclueOptions<double>(), new FuzzyCMeansOptions<double>(),
            new GMeansOptions<double>(), new HDBSCANOptions<double>(), new HierarchicalOptions<double>(),
            new KMedoidsOptions<double>(), new MeanShiftOptions<double>(), new OPTICSOptions<double>(),
            new COPKMeansOptions<double>(), new SeededKMeansOptions<double>(), new SOMOptions<double>(),
            new SpectralOptions<double>(), new OnlineKMeansOptions<double>(), new XMeansOptions<double>(),
        })
        {
            yield return Case<ClusteringOptions<double>>(options, "DistanceMetric", null, new EuclideanDistance<double>());
        }
    }

    [Theory(Timeout = 120000)]
    [MemberData(nameof(RepairedOptions))]
    public async Task InheritedOption_KeepsTheDerivedDefaultAndIsOneSlot(string name, object options, Type baseType, string property, object? expectedDefault, object written)
    {
        await Task.Yield();
        var inherited = baseType.GetProperty(property, BindingFlags.Public | BindingFlags.Instance)
            ?? throw new InvalidOperationException($"{baseType.Name} declares no {property}.");
        // GetProperty on the runtime type would be ambiguous if a shadow came back; it fails the test then.
        var derived = options.GetType().GetProperty(property, BindingFlags.Public | BindingFlags.Instance)
            ?? throw new InvalidOperationException($"{name} exposes no {property}.");

        Assert.Equal(expectedDefault, inherited.GetValue(options));
        inherited.SetValue(options, written);
        Assert.Equal(written, derived.GetValue(options));
    }

    private static object?[] Case<TBase>(TBase options, string property, object? expectedDefault, object written)
        where TBase : class
        => new object?[] { $"{options.GetType().Name}.{property}", options, typeof(TBase), property, expectedDefault, written };

    /// <summary>
    /// A copy constructor written by hand misses the settings that are inherited or added later, and a copied model then
    /// runs with their defaults.
    /// </summary>
    /// <remarks>Settings for which no other value can be made without arguments are left out and counted.</remarks>
    [Fact(Timeout = 300000)]
    public async Task CopyingOptions_KeepsEverySetting()
    {
        await Task.Yield();
        var lost = new List<string>();
        int copied = 0, compared = 0, leftOut = 0;
        foreach (var definition in LibraryTypes.Value.Where(t => t.IsClass && !t.IsAbstract && t.IsVisible))
        {
            if (!typeof(ModelOptions).IsAssignableFrom(definition) && !definition.Name.Split('`')[0].EndsWith("Options", StringComparison.Ordinal)) continue;
            if (RepairedElsewhere.Contains(definition.Name.Split('`')[0])) continue;
            Type type = definition;
            if (definition.IsGenericTypeDefinition)
            {
                Type[] arguments = { typeof(double), typeof(Matrix<double>), typeof(Vector<double>) };
                try { type = definition.MakeGenericType(arguments.Take(definition.GetGenericArguments().Length).ToArray()); }
                catch (ArgumentException) { continue; } // the class is for other types than these
            }

            var copy = type.GetConstructor(new[] { type });
            var create = type.GetConstructor(Type.EmptyTypes);
            if (copy is null || create is null) continue;
            copied++;
            foreach (var property in type.GetProperties(BindingFlags.Public | BindingFlags.Instance))
            {
                if (property.GetSetMethod() is null || property.GetGetMethod() is null || property.GetIndexParameters().Length > 0) continue;
                object original = create.Invoke(null);
                object? start = property.GetValue(original);
                compared++;
                foreach (object value in OtherValues(property.PropertyType, start))
                {
                    try { property.SetValue(original, value); }
                    catch (TargetInvocationException) { continue; } // the setter refuses this value
                    if (!Same(property.GetValue(original), start)) break;
                }

                object? set = property.GetValue(original);
                if (Same(set, start)) { leftOut++; continue; }
                try
                {
                    if (!Same(property.GetValue(copy.Invoke(new[] { original })), set)) lost.Add($"{type.Name}.{property.Name} is not copied");
                }
                catch (TargetInvocationException error) { lost.Add($"{type.Name} with another {property.Name} cannot be copied: {error.InnerException?.Message}"); }
            }
        }

        Assert.True(copied > 500, $"Only {copied} options classes were found.");
        Assert.True(leftOut < 0.1 * compared, $"{leftOut} of {compared} settings could not be given another value.");
        Assert.True(lost.Count == 0, "Settings a copy constructor loses:\n  " + string.Join("\n  ", lost));
    }

    // Classes whose copies still lose settings; each is repaired in another open change. Remove a name once its class is.
    private static readonly HashSet<string> RepairedElsewhere = new()
    {
        "ABCNetOptions", "CLAPModelOptions", "DistilWhisperOptions", "DomainDecompositionPINNOptions",
        "EBranchformerOptions", "ESPnetASROptions", "EchoStateNetworkOptions", "EmformerRNNTOptions", "EoMTOptions",
        "FastEmitOptions", "FasterWhisperOptions", "FireRedASROptions", "FlowLensOptions", "FuStaOptions",
        "FuseFormerOptions", "GaVSOptions", "GladiaASROptions", "GoogleSpeechV2Options", "GraphAttentionNetworkOptions",
        "GraphClassificationOptions", "GraphGenerationModelOptions", "GraphIsomorphismNetworkOptions", "GraphSAGEOptions",
        "GroqWhisperOptions", "HamiltonianNeuralNetworkOptions", "HuBERTASROptions", "InterCTCOptions",
        "KotobaWhisperOptions", "LSTMCRFOptions", "LinkPredictionOptions", "LiquidStateMachineOptions", "MMSOptions",
        "Mask2FormerOptions", "MaskDINOOptions", "MixedQueryTransformerOptions", "MoonshineBaseOptions", "MoonshineOptions",
        "MultiFidelityPINNOptions", "NeMoCitrinetOptions", "NeMoMultitaskOptions", "NodeClassificationOptions",
        "NoiseRobustASROptions", "OMGSegOptions", "OWSMOptions", "OctonionNeuralNetworkOptions", "OmnilangualASROptions",
        "OneFormerOptions", "PWStableNetOptions", "ParakeetCTCOptions", "ParakeetRNNTOptions", "ParakeetTDTOptions",
        "PhysicsInformedNeuralNetworkOptions", "PromptNEROptions", "SPIRALOptions", "STTNOptions", "SambaASROptions",
        "SelfConditionedCTCOptions", "SpeakerDiarizedASROptions", "SpeakerEmbeddingOptions", "SpeakerVerifierOptions",
        "SpeechBrainOptions", "SpeechEmotionRecognizerOptions", "StabStitchOptions", "StableAudioOptions",
        "StreamingConformerOptions", "StreamingZipformerOptions", "TDTDecoderOptions", "TabTransformerOptions",
        "ThreeDMFOptions", "TransformerNEROptions", "UNINEXTOptions", "USMOptions", "UniSpeechOptions", "WavLMASROptions",
        "WavLMRobustOptions", "WavLMSEROptions", "WhisperCPPOptions", "WhisperLargeV3Options", "WhisperLargeV3TurboOptions",
        "WhisperLiveOptions", "WhisperTimestampedOptions", "WhisperXOptions", "XDecoderOptions", "XLSROptions",
    };

    private static readonly Lazy<Type[]> LibraryTypes = new(() => SafeTypes(typeof(ModelOptions).Assembly).ToArray());

    // What can be made without arguments for a setting that holds an object.
    private static readonly Dictionary<Type, Type[]> Implementations = new();

    // Values to try for a setting, so that it differs from what it starts with.
    private static IEnumerable<object> OtherValues(Type type, object? start)
    {
        type = Nullable.GetUnderlyingType(type) ?? type;
        if (type == typeof(bool)) return new object[] { start is not true, start is true };
        if (type == typeof(string)) return new object[] { start + "x" };
        if (type.IsEnum) return Enum.GetValues(type).Cast<object>();
        if (type.IsPrimitive && type != typeof(char))
        {
            double number = start is null ? 0.0 : Convert.ToDouble(start);
            return new[] { number + 1.0, number * 0.5, 2.0, 0.25 }.SelectMany(other => Made(() => Convert.ChangeType(other, type)));
        }

        if (type.IsArray)
        {
            Type element = type.GetElementType() ?? typeof(object);
            var array = Array.CreateInstance(element, 1);
            object? item = OtherValues(element, null).FirstOrDefault();
            if (item is null) return Array.Empty<object>();
            array.SetValue(item, 0);
            return new object[] { array };
        }

        if (type.IsGenericType && type.GetGenericArguments().Length == 1
            && type.IsAssignableFrom(typeof(List<>).MakeGenericType(type.GetGenericArguments()[0])))
        {
            Type element = type.GetGenericArguments()[0];
            var list = (System.Collections.IList?)Activator.CreateInstance(typeof(List<>).MakeGenericType(element));
            object? item = OtherValues(element, null).FirstOrDefault();
            if (item is not null) list?.Add(item);
            return list is null || item is null ? Array.Empty<object>() : new object[] { list };
        }

        if (type == typeof(TimeSpan)) return new object[] { TimeSpan.FromSeconds(7) };
        if (type == typeof(DateTime)) return new object[] { new DateTime(2020, 1, 2) };

        // An object: any implementation that can be made without arguments, other than the one it has.
        if (!Implementations.TryGetValue(type, out var made))
        {
            made = LibraryTypes.Value
                .Where(t => t.IsClass && !t.IsAbstract)
                .Select(t => t.IsGenericTypeDefinition ? type.IsGenericType && t.GetGenericArguments().Length == 1 ? Closed(t) : null : t)
                .OfType<Type>()
                .Where(t => type.IsAssignableFrom(t) && t.GetConstructor(Type.EmptyTypes) is not null)
                .Take(3).ToArray();
            Implementations[type] = made;
        }

        return made.Where(t => t != start?.GetType()).SelectMany(t => Made(() => Activator.CreateInstance(t))).Take(1);
    }

    // The value, or nothing when it cannot be made: a number outside the type's range, a constructor that refuses.
    private static IEnumerable<object> Made(Func<object?> make)
    {
        try { return make() is { } value ? new[] { value } : Array.Empty<object>(); }
        catch (Exception error) when (error is OverflowException or TargetInvocationException) { return Array.Empty<object>(); }
    }

    private static Type? Closed(Type definition)
    {
        try { return definition.MakeGenericType(typeof(double)); }
        catch (ArgumentException) { return null; }
    }

    // Collections are the same when their elements are; a copy may hold a copied object in place of the original.
    private static bool Same(object? a, object? b)
    {
        if (a is null || b is null) return a is null && b is null;
        if (Equals(a, b)) return true;
        if (a is System.Collections.IEnumerable first && b is System.Collections.IEnumerable second)
        {
            object?[] x = first.Cast<object?>().ToArray(), y = second.Cast<object?>().ToArray();
            return x.Length == y.Length && x.Zip(y, Same).All(same => same);
        }

        return !a.GetType().IsValueType && a is not string && a.GetType() == b.GetType();
    }

    private static IEnumerable<Type> SafeTypes(Assembly assembly)
    {
        try
        {
            return assembly.GetTypes();
        }
        catch (ReflectionTypeLoadException ex)
        {
            return ex.Types.Where(t => t is not null).Cast<Type>();
        }
    }
}
