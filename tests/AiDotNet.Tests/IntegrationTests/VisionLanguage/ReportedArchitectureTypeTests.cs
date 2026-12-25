using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tests.Helpers;
using AiDotNet.VisionLanguage.Encoders;
using AiDotNet.VisionLanguage.Generative;
using AiDotNet.VisionLanguage.InstructionTuned;
using Xunit;

namespace AiDotNetTests.IntegrationTests.VisionLanguage;

/// <summary>
/// The architecture type in a vision-language model's metadata: what the model builds itself when it uses its own layers,
/// and the configured option when the caller supplies the layers or an ONNX graph.
/// </summary>
public sealed class ReportedArchitectureTypeTests
{
    /// <summary>One model for every type that the models write themselves.</summary>
    public static IEnumerable<object[]> Models() => new[]
    {
        new object[] { typeof(BLIP3<double>), nameof(GenerativeArchitectureType.QFormerBridge) },
        new object[] { typeof(CoCa<double>), nameof(GenerativeArchitectureType.EncoderDecoder) },
        new object[] { typeof(Emu2<double>), nameof(GenerativeArchitectureType.UnifiedGeneration) },
        new object[] { typeof(KOSMOS1<double>), nameof(GenerativeArchitectureType.CausalMultimodal) },
        new object[] { typeof(Qwen3VL<double>), nameof(InstructionTunedArchitectureType.CrossAttentionResampler) },
        new object[] { typeof(Fuyu<double>), nameof(InstructionTunedArchitectureType.DirectPatch) },
        new object[] { typeof(AquilaVL<double>), nameof(InstructionTunedArchitectureType.MLPProjection) },
        new object[] { typeof(MiniGPT4<double>), nameof(InstructionTunedArchitectureType.QFormerProjection) },
        new object[] { typeof(MPLUGOwl3<double>), nameof(InstructionTunedArchitectureType.VisualAbstractor) },
        new object[] { typeof(CogVLM<double>), nameof(InstructionTunedArchitectureType.VisualExpert) },
    };

    [Theory]
    [MemberData(nameof(Models))]
    public void BuiltInLayers_ReportWhatIsBuilt(Type model, string builtIn)
    {
        Assert.Equal(builtIn, Reported(model, NewOptions(model)));

        var options = NewOptions(model);
        Configure(options, builtIn);
        Assert.Equal(builtIn, Reported(model, options));
    }

    /// <summary>KOSMOS-1 refuses layers from the caller.</summary>
    public static IEnumerable<object[]> ModelsThatTakeLayers() => Models().Where(row => (Type)row[0] != typeof(KOSMOS1<double>));

    [Theory]
    [MemberData(nameof(ModelsThatTakeLayers))]
    public void CallerLayers_ReportTheConfiguredType(Type model, string builtIn)
    {
        Assert.Equal(builtIn, Reported(model, NewOptions(model), layers: OwnLayers()));

        var options = NewOptions(model);
        string configured = Configure(options, builtIn);
        Assert.Equal(configured, Reported(model, options, layers: OwnLayers()));
    }

    [Theory]
    [MemberData(nameof(Models))]
    public void OnnxGraph_ReportsTheConfiguredType(Type model, string builtIn)
    {
        using var graphs = new OnnxVisionLanguageFixture();
        string path = graphs.WriteEncoder(OnnxVisionLanguageFixture.EncoderKind.Image, embedding: 16, image: 28);
        var options = NewOptions(model);
        string configured = Configure(options, builtIn);
        Assert.Equal(configured, Reported(model, options, onnxPath: path));
    }

    [Theory]
    [MemberData(nameof(Models))]
    public void CopiedOptions_KeepTheConfiguredType(Type model, string builtIn)
    {
        var options = NewOptions(model);
        string configured = Configure(options, builtIn);
        object copy = Activator.CreateInstance(options.GetType(), options)!;
        Assert.Equal(configured, Configured((GenerativeVLMOptions)copy));
    }

    private static List<ILayer<double>> OwnLayers() => new() { new DenseLayer<double>(16), new DenseLayer<double>(16) };

    private static string Configured(GenerativeVLMOptions options) => options is InstructionTunedVLMOptions tuned
        ? tuned.InstructionArchitectureType.ToString()
        : options.ArchitectureType.ToString();

    /// <summary>Sets another type than the one the model builds, and returns it.</summary>
    private static string Configure(GenerativeVLMOptions options, string builtIn)
    {
        if (options is InstructionTunedVLMOptions tuned)
            tuned.InstructionArchitectureType = Enum.GetValues(typeof(InstructionTunedArchitectureType))
                .Cast<InstructionTunedArchitectureType>().First(type => type.ToString() != builtIn);
        else
            options.ArchitectureType = Enum.GetValues(typeof(GenerativeArchitectureType))
                .Cast<GenerativeArchitectureType>().First(type => type.ToString() != builtIn);
        return Configured(options);
    }

    private static System.Reflection.ConstructorInfo Constructor(Type model, bool onnx) => model.GetConstructors()
        .Single(c => c.GetParameters().Any(p => p.ParameterType == typeof(string)) == onnx
            && c.GetParameters().Any(p => typeof(GenerativeVLMOptions).IsAssignableFrom(p.ParameterType)));

    private static GenerativeVLMOptions NewOptions(Type model)
    {
        var type = Constructor(model, onnx: false).GetParameters()
            .Single(p => typeof(GenerativeVLMOptions).IsAssignableFrom(p.ParameterType)).ParameterType;
        var options = (GenerativeVLMOptions)Activator.CreateInstance(type)!;
        options.ImageSize = 28;
        options.VisionDim = 24;
        options.DecoderDim = 16;
        options.NumVisionLayers = 1;
        options.NumDecoderLayers = 2;
        options.NumHeads = 2;
        options.VocabSize = 64;
        options.MaxSequenceLength = 16;
        options.DropoutRate = 0;
        if (options is KosmosOptions kosmos)
        {
            kosmos.VisionHeads = 2;
            kosmos.NumImageTokens = 2;
            kosmos.DecoderFeedForwardDim = 32;
        }
        return options;
    }

    private static string Reported(Type model, GenerativeVLMOptions options, List<ILayer<double>>? layers = null, string? onnxPath = null)
    {
        var architecture = new NeuralNetworkArchitecture<double>(inputType: InputType.ThreeDimensional,
            taskType: NeuralNetworkTaskType.Regression, inputHeight: 28, inputWidth: 28, inputDepth: 3, outputSize: 16, layers: layers);
        var constructor = Constructor(model, onnxPath is not null);
        var arguments = constructor.GetParameters().Select(p =>
            p.ParameterType == typeof(string) ? onnxPath
            : p.ParameterType.IsInstanceOfType(options) ? options
            : p.ParameterType.IsInstanceOfType(architecture) ? architecture
            : p.HasDefaultValue ? p.DefaultValue : null).ToArray();
        var built = (NeuralNetworkBase<double>)constructor.Invoke(arguments);
        using (built)
            return (string)built.GetModelMetadata().AdditionalInfo[options is InstructionTunedVLMOptions ? "InstructionType" : "GenerativeType"];
    }
}
