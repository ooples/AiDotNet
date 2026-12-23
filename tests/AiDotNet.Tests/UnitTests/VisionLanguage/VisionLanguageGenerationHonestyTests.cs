using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.VisionLanguage.Generative;
using AiDotNet.VisionLanguage.InstructionTuned;
using AiDotNet.VisionLanguage.Interfaces;
using AiDotNet.VisionLanguage.Unified;
using Xunit;

namespace AiDotNet.Tests.UnitTests.VisionLanguage;

/// <summary>
/// Vision-language models whose network has no vocabulary output layer or no image decoder say so with an error in native
/// mode. Before, they returned hidden states as the "generated text" and images painted from hashed token ids.
/// </summary>
public class VisionLanguageGenerationHonestyTests
{
    // These produce tokens or images with their own decoder, or are being rebuilt separately.
    private static readonly HashSet<string> WithOwnGeneration = new(StringComparer.Ordinal)
    {
        "KOSMOS1`1", "KOSMOS2`1", "Qwen2VL`1", "LLaVANeXT`1",
    };

    private static readonly HashSet<string> CheckedNamespaces = new(StringComparer.Ordinal)
    {
        "AiDotNet.VisionLanguage.Generative", "AiDotNet.VisionLanguage.InstructionTuned", "AiDotNet.VisionLanguage.Unified",
    };

    private static IEnumerable<Type> Models(Type openInterface) => typeof(GenerativeVLMOptions).Assembly.GetTypes()
        .Where(t => t.IsClass && !t.IsAbstract && t.IsGenericTypeDefinition && CheckedNamespaces.Contains(t.Namespace ?? "")
            && !WithOwnGeneration.Contains(t.Name)
            && t.GetInterfaces().Any(i => i.IsGenericType && i.GetGenericTypeDefinition() == openInterface))
        .OrderBy(t => t.FullName, StringComparer.Ordinal);

    public static IEnumerable<object[]> TextModels() =>
        Models(typeof(IGenerativeVisionLanguageModel<>)).Select(t => new object[] { t.FullName ?? t.Name });

    public static IEnumerable<object[]> ImageModels() =>
        Models(typeof(IUnifiedVisionModel<>)).Where(t => t != typeof(Transfusion<>)).Select(t => new object[] { t.FullName ?? t.Name });

    private static object Create(string typeName, int? projectionDim = null)
    {
        var assembly = typeof(GenerativeVLMOptions).Assembly;
        var open = assembly.GetType(typeName) ?? throw new InvalidOperationException($"{typeName} is missing.");
        var model = open.MakeGenericType(typeof(double));
        var constructor = model.GetConstructors().Single(c => c.GetParameters().All(p => p.ParameterType != typeof(string)));
        var parameters = constructor.GetParameters();
        var optionsType = parameters.Single(p => typeof(GenerativeVLMOptions).IsAssignableFrom(p.ParameterType)).ParameterType;
        var options = (GenerativeVLMOptions)(Activator.CreateInstance(optionsType)
            ?? throw new InvalidOperationException($"{optionsType} cannot be created."));
        options.ImageSize = 28;
        options.VisionDim = 24;
        options.DecoderDim = 16;
        options.NumVisionLayers = 1;
        options.NumDecoderLayers = 2;
        options.NumHeads = 2;
        options.VocabSize = 64;
        options.MaxSequenceLength = 16;
        options.DropoutRate = 0;
        if (projectionDim is { } width) ((InstructionTunedVLMOptions)options).ProjectionDim = width;
        var architecture = new NeuralNetworkArchitecture<double>(inputType: InputType.ThreeDimensional,
            taskType: NeuralNetworkTaskType.Regression, inputHeight: 28, inputWidth: 28, inputDepth: 3, outputSize: 16);
        var arguments = parameters.Select(p => p.ParameterType == optionsType ? options
            : p.ParameterType.IsInstanceOfType(architecture) ? architecture
            : p.HasDefaultValue ? p.DefaultValue : null).ToArray();
        return constructor.Invoke(arguments);
    }

    [Fact]
    public void EveryModelOfTheAuditIsCovered()
    {
        // 66 text models and 7 image models; Transfusion samples its image from the trained diffusion head.
        Assert.Equal(66, TextModels().Count());
        Assert.Equal(7, ImageModels().Count());
    }

    [Theory]
    [MemberData(nameof(TextModels))]
    public void NativeTextGeneration_ThrowsInsteadOfReturningHiddenStates(string typeName)
    {
        var model = Create(typeName);
        using var _ = (IDisposable)model;
        var image = new Tensor<double>(new[] { 3, 28, 28 });

        var error = Assert.Throws<NotSupportedException>(
            () => ((IGenerativeVisionLanguageModel<double>)model).GenerateFromImage(image, "Describe the image."));

        Assert.Contains("vocabulary output layer", error.Message);
        if (model is IInstructionTunedVLM<double> chat)
            Assert.Throws<NotSupportedException>(() => chat.Chat(image, new[] { ("user", "Hello") }, "Describe the image."));
    }

    [Theory]
    [MemberData(nameof(ImageModels))]
    public void NativeImageGeneration_ThrowsInsteadOfPaintingAnImage(string typeName)
    {
        var model = Create(typeName);
        using var _ = (IDisposable)model;
        var unified = (IUnifiedVisionModel<double>)model;

        Assert.False(unified.SupportsGeneration);
        var error = Assert.Throws<NotSupportedException>(() => unified.GenerateImage("a red cube on a table"));
        Assert.Contains("image decoder", error.Message);
    }

    /// <summary>The models whose MLP connector <c>ProjectionDim</c> sizes.</summary>
    public static IEnumerable<object[]> ConnectorModels() => new[]
    {
        typeof(AquilaVL<>), typeof(Aria<>), typeof(Cambrian1<>), typeof(Dragonfly<>), typeof(Eagle<>), typeof(Eagle25<>), typeof(LLaVA15<>),
        typeof(LLaVAOneVision<>), typeof(LLaVAOneVision15<>), typeof(Mantis<>), typeof(Maya<>), typeof(MiniCPMo<>), typeof(MiniCPMV<>),
        typeof(Molmo<>), typeof(Monkey<>), typeof(Moondream<>), typeof(NVLM<>), typeof(Ovis<>), typeof(VILA<>), typeof(VILAU<>),
    }.Select(t => new object[] { t.FullName ?? t.Name });

    [Theory]
    [MemberData(nameof(ConnectorModels))]
    public void LoadingAModelWithAnotherConnectorWidth_NamesProjectionDim(string typeName)
    {
        // A model saved before ProjectionDim set the connector's width: the connector is 4 x VisionDim = 96 wide, whatever
        // the option said.
        const int oldWidth = 96, option = 40;
        var image = new Tensor<double>(new[] { 1, 3, 28, 28 });
        for (int i = 0; i < image.Length; i++) image[i] = (i % 13) / 13.0;
        var source = (NeuralNetworkBase<double>)Create(typeName, oldWidth);
        using var _ = source;
        var expected = source.Predict(image).ToArray();
        var saved = (InstructionTunedVLMOptions)(source.GetOptions() ?? throw new InvalidOperationException("The model has no options."));
        saved.ProjectionDim = option;
        byte[] file = source.Serialize();

        var unaware = (NeuralNetworkBase<double>)Create(typeName, option);
        using var _1 = unaware;
        var error = Assert.Throws<InvalidDataException>(() => unaware.Deserialize(file));
        Assert.Contains($"ProjectionDim = {oldWidth}", error.Message);
        Assert.Contains($"ProjectionDim is {option}", error.Message);

        // The way out the message names.
        var matching = (NeuralNetworkBase<double>)Create(typeName, oldWidth);
        using var _2 = matching;
        matching.Deserialize(file);
        Assert.Equal(expected, matching.Predict(image).ToArray());

        Assert.Equal(oldWidth, ((InstructionTunedVLMOptions)matching.GetOptions()).ProjectionDim);

        // Saved again, the file is consistent, and a model of another width still refuses it.
        byte[] savedAgain = matching.Serialize();
        var other = (NeuralNetworkBase<double>)Create(typeName, option);
        using var _3 = other;
        Assert.Contains($"ProjectionDim is {option}", Assert.Throws<InvalidDataException>(() => other.Deserialize(savedAgain)).Message);

        // The loader creates the model itself, so nobody chose a width: the weights decide, also for the old file.
        foreach (var contents in new[] { file, savedAgain })
        {
            var skeleton = (NeuralNetworkBase<double>)Create(typeName, option);
            using var _4 = skeleton;
            using (SerializedArchitectureAdoption.Begin())
                skeleton.Deserialize(contents);
            Assert.Equal(oldWidth, ((InstructionTunedVLMOptions)skeleton.GetOptions()).ProjectionDim);
            Assert.Equal(expected, skeleton.Predict(image).ToArray());
        }
    }
}
