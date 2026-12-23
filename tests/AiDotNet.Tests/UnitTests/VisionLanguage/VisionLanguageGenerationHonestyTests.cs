using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.VisionLanguage.Generative;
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

    private static object Create(string typeName)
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
}
