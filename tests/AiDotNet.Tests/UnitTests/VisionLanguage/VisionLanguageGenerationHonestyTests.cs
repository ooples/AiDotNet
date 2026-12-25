using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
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

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void EncodeImage_StopsAtTheOriginalConnectorAfterConstruction(bool appendLayer)
    {
        var options = new LLaVA15Options
        {
            ImageSize = 28, VisionDim = 8, DecoderDim = 8, ProjectionDim = 32, NumVisionLayers = 1,
            NumDecoderLayers = 4, NumHeads = 2, VocabSize = 16, MaxSequenceLength = 8, DropoutRate = 0,
        };
        using var model = new LLaVA15<double>(new NeuralNetworkArchitecture<double>(
            inputType: InputType.ThreeDimensional, taskType: NeuralNetworkTaskType.Regression,
            inputHeight: 28, inputWidth: 28, inputDepth: 3, outputSize: 8), options);
        model.SetTrainingMode(false);
        var image = new Tensor<double>(new[] { 1, 3, 28, 28 });
        for (int i = 0; i < image.Length; i++) image[i] = (i % 13) / 13.0;
        double[] expected = model.EncodeImage(image).ToArray();

        // Half of this model's layers would include a full decoder block.
        if (appendLayer) model.AddDropoutLayer(0.2);
        else
        {
            options.DropoutRate = 0.1;
            options.NumVisionLayers = 2;
            options.NumDecoderLayers = 1;
        }
        Assert.Equal(expected, model.EncodeImage(image).ToArray());
    }

    /// <summary>Loads a file the model must refuse, twice, and checks that each refusal leaves the whole model as it was.</summary>
    private static string RefusedTwice(NeuralNetworkBase<double> model, byte[] file, Tensor<double> image)
    {
        var options = model.GetOptions();
        string Settings() => string.Join("\n", options.GetType().GetProperties()
            .Where(p => p.CanRead && p.GetIndexParameters().Length == 0 && (p.PropertyType.IsValueType || p.PropertyType == typeof(string)))
            .OrderBy(p => p.Name, StringComparer.Ordinal).Select(p => $"{p.Name}={p.GetValue(options)}"));
        var prediction = model.Predict(image).ToArray();
        var layers = model.Layers.ToArray();
        string settings = Settings();
        string message = "";
        for (int attempt = 0; attempt < 2; attempt++)
        {
            string now = Assert.Throws<InvalidDataException>(() => model.Deserialize(file)).Message;
            if (attempt > 0) Assert.Equal(message, now);
            message = now;
            Assert.Same(options, model.GetOptions());
            Assert.Equal(settings, Settings());
            Assert.Equal(layers.Length, model.Layers.Count);
            for (int i = 0; i < layers.Length; i++) Assert.Same(layers[i], model.Layers[i]);
            Assert.Equal(prediction, model.Predict(image).ToArray());
        }
        return message;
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
        string error = RefusedTwice(unaware, file, image);
        Assert.Contains($"ProjectionDim = {oldWidth}", error);
        Assert.Contains($"ProjectionDim is {option}", error);

        // The built connector matches even if the caller has reused its options with another width.
        var matching = (NeuralNetworkBase<double>)Create(typeName, oldWidth);
        using var _2 = matching;
        Assert.IsAssignableFrom<InstructionTunedVLMOptions>(matching.GetOptions()).ProjectionDim = option;
        matching.Deserialize(file);
        Assert.Equal(expected, matching.Predict(image).ToArray());

        Assert.Equal(oldWidth, ((InstructionTunedVLMOptions)matching.GetOptions()).ProjectionDim);

        // Conversely, editing the option to match the saved width cannot resize a narrower connector.
        byte[] savedAgain = matching.Serialize();
        var other = (NeuralNetworkBase<double>)Create(typeName, option);
        using var _3 = other;
        Assert.IsAssignableFrom<InstructionTunedVLMOptions>(other.GetOptions()).ProjectionDim = oldWidth;
        Assert.Contains($"ProjectionDim is {option}", RefusedTwice(other, savedAgain, image));

        // A file whose second connector layer reads 95 values: input shape [96] and output shape [16] identify it.
        byte[] pattern = new[] { 1, oldWidth, 1, 16 }.SelectMany(BitConverter.GetBytes).ToArray();
        int at = Assert.Single(Enumerable.Range(0, savedAgain.Length - pattern.Length + 1),
            i => savedAgain[i] == 1 && savedAgain[i + 4] == oldWidth && savedAgain.Skip(i).Take(pattern.Length).SequenceEqual(pattern));
        byte[] damaged = (byte[])savedAgain.Clone();
        damaged[at + 4] = oldWidth - 1;
        Assert.Contains("damaged connector", RefusedTwice(matching, damaged, image));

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

    /// <summary>
    /// A model saved by the released 0.236.1 with ProjectionDim 40 and a connector 32 wide: a caller who asks for another
    /// width gets the error and its way out; in a model the loader created itself, the weights decide.
    /// </summary>
    [Fact]
    public void AFileOfVersion02361_LoadsWithItsConnectorWidth()
    {
        using var json = System.Text.Json.JsonDocument.Parse(File.ReadAllText(
            Path.Combine(AppContext.BaseDirectory, "NeuralNetworks", "ReferenceData", "eagle_0_236_1.json")));
        var root = json.RootElement;
        double[] Values(string name) => root.GetProperty(name).EnumerateArray().Select(v => v.GetDouble()).ToArray();
        byte[] model = root.GetProperty("model").GetBytesFromBase64();
        int stated = root.GetProperty("projectionDim").GetInt32(), width = root.GetProperty("connectorWidth").GetInt32();
        var image = new Tensor<double>(new[] { 1, 3, 28, 28 });
        for (int i = 0; i < image.Length; i++) image[i] = (i % 13) / 13.0;
        Eagle<double> New(int projectionDim) => new(
            new NeuralNetworkArchitecture<double>(inputType: InputType.ThreeDimensional,
                taskType: NeuralNetworkTaskType.Regression, inputHeight: 28, inputWidth: 28, inputDepth: 3, outputSize: 8),
            new EagleOptions
            {
                ImageSize = 28, VisionDim = 8, DecoderDim = 8, ProjectionDim = projectionDim, NumVisionLayers = 1,
                NumDecoderLayers = 1, NumHeads = 2, VocabSize = 16, MaxSequenceLength = 8, DropoutRate = 0,
            });
        static int Width(object? loaded) =>
            ((InstructionTunedVLMOptions)Assert.IsType<Eagle<double>>(loaded).GetOptions()).ProjectionDim;
        static void Close(double[] expected, Tensor<double> actual)
        {
            Assert.Equal(expected.Length, actual.Length);
            for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], actual[i], 1e-12);
        }

        using var refusing = New(stated);
        string error = RefusedTwice(refusing, model, image);
        Assert.Contains($"ProjectionDim = {width}", error);
        Assert.Contains($"ProjectionDim is {stated}", error);

        using var matching = New(width);
        matching.Deserialize(model);
        Close(Values("prediction"), matching.Predict(image));
        Assert.Equal(width, Width(matching));

        // The file ends the encoder one layer early, before the connector's normalization. Normalizing the pixels here
        // gives what EncodeImage feeds its ten layers: embedding, normalization, five of the vision block, three of the connector.
        var options = (EagleOptions)matching.GetOptions();
        var features = new Tensor<double>(new[] { 1, 3, 28, 28 });
        for (int i = 0; i < image.Length; i++)
            features[i] = (image[i] - options.ImageMean[i / 784]) / options.ImageStd[i / 784];
        double Cosine(Tensor<double> a)
        {
            double[] left = a.ToArray(), right = matching.EncodeImage(image).ToArray();
            return left.Zip(right, (l, r) => l * r).Sum() / Math.Sqrt(left.Sum(v => v * v) * right.Sum(v => v * v));
        }
        for (int i = 0; i < 9; i++) features = matching.Layers[i].Forward(features);
        Assert.IsType<LayerNormalizationLayer<double>>(matching.Layers[9]);
        Assert.True(Cosine(features) < 0.9999, "The last connector layer changes nothing here, so this test cannot see whether it ran.");
        Assert.Equal(1, Cosine(matching.Layers[9].Forward(features)), 1e-9);
        var encoded = matching.EncodeImage(image).ToArray();
        matching.AddDropoutLayer(0.2);
        Assert.Equal(encoded, matching.EncodeImage(image).ToArray());

        // The loader's way: it creates the model from the type's defaults and lets it adopt the file. The corrected width is
        // saved from then on, so the file it writes loads into a model created with that width.
        using var adopting = New(stated);
        using (SerializedArchitectureAdoption.Begin())
            adopting.Deserialize(model);
        Close(Values("prediction"), adopting.Predict(image));
        Assert.Equal(width, Width(adopting));
        using var second = New(width);
        second.Deserialize(adopting.Serialize());
        Close(Values("prediction"), second.Predict(image));
        Assert.Equal(width, Width(second));
    }
}
