using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.VisionLanguage.Generative;
using AiDotNet.VisionLanguage.Interfaces;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.VisionLanguage;

/// <summary>
/// Vision-language models whose published architecture is not implemented refuse to answer: every method that would
/// return this model's answer or action throws a clear error naming the model and the method, instead of returning numbers.
/// </summary>
public class UnavailableAnswerTests
{
    private const int Size = 32;

    public static IEnumerable<object[]> Models() => new[]
    {
        "Document.DocPedia", "Document.MPLUGDocOwl", "Document.MPLUGDocOwl15", "Document.MPLUGDocOwl2", "Document.Surya",
        "Document.TextMonkey", "Document.UReader",
        "Medical.DragonflyMed", "Medical.LLaVAMed", "Medical.MedFlamingo", "Medical.PathVLM", "Medical.RadFM",
        "Reasoning.KimiVL", "Reasoning.KimiVLThinking", "Reasoning.LLaVACoT", "Reasoning.QVQ72B", "Reasoning.SkyworkR1V",
        "Reasoning.SkyworkR1V2",
        "RemoteSensing.GeoChat", "RemoteSensing.RSGPT", "RemoteSensing.SkyEyeGPT",
        "Robotics.GR00TN1", "Robotics.Helix", "Robotics.Octo", "Robotics.PaLME", "Robotics.PiZero", "Robotics.RT2",
        "Robotics.ThreeDVLA",
        "ThreeD.GPT4Point", "ThreeD.LEOVL", "ThreeD.PointLLM", "ThreeD.SceneLLM", "ThreeD.ThreeDGraphLLM", "ThreeD.ThreeDLLM",
        "VideoLanguage.LLaVANeXTVideo", "VideoLanguage.LLaVAVideo", "VideoLanguage.LongVILA", "VideoLanguage.PLLaVA",
        "VideoLanguage.SlowFastLLaVA", "VideoLanguage.VideoChat2", "VideoLanguage.VideoLLaMA3", "VideoLanguage.VideoLLaVA",
    }.Select(name => new object[] { name });

    [Theory]
    [MemberData(nameof(Models))]
    public void AnswerMethods_ThrowAClearError(string name)
    {
        var model = Create(name);
        string type = name.Split('.')[1];
        var image = new Tensor<double>(new[] { 3, Size, Size });
        var history = new[] { ("User", "Hello"), ("Assistant", "Hi") };
        var calls = new List<(string Method, Action Call)>();
        if (model is IGenerativeVisionLanguageModel<double> generative)
        {
            calls.Add((nameof(generative.GenerateFromImage), () => generative.GenerateFromImage(image)));
            calls.Add((nameof(generative.GenerateFromImage), () => generative.GenerateFromImage(image, "Describe the image.")));
        }
        if (model is IDocumentUnderstandingModel<double> document)
        {
            calls.Add((nameof(document.ExtractText), () => document.ExtractText(image)));
            calls.Add((nameof(document.AnswerDocumentQuestion), () => document.AnswerDocumentQuestion(image, "Who signed?")));
        }
        if (model is IMedicalVLM<double> medical) calls.Add((nameof(medical.AnswerMedicalQuestion), () => medical.AnswerMedicalQuestion(image, "Is there a lesion?")));
        if (model is IRemoteSensingVLM<double> remote) calls.Add((nameof(remote.AnswerRemoteSensingQuestion), () => remote.AnswerRemoteSensingQuestion(image, "How many roads?")));
        if (model is IReasoningVLM<double> reasoning)
        {
            calls.Add((nameof(reasoning.ReasonWithChainOfThought), () => reasoning.ReasonWithChainOfThought(image, "What is 1 + 1?")));
            calls.Add((nameof(reasoning.Chat), () => reasoning.Chat(image, history, "What is this?")));
        }
        if (model is IThreeDVisionLanguageModel<double> spatial)
            calls.Add((nameof(spatial.GenerateFrom3D), () => spatial.GenerateFrom3D(new Tensor<double>(new[] { 8, 6 }), "What is this?")));
        if (model is IVideoLanguageModel<double> video) calls.Add((nameof(video.GenerateFromVideo), () => video.GenerateFromVideo(new[] { image, image }, "What happens?")));
        // RT-2, GR00T N1 and Helix compute their actions with learned heads.
        if (model is IVisionLanguageAction<double> action && type is not ("RT2" or "GR00TN1" or "Helix"))
            calls.Add((nameof(action.PredictAction), () => action.PredictAction(image, "pick up the cup")));

        Assert.True(calls.Count >= 2, $"{name} exposes no answer method.");
        foreach (var (method, call) in calls)
        {
            var error = Assert.Throws<NotSupportedException>(call);
            Assert.Contains($"{type}.{method} ", error.Message);
            Assert.Contains("not available", error.Message);
        }
    }

    // The two-argument native constructor with every size of the shared options made small.
    private static object Create(string name)
    {
        var assembly = typeof(GenerativeVLMOptions).Assembly;
        var optionsType = assembly.GetType($"AiDotNet.VisionLanguage.{name}Options", throwOnError: true)
            ?? throw new InvalidOperationException(name);
        var modelType = (assembly.GetType($"AiDotNet.VisionLanguage.{name}`1", throwOnError: true)
            ?? throw new InvalidOperationException(name)).MakeGenericType(typeof(double));
        var options = (GenerativeVLMOptions)(Activator.CreateInstance(optionsType) ?? throw new InvalidOperationException(name));
        options.ImageSize = Size;
        options.VisionDim = 16;
        options.DecoderDim = 16;
        options.NumVisionLayers = 1;
        options.NumDecoderLayers = 1;
        options.NumHeads = 2;
        options.VocabSize = 512;
        options.MaxSequenceLength = 16;
        options.DropoutRate = 0;
        optionsType.GetProperty("MaxVisualTokens")?.SetValue(options, 4);
        var architecture = new NeuralNetworkArchitecture<double>(
            inputType: InputType.ThreeDimensional, taskType: NeuralNetworkTaskType.Regression,
            inputHeight: Size, inputWidth: Size, inputDepth: 3, outputSize: 16);
        var constructor = modelType.GetConstructors().Single(c => c.GetParameters().Length == 3
            && c.GetParameters()[1].ParameterType == optionsType);
        return constructor.Invoke(new object?[] { architecture, options, null });
    }
}
