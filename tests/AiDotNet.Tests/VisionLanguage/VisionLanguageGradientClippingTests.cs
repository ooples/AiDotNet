using System;
using System.Reflection;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.VisionLanguage.Encoders;
using AiDotNet.VisionLanguage.Foundational;
using AiDotNet.VisionLanguage.InstructionTuned;
using Xunit;

namespace AiDotNet.Tests.VisionLanguage;

/// <summary>
/// The default gradient clipping of models whose official training code does not clip at 1, the library's default. Both the
/// network and its optimizer clip, and the smaller norm wins, so both must hold the official value (0: no clipping).
/// </summary>
public class VisionLanguageGradientClippingTests
{
    [Theory]
    [InlineData(typeof(OpenCLIP<double>), 0.0)]
    [InlineData(typeof(ViLT<double>), 0.0)]
    [InlineData(typeof(MiniGPT4<double>), 0.0)]
    [InlineData(typeof(VinVL<double>), 10.0)]
    public void NetworkAndOptimizer_ClipAsTheOfficialTraining(Type type, double norm)
    {
        var architecture = new NeuralNetworkArchitecture<double>(inputType: InputType.ThreeDimensional,
            taskType: NeuralNetworkTaskType.Regression, inputHeight: 224, inputWidth: 224, inputDepth: 3, outputSize: 16);
        NeuralNetworkBase<double> model = type == typeof(OpenCLIP<double>)
            ? new OpenCLIP<double>(architecture, new OpenCLIPOptions { NumVisionLayers = 1, NumTextLayers = 1 })
            : type == typeof(ViLT<double>)
                ? new ViLT<double>(architecture, new ViLTOptions { NumVisionLayers = 1, NumTextLayers = 1, NumFusionLayers = 1 })
            : type == typeof(MiniGPT4<double>)
                ? new MiniGPT4<double>(architecture, new MiniGPT4Options { NumVisionLayers = 1, NumQFormerLayers = 1, NumDecoderLayers = 1 })
            : new VinVL<double>(architecture, new VinVLOptions { NumVisionLayers = 1, NumTextLayers = 1, NumFusionLayers = 1 });
        using var _ = model;

        Assert.Equal(norm, model.EffectiveMaxGradNormValue);
        var field = type.GetField("_optimizer", BindingFlags.Instance | BindingFlags.NonPublic)
            ?? throw new InvalidOperationException($"{type.Name} has no optimizer field.");
        var optimizer = Assert.IsAssignableFrom<GradientBasedOptimizerBase<double, Tensor<double>, Tensor<double>>>(field.GetValue(model));
        Assert.Equal(norm, optimizer.TapeStepGradientClipNorm);
    }
}
