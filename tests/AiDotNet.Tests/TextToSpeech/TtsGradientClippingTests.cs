using System.Reflection;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TextToSpeech.CodecBased;
using AiDotNet.TextToSpeech.EndToEnd;
using AiDotNet.TextToSpeech.FlowDiffusion;
using AiDotNet.TextToSpeech.MultiModal;
using Xunit;

namespace AiDotNet.Tests.TextToSpeech;

/// <summary>A model clips gradients as its official training code does. The network and the optimizer each hold a norm and the smaller
/// positive one applies, so both have to agree with the recipe.</summary>
public class TtsGradientClippingTests
{
    private static NeuralNetworkArchitecture<double> Architecture() => new(
        InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 1, outputSize: 1) { RandomSeed = 5 };

    private static (bool Clips, double Norm) Clipping(object model, Type owner, string method, params object[] arguments)
    {
        var create = owner.GetMethod(method, BindingFlags.Instance | BindingFlags.NonPublic) ?? throw new MissingMethodException(owner.Name, method);
        var optimizer = Assert.IsAssignableFrom<IGradientBasedOptimizer<double, Tensor<double>, Tensor<double>>>(create.Invoke(model, arguments));
        var options = Assert.IsAssignableFrom<GradientBasedOptimizerOptions<double, Tensor<double>, Tensor<double>>>(optimizer.GetOptions());
        return (options.EnableGradientClipping, options.MaxGradientNorm);
    }

    [Theory]
    [InlineData("sovits", GptSoVitsVersion.V2)]
    [InlineData("discriminator", GptSoVitsVersion.V2)]
    [InlineData("cfm", GptSoVitsVersion.V3)]
    [InlineData("t2s", GptSoVitsVersion.V3)]
    public void GptSoVits_DoesNotClip(string group, GptSoVitsVersion version)
    {
        var options = GptSoVitsFixture.Options();
        options.Version = version;
        using var model = new GPTSoVITS<double>(Architecture(), options);
        Assert.False(Clipping(model, typeof(GPTSoVITS<double>), "OptimizerFor", group).Clips);
        Assert.Equal(0.0, model.MaxGradNormValue);
    }

    [Fact]
    public void MaskGct_DoesNotClip()
    {
        using var model = new MaskGCT<double>(Architecture(), MaskGctOptionConstraintTests.Options());
        Assert.False(Clipping(model, typeof(MaskGCT<double>), "Optimizer").Clips);
        Assert.Equal(0.0, model.MaxGradNormValue);
    }

    /// <summary>The releases' code computes a squared error, whatever their configuration says.</summary>
    [Fact]
    public void CosyVoiceFlows_UseTheReleasedLoss()
    {
        Assert.Equal(CosyVoiceFlowLoss.SquaredError, new CosyVoiceOptions().FlowLoss);
        Assert.Equal(CosyVoiceFlowLoss.SquaredError, new CosyVoice2Options().FlowLoss);
        Assert.Equal(CosyVoiceFlowLoss.SquaredError, new GLM4VoiceOptions().FlowLoss);
    }

    [Fact]
    public void SpeechGpt_ClipsItsLanguageModelOnly()
    {
        var options = SpeechGptFixture.Options();
        options.MaxGradientNorm = 3.0;
        using var model = SpeechGptFixture.Tts<double>(options);
        Assert.Equal((true, 3.0), Clipping(model, typeof(SpeechGPT<double>), "LanguageModelOptimizer"));
        Assert.False(Clipping(model, typeof(SpeechGPT<double>), "VocoderOptimizer", "vocoder").Clips);
        // A positive norm here would also bound the vocoder, and cut the language model's 3 to 1.
        Assert.Equal(0.0, model.MaxGradNormValue);
    }
}
