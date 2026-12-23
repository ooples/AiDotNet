using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TextToSpeech.StyleEmotion;
using Xunit;

namespace AiDotNet.Tests.TextToSpeech;

/// <summary>EmotiVoice's alignment loss on recordings with fewer frames than phonemes, which have no alignment.</summary>
public class EmotiVoiceShortRecordingTests
{
    /// <summary>The official loss is <c>F.ctc_loss(..., zero_infinity=True)</c>: 0, and no gradient.</summary>
    [Theory]
    [InlineData(3, 5, true)]
    [InlineData(5, 5, false)]
    public void ForwardSumLoss_IgnoresARecordingWithoutAnAlignment(int frames, int phonemes, bool ignored)
    {
        var alignment = new EmotiVoiceAlignment<double>(AiDotNetEngine.Current, new List<LayerBase<double>>(), 8, 8);
        var scores = new Tensor<double>(Enumerable.Range(0, frames * phonemes).Select(i => -1.0 - 0.1 * (i % 7)).ToArray(), new[] { frames, phonemes });
        using var tape = new GradientTape<double>();
        var loss = alignment.ForwardSumLoss(scores);
        var gradient = tape.ComputeGradients(loss, new[] { scores })[scores].ToArray();
        if (ignored)
        {
            Assert.Equal(0.0, loss[0]);
            Assert.All(gradient, value => Assert.Equal(0.0, value));
        }
        else
        {
            Assert.InRange(loss[0], 0.01, 100.0);
            Assert.Contains(gradient, value => value != 0.0);
        }
    }
}
