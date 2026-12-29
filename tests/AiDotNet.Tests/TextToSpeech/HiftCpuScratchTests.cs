using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TextToSpeech.CodecBased;
using AiDotNet.TextToSpeech.Vocoders;
using Xunit;

namespace AiDotNet.Tests.TextToSpeech;

[Collection("EngineCurrentGlobalState")]
public sealed class HiftCpuScratchTests
{
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ResidualScratchPreservesCallerAndWaveform(bool causal)
    {
        var prior = AiDotNetEngine.Current;
        var layers = new List<LayerBase<float>>();
        try
        {
            var engine = new CpuEngine();
            AiDotNetEngine.Current = engine;
            var options = new CosyVoice3Options();
            var model = new HiftGenerator<float>(engine, layers, new HiftConfiguration(
                16, 32, options.HiftHarmonics, options.SampleRate, 0.1, 0.003, 10,
                options.HiftUpsampleRates, options.HiftUpsampleKernels, 16, 4, new[] { 3, 7, 11 },
                new[] { new[] { 1, 3, 5 }, new[] { 1, 3, 5 }, new[] { 1, 3, 5 } },
                options.HiftSourceKernels, Enumerable.Range(0, 3).Select(_ => new[] { 1, 3, 5 }).ToArray(),
                0.1, 0.99, 32, Causal: causal), new Random(11));
            foreach (var layer in layers) layer.SetTrainingMode(false);
            using var noGrad = new NoGradScope<float>();
            const int frames = 6;
            var values = Enumerable.Range(0, 16 * frames).Select(i => (float)Math.Sin(0.21 * i)).ToArray();
            var input = new Tensor<float>(values, new[] { 1, 16, frames });
            float[] expected;
            using (TensorArena.Suspend())
                expected = model.Forward(input, new Random(17)).ToArray();

            using var caller = TensorArena.Create();
            var mel = engine.TensorMultiplyScalar(input, 1f);
            var audio = model.Forward(mel, new Random(17));
            Assert.Equal(expected, audio.ToArray());
            Assert.Equal(expected, model.Forward(mel, new Random(17)).ToArray());
            Assert.Equal(values, mel.ToArray());
            Assert.Equal(expected, audio.ToArray());
            Assert.Same(caller, TensorArena.Current);
        }
        finally
        {
            foreach (var layer in layers) layer.Dispose();
            AiDotNetEngine.Current = prior;
        }
    }
}
