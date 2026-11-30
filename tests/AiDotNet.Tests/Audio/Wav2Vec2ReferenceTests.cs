using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Threading.Tasks;
using AiDotNet.Audio.Foundations;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.Audio;

/// <summary>
/// The shared wav2vec 2.0 network against transformers' Wav2Vec2Model (tools/reference-data/wav2vec2_reference.py), in
/// its BASE (group norm, post-norm) and LARGE-LV60 (layer norm, stable pre-norm) forms.
/// </summary>
public class Wav2Vec2ReferenceTests
{
    private static JsonElement Fixture()
    {
        const string name = "wav2vec2_reference.json";
        string relative = Path.Combine("Audio", "ReferenceData", name);
        string path = Path.Combine(AppContext.BaseDirectory, relative);
        if (!File.Exists(path))
        {
            var dir = new DirectoryInfo(AppContext.BaseDirectory);
            while (dir is not null && !File.Exists(Path.Combine(dir.FullName, "tests", "AiDotNet.Tests", relative))) dir = dir.Parent;
            path = Path.Combine(dir?.FullName ?? throw new FileNotFoundException(name), "tests", "AiDotNet.Tests", relative);
        }
        return JsonDocument.Parse(File.ReadAllText(path)).RootElement;
    }

    private static double[] Values(JsonElement e) => e.EnumerateArray().Select(v => v.GetDouble()).ToArray();

    [Theory]
    [InlineData(3)]
    [InlineData(4)]
    public void Depthwise_position_convolution_matches_scalar_outputs_and_gradients(int kernel)
    {
        const int batch = 2, length = 5, channels = 3;
        var layer = new Wav2Vec2PositionalConvLayer<double>(channels, kernel, groups: channels);
        var (direction, magnitude, bias) = layer.WeightNormParameters;
        var input = new Tensor<double>(new[] { batch, length, channels });
        var seed = new Tensor<double>(new[] { batch, length, channels });
        var sources = new[] { input, direction, magnitude, bias };
        foreach (var tensor in sources)
            for (int i = 0; i < tensor.Length; i++)
                tensor[i] = 0.2 + Math.Cos(i + 1.5);
        for (int i = 0; i < seed.Length; i++) seed[i] = Math.Sin(i + 0.3);

        double[] Reference()
        {
            var result = new double[input.Length];
            for (int b = 0; b < batch; b++)
                for (int t = 0; t < length; t++)
                    for (int c = 0; c < channels; c++)
                    {
                        double sum = bias[c];
                        for (int k = 0; k < kernel; k++)
                        {
                            int src = t + k - kernel / 2;
                            if (src < 0 || src >= length) continue;
                            double norm = 0;
                            for (int j = 0; j < channels; j++) norm += direction[j, 0, k] * direction[j, 0, k];
                            sum += input[b, src, c] * magnitude[k] * direction[c, 0, k] / Math.Sqrt(norm);
                        }
                        result[(b * length + t) * channels + c] = sum;
                    }
            return result;
        }

        var engine = AiDotNetEngine.Current;
        Dictionary<Tensor<double>, Tensor<double>> gradients;
        using (var tape = new GradientTape<double>())
        {
            var actual = layer.Forward(input);
            AssertClose(Reference(), actual, 1e-10, "position");
            var loss = engine.ReduceSum(engine.TensorMultiply(actual, seed), new[] { 0, 1, 2 }, keepDims: false);
            gradients = tape.ComputeGradients(loss, sources);
        }
        double Objective() => Reference().Select((x, i) => x * seed[i]).Sum();
        const double delta = 1e-5;
        foreach (var tensor in sources)
            for (int i = 0; i < tensor.Length; i++)
            {
                double value = tensor[i];
                tensor[i] = value + delta;
                double plus = Objective();
                tensor[i] = value - delta;
                double minus = Objective();
                tensor[i] = value;
                Assert.InRange(Math.Abs(gradients[tensor][i] - (plus - minus) / (2 * delta)), 0, 1e-8);
            }
    }

    private static void AssertClose(double[] expected, Tensor<double> actual, double tolerance, string what)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) < tolerance, $"{what}[{i}]: {expected[i]} vs {actual[i]}");
    }

    [Theory(Timeout = 120000)]
    [InlineData(0)]
    [InlineData(1)]
    public async Task Forward_Features_AndOneSgdStep_MatchTheReference(int index)
    {
        await Task.Yield();
        var k = Fixture().GetProperty("cases")[index];
        bool layerNorm = k.GetProperty("layer_norm").GetBoolean();
        var configuration = new Wav2Vec2Configuration
        {
            ConvDims = new[] { 8, 8, 8 }, ConvKernels = new[] { 10, 3, 2 }, ConvStrides = new[] { 5, 2, 2 }, ConvBias = layerNorm,
            LayerNormFeatureEncoder = layerNorm, StableLayerNorm = layerNorm, HiddenSize = 16, Layers = 2, Heads = 2,
            IntermediateSize = 32, PositionalConvKernel = 8, PositionalConvGroups = 4,
        };
        var layers = new List<LayerBase<double>>();
        var net = new Wav2Vec2Network<double>(AiDotNetEngine.Current, layers, configuration);
        var state = k.GetProperty("state");
        net.LoadTorchWeights((name, shape) =>
        {
            var v = Values(state.GetProperty(name));
            Assert.Equal(shape.Aggregate(1, (a, b) => a * b), v.Length);
            return v;
        });
        var audio = new Tensor<double>(new[] { 2, 400 }, new Vector<double>(Values(k.GetProperty("audio"))));
        var parameters = AiDotNet.Training.TapeTrainingStep<double>.CollectParameters(layers);
        Wav2Vec2Network<double>.Output output;
        Dictionary<Tensor<double>, Tensor<double>> grads;
        Tensor<double> loss;
        using (var tape = new GradientTape<double>())
        {
            output = net.Forward(audio, training: false, new Random(0));
            loss = AiDotNetEngine.Current.ReduceMean(AiDotNetEngine.Current.TensorMultiply(output.Hidden, output.Hidden), new[] { 0, 1, 2 }, false);
            grads = tape.ComputeGradients(loss, sources: parameters);
        }
        Assert.Equal(k.GetProperty("frames").GetInt32(), output.Hidden.Shape[1]);
        AssertClose(Values(k.GetProperty("extract_features")), output.Features, 1e-10, "extract_features");
        AssertClose(Values(k.GetProperty("last_hidden_state")), output.Hidden, 1e-9, "last_hidden_state");
        Assert.True(Math.Abs(k.GetProperty("loss").GetDouble() - loss[0]) < 1e-10);
        foreach (var p in parameters)
        {
            if (!grads.TryGetValue(p, out var g)) continue;
            for (int i = 0; i < p.Length; i++) p[i] -= 0.1 * g[i];
            AiDotNetEngine.Current.InvalidatePersistentTensor(p);
        }
        var after = net.Forward(audio, training: false, new Random(0)).Hidden;
        double afterLoss = after.ToArray().Average(v => v * v);
        Assert.True(Math.Abs(k.GetProperty("loss_after_sgd").GetDouble() - afterLoss) < 1e-9,
            $"{k.GetProperty("loss_after_sgd").GetDouble()} vs {afterLoss}");
    }
}
