using AiDotNet.ActivationFunctions;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.NeuralNetworks;

public class ManifoldHyperConnectionAndMorTests
{
    private const int F = 6;
    private const int N = 4;

    private static DenseLayer<double> Block(int seed)
    {
        var block = new DenseLayer<double>(F, (IActivationFunction<double>)new TanhActivation<double>());
        _ = block.Forward(new Tensor<double>(new[] { 1, F }));
        var rng = new Random(seed);
        var p = block.GetParameters();
        for (int i = 0; i < p.Length; i++) p[i] = rng.NextDouble() - 0.5;
        block.SetParameters(p);
        return block;
    }

    private static Tensor<double> Random(int seed, params int[] shape)
    {
        var rng = new Random(seed);
        var t = new Tensor<double>(shape);
        var span = t.AsWritableSpan();
        for (int i = 0; i < span.Length; i++) span[i] = rng.NextDouble() * 2 - 1;
        return t;
    }

    private static void SetMixingLogits(ManifoldHyperConnectionLayer<double> layer, double[] logits)
        => logits.AsSpan().CopyTo(layer.GetTrainableParameters()[0].AsWritableSpan());

    [Fact]
    public void Expand_mhc_collapse_preserves_shape_and_carries_no_state_between_calls()
    {
        var expand = new HyperConnectionExpandLayer<double>(N);
        var mhc = new ManifoldHyperConnectionLayer<double>(Block(1), featureSize: F, numStreams: N);
        var collapse = new HyperConnectionCollapseLayer<double>(N);
        Assert.Equal(20, mhc.SinkhornIterations);
        Assert.Equal(N * N + 2 * N + Block(1).ParameterCount, mhc.ParameterCount);

        var x = Random(2, 2, 3, F);
        var streams = expand.Forward(x);
        Assert.Equal(new[] { 2, 3, N, F }, streams.Shape.ToArray());
        var y1 = mhc.Forward(streams);
        Assert.Equal(streams.Shape.ToArray(), y1.Shape.ToArray());
        Assert.Equal(new[] { 2, 3, F }, collapse.Forward(y1).Shape.ToArray());

        // An unrelated call in between changes nothing: the streams live in the activation.
        _ = mhc.Forward(expand.Forward(Random(3, 2, 3, F)));
        Assert.Equal(y1.ToArray(), mhc.Forward(streams).ToArray());
    }

    [Fact]
    public void Forward_is_mixing_plus_the_gated_block_output_of_the_softmax_read()
    {
        var block = Block(4);
        var mhc = new ManifoldHyperConnectionLayer<double>(block, featureSize: F, numStreams: N);
        var p = mhc.GetTrainableParameters();
        var rng = new Random(5);
        foreach (var t in p)
        {
            var s = t.AsWritableSpan();
            for (int i = 0; i < s.Length; i++) s[i] = rng.NextDouble() * 3 - 1.5;
        }

        var x = Random(6, 3, N, F);
        var y = mhc.Forward(x).ToArray();
        var h = mhc.ProjectMixingMatrix().ToArray();
        var readLogits = p[1].ToArray();
        var writeLogits = p[2].ToArray();
        double z = readLogits.Sum(Math.Exp);
        var read = readLogits.Select(v => Math.Exp(v) / z).ToArray();
        var write = writeLogits.Select(v => 1 / (1 + Math.Exp(-v))).ToArray();
        var xs = x.ToArray();
        for (int b = 0; b < 3; b++)
        {
            var blended = new double[F];
            for (int k = 0; k < N; k++)
                for (int c = 0; c < F; c++)
                    blended[c] += read[k] * xs[(b * N + k) * F + c];
            var fx = block.Forward(new Tensor<double>(new[] { 1, F }, new Vector<double>(blended))).ToArray();
            for (int i = 0; i < N; i++)
                for (int c = 0; c < F; c++)
                {
                    double expected = write[i] * fx[c];
                    for (int j = 0; j < N; j++) expected += h[i * N + j] * xs[(b * N + j) * F + c];
                    Assert.Equal(expected, y[(b * N + i) * F + c], 10);
                }
        }
    }

    [Fact]
    public void The_mixing_matrix_never_expands_and_stays_within_the_documented_distance_of_doubly_stochastic()
    {
        var rng = new Random(9);
        var cases = new List<(int Streams, double[] Logits)>
        {
            // The worst case an adversarial search finds for N = 4: logits at opposite ends of the clamp, repeated rows.
            (4, new[] { 2.0, -2, 2, 2, -2, 2, -2, -2, 2, -2, 2, 2, 2, -2, 2, 2 }),
            (2, new[] { 50.0, 50, -50, 50 }),   // far outside the clamp
        };
        foreach (int n in new[] { 2, 3, 4, 8 })
            for (int c = 0; c < 50; c++)
                cases.Add((n, Enumerable.Range(0, n * n).Select(_ => c % 2 == 0 ? (rng.Next(2) * 4.0 - 2) : rng.NextDouble() * 8 - 4).ToArray()));

        foreach (var (n, logits) in cases)
        {
            var layer = new ManifoldHyperConnectionLayer<double>(new ActivationLayer<double>((IActivationFunction<double>)new IdentityActivation<double>()), F, n);
            SetMixingLogits(layer, logits);
            var h = layer.ProjectMixingMatrix().ToArray();
            Assert.All(h, v => Assert.True(v >= 0));
            for (int i = 0; i < n; i++)
            {
                double row = 0, col = 0;
                for (int j = 0; j < n; j++) { row += h[i * n + j]; col += h[j * n + i]; }
                Assert.InRange(row, 0.99, 1 + 1e-12);
                Assert.InRange(col, 0.99, 1 + 1e-12);
            }

            Assert.True(SpectralNorm(h, n) <= 1 + 1e-9, $"N={n}: ||H||2 = {SpectralNorm(h, n)}");
        }
    }

    private static double SpectralNorm(double[] h, int n)
    {
        // Power iteration on H^T H.
        var v = Enumerable.Repeat(1.0 / Math.Sqrt(n), n).ToArray();
        double lambda = 0;
        for (int it = 0; it < 500; it++)
        {
            var hv = new double[n];
            for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) hv[i] += h[i * n + j] * v[j];
            var hthv = new double[n];
            for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) hthv[j] += h[i * n + j] * hv[i];
            double norm = Math.Sqrt(hthv.Sum(a => a * a));
            if (norm == 0) return 0;
            lambda = norm;
            for (int i = 0; i < n; i++) v[i] = hthv[i] / norm;
        }
        return Math.Sqrt(lambda);
    }

    [Fact]
    public void Wrong_stream_layouts_and_shape_changing_blocks_are_rejected()
    {
        var mhc = new ManifoldHyperConnectionLayer<double>(Block(1), featureSize: F, numStreams: N);
        Assert.Throws<ArgumentException>(() => mhc.Forward(new Tensor<double>(new[] { 2, N, F + 1 })));
        Assert.Throws<ArgumentException>(() => mhc.Forward(new Tensor<double>(new[] { 2, N + 1, F })));
        Assert.Throws<ArgumentException>(() => mhc.Forward(new Tensor<double>(new[] { F })));
        Assert.Throws<ArgumentException>(() => new HyperConnectionCollapseLayer<double>(N).Forward(new Tensor<double>(new[] { 2, N + 1, F })));

        var widening = new ManifoldHyperConnectionLayer<double>(
            new DenseLayer<double>(F + 2, (IActivationFunction<double>)new IdentityActivation<double>()), featureSize: F, numStreams: N);
        Assert.Throws<InvalidOperationException>(() => widening.Forward(new Tensor<double>(new[] { 2, N, F })));
    }

    [Fact]
    public void At_initialization_expand_then_collapse_around_an_identity_mix_is_near_a_plain_residual()
    {
        // With H = I (the bound clamps the initial logits to a near-identity), a uniform read of identical streams
        // reads x, and the collapse averages x + w_i F(x) over the streams.
        var block = Block(7);
        var mhc = new ManifoldHyperConnectionLayer<double>(block, featureSize: F, numStreams: N);
        var x = Random(8, 2, F);
        var y = new HyperConnectionCollapseLayer<double>(N).Forward(mhc.Forward(new HyperConnectionExpandLayer<double>(N).Forward(x))).ToArray();
        var fx = block.Forward(x).ToArray();
        var write = mhc.GetTrainableParameters()[2].ToArray().Select(v => 1 / (1 + Math.Exp(-v))).Average();
        var h = mhc.ProjectMixingMatrix().ToArray();
        double mixScale = Enumerable.Range(0, N).Sum(j => Enumerable.Range(0, N).Sum(i => h[i * N + j])) / N;
        var xs = x.ToArray();
        for (int i = 0; i < xs.Length; i++)
            Assert.Equal(mixScale * xs[i] + write * fx[i], y[i], 10);
    }

    [Fact]
    public void MixtureOfRecursionsLayer_Forward_PreservesShapeAndDeterministicOutput()
    {
        var mor = new MixtureOfRecursionsLayer<float>(modelDimension: 16, feedForwardDimension: 32, maxDepth: 4, seed: 101);
        Assert.Equal(4, mor.MaxDepth);
        var x = Tensor<float>.CreateRandom(2, 6, 16);
        var y1 = mor.Forward(x);
        var y2 = mor.Forward(x);

        Assert.Equal(x.Shape.ToArray(), y1.Shape.ToArray());
        Assert.Equal(y1.AsSpan().ToArray(), y2.AsSpan().ToArray());
        foreach (float v in y1.AsSpan())
        {
            Assert.False(float.IsNaN(v) || float.IsInfinity(v));
        }
    }

    [Fact]
    public void MixtureOfRecursionsLayer_RejectsAWrongModelDimension()
    {
        var mor = new MixtureOfRecursionsLayer<float>(modelDimension: 16, feedForwardDimension: 32, maxDepth: 2, seed: 1);
        // 2 x 24 elements is divisible by 16 but the last axis is not the model dimension.
        Assert.Throws<ArgumentException>(() => mor.Forward(new Tensor<float>(new[] { 2, 24 })));
    }

    [Fact]
    public async Task AiModelBuilder_EndToEnd_WithManifoldHyperConnectionAndMixtureOfRecursions_TrainsSavesAndPredicts()
    {
        NeuralNetworkArchitecture<float> Arch() => new(
            inputType: AiDotNet.Enums.InputType.OneDimensional,
            taskType: AiDotNet.Enums.NeuralNetworkTaskType.Regression,
            inputSize: 8,
            outputSize: 4,
            layers: new List<ILayer<float>>
            {
                new DenseLayer<float>(16),
                new HyperConnectionExpandLayer<float>(4),
                new ManifoldHyperConnectionLayer<float>(
                    new DenseLayer<float>(16, (IActivationFunction<float>)new TanhActivation<float>()), featureSize: 16, numStreams: 4),
                new ManifoldHyperConnectionLayer<float>(
                    new DenseLayer<float>(16, (IActivationFunction<float>)new TanhActivation<float>()), featureSize: 16, numStreams: 4),
                new HyperConnectionCollapseLayer<float>(4),
                new MixtureOfRecursionsLayer<float>(modelDimension: 16, feedForwardDimension: 32, maxDepth: 3, seed: 7),
                new DenseLayer<float>(4),
            });
        var model = new FeedForwardNeuralNetwork<float>(Arch());
        var mixingBefore = ((ManifoldHyperConnectionLayer<float>)model.Layers[2]).GetTrainableParameters()[0].ToArray();

        var x = Tensor<float>.CreateRandom(4, 8);
        var y = Tensor<float>.CreateRandom(4, 4);
        var result = await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(model)
            .BuildAsync(x, y);

        var pred = result.Predict(x);
        Assert.Equal(new[] { 4, 4 }, pred.Shape.ToArray());
        Assert.All(pred.ToArray(), v => Assert.False(float.IsNaN(v) || float.IsInfinity(v)));
        // The mixing logits receive gradients and train.
        Assert.NotEqual(mixingBefore, ((ManifoldHyperConnectionLayer<float>)model.Layers[2]).GetTrainableParameters()[0].ToArray());

        // A serialized round trip rebuilds the wrapped blocks and reproduces the predictions.
        var restored = new FeedForwardNeuralNetwork<float>(Arch());
        restored.Deserialize(model.Serialize());
        Assert.Equal(model.Predict(x).ToArray(), restored.Predict(x).ToArray());
    }
}
