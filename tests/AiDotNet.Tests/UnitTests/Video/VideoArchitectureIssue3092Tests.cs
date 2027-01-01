using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Data.Loaders;
using AiDotNet.Engines;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.Engines;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Video.Denoising;
using AiDotNet.Video.Enhancement;
using AiDotNet.Video.Options;
using Xunit;
using VsrBuilder = AiDotNet.AiModelBuilder<double, AiDotNet.Tensors.LinearAlgebra.Tensor<double>, AiDotNet.Tensors.LinearAlgebra.Tensor<double>>;
using VsrResult = AiDotNet.Models.Results.AiModelResult<double, AiDotNet.Tensors.LinearAlgebra.Tensor<double>, AiDotNet.Tensors.LinearAlgebra.Tensor<double>>;

namespace AiDotNet.Tests.UnitTests.Video;

/// <summary>
/// Video models from issue #3092 compared with float64 torch rebuilds of their official code (hard-coded reference
/// outputs; each test names the source it reproduces).
/// </summary>
public class VideoArchitectureIssue3092Tests
{
    // Deterministic block: value[i] = base + amp * sin(phase(key) + 0.7548776662466927 * i).
    private static double[] SineBlock(string key, int n, double baseValue, double amp)
    {
        long h = 0;
        foreach (char ch in key)
            h = (h * 131 + ch) % 2147483647;
        double phase = (h % 10007) * 0.001;
        return Enumerable.Range(0, n).Select(i => baseValue + amp * Math.Sin(phase + 0.7548776662466927 * i)).ToArray();
    }

    private static NeuralNetworkArchitecture<double> Arch(int size, int outputSize = 3) => new(
        InputType.ThreeDimensional, NeuralNetworkTaskType.Regression,
        inputHeight: size, inputWidth: size, inputDepth: 3, outputSize: outputSize);

    // Convolutions get sine weights scaled by 1/sqrt(fan-in); BatchNorm gamma and beta one block at 1 +- 0.2.
    private static void SetSineParameters(IEnumerable<ILayer<double>> layers, string prefix)
    {
        int k = 0;
        foreach (var layer in layers.Where(l => l.ParameterCount > 0))
        {
            int n = (int)layer.ParameterCount;
            double[] values;
            if (layer is ConvolutionalLayer<double> conv)
            {
                values = SineBlock($"{prefix}.{k}", n, 0.0, 1.0 / Math.Sqrt(n / conv.OutputDepth));
            }
            else
            {
                // BatchNorm's parameter vector is gamma, beta, running mean, running variance; set the affine half
                // and keep the (fresh, 0 and 1) running statistics.
                values = layer.GetParameters().ToArray();
                var affine = SineBlock($"{prefix}.{k}", n / 2, 1.0, 0.2);
                Array.Copy(affine, values, affine.Length);
            }
            layer.SetParameters(new Vector<double>(values));
            k++;
        }
    }

    private static List<Tensor<double>> FastDVDNetFrames() => Enumerable.Range(0, 5)
        .Select(j => new Tensor<double>(new[] { 1, 3, 8, 8 }, new Vector<double>(SineBlock($"frame{j}", 192, 0.5, 0.4))))
        .ToList();

    [Fact(Timeout = 120000)]
    public async Task FastDVDNet_DenoiseFrame_MatchesOfficialFastDVDnet()
    {
        await Task.Yield();
        // Reference: m-tassano/fastdvdnet models.py (FastDVDnet, DenBlock, InputCvBlock, DownBlock, UpBlock,
        // OutputCvBlock) rebuilt in torch 2.16.0 float64 with chs_lyr0 = 4, eval mode, the same sine parameters in
        // module order, and model(cat(frames, 1), full((1, 1, 8, 8), 25 / 255)).
        using var m = new FastDVDNet<double>(Arch(8), new FastDVDNetOptions { NumFeatures = 4 });
        m.SetTrainingMode(false);
        var frames = FastDVDNetFrames();
        m.DenoiseFrame(frames, 25.0);
        SetSineParameters(m.Layers, "FDVD");

        var y = m.DenoiseFrame(frames, 25.0);
        Assert.Equal(new[] { 1, 3, 8, 8 }, y.Shape.ToArray());
        var expected = new (int B, int C, int Y, int X, double V)[]
        {
            (0, 0, 0, 0, 0.9190938469035136), (0, 1, 3, 5, 0.6240951530806502), (0, 2, 7, 7, -0.34878080340521556),
            (0, 0, 4, 2, -0.18313630328370895), (0, 1, 0, 7, -0.878743103708213), (0, 2, 5, 1, 0.4653694335089547),
        };
        foreach (var e in expected)
            Assert.True(Math.Abs(y[e.B, e.C, e.Y, e.X] - e.V) <= 1e-10, $"y[{e.B},{e.C},{e.Y},{e.X}] = {y[e.B, e.C, e.Y, e.X]}, torch {e.V}");
    }

    private static Tensor<double> FastDVDNetClip(string key, double baseValue, double amp)
        => new(new[] { 5, 3, 8, 8 }, new Vector<double>(SineBlock(key, 5 * 3 * 8 * 8, baseValue, amp)
            .Select(v => Math.Min(255.0, Math.Max(0.0, 127.5 + 127.5 * v))).ToArray()));

    private sealed record FastDVDNetTwoClipRun(double[] Losses, double[][] Parameters, long FusedSteps, string? Fallback);

    // Trains one step on clip A, then one on clip B, from the same sine weights, with compilation on or off.
    private static FastDVDNetTwoClipRun TrainFastDVDNetOnTwoClips(bool compile)
    {
        var original = AiDotNet.Tensors.Engines.Optimization.TensorCodecOptions.Current;
        try
        {
            AiDotNet.Tensors.Engines.Optimization.TensorCodecOptions.SetCurrent(
                new AiDotNet.Tensors.Engines.Optimization.TensorCodecOptions { EnableCompilation = compile });
            AiDotNet.Training.CompiledTapeTrainingStep<double>.Invalidate();
            AiDotNet.Training.CompiledTapeTrainingStep<double>.ResetFusedStepCount();

            using var m = new FastDVDNet<double>(Arch(8), new FastDVDNetOptions { NumFeatures = 4 });
            m.SetTrainingMode(false);
            m.DenoiseFrame(FastDVDNetFrames(), 25.0);
            SetSineParameters(m.Layers, "FDVD");

            // Different content and noise levels, so clip B's windows and noise map both differ from clip A's.
            var clips = new[]
            {
                (Noisy: FastDVDNetClip("clipA-noisy", 0.1, 0.6), Clean: FastDVDNetClip("clipA-clean", 0.1, 0.3)),
                (Noisy: FastDVDNetClip("clipB-noisy", -0.2, 0.9), Clean: FastDVDNetClip("clipB-clean", -0.2, 0.4)),
            };
            var losses = new double[clips.Length];
            var parameters = new double[clips.Length][];
            for (int i = 0; i < clips.Length; i++)
            {
                m.Train(clips[i].Noisy, clips[i].Clean);
                losses[i] = m.GetLastLoss();
                parameters[i] = m.GetParameters().ToArray();
            }

            return new FastDVDNetTwoClipRun(losses, parameters,
                AiDotNet.Training.CompiledTapeTrainingStep<double>.GetFusedStepCount(),
                AiDotNet.Training.CompiledTapeTrainingStep<double>.GetLastFallbackException()?.Message);
        }
        finally
        {
            AiDotNet.Tensors.Engines.Optimization.TensorCodecOptions.SetCurrent(original);
            AiDotNet.Training.CompiledTapeTrainingStep<double>.Invalidate();
        }
    }

    [Theory(Timeout = 120000)]
    [InlineData(8, 8)] // 6 x 6 = 36 interior responses: even, where the upper median differs from the midpoint
    [InlineData(7, 9)] // 5 x 7 = 35: odd
    public async Task FastDVDNet_RecordedNoiseSigma_EqualsTheKthvalueUpperMedian(int height, int width)
    {
        await Task.Yield();
        // The training noise map's sigma (a 0.5 quantile, higher neighbour, which a compiled plan records) must equal
        // EstimateNoiseLevel's TensorKthvalue(count / 2 + 1) for odd and even response counts alike. No parameter
        // gradient flows through it: sigma depends only on the input clip.
        using var m = new FastDVDNet<double>(Arch(8), new FastDVDNetOptions { NumFeatures = 4 });
        var clip = new Tensor<double>(new[] { 2, 3, height, width },
            new Vector<double>(SineBlock($"sigma{height}x{width}", 2 * 3 * height * width, 0.1, 0.8)));
        double expected = m.EstimateNoiseLevel(clip);
        var sigma = m.NoiseSigmaTensor(clip, height, width);
        Assert.Equal(1, sigma.Length);
        Assert.True(expected > 0, "the clip should have a nonzero noise estimate.");
        Assert.Equal(expected, sigma[0]);
    }

    [Fact(Timeout = 300000)]
    public async Task FastDVDNet_CompiledTraining_RebuildsTheWindowsAndNoiseMapFromEachClip()
    {
        await Task.Yield();
        // The frame windows and the noise map were copied out of the clip's host storage, so a compiled plan traced on
        // clip A replayed clip A's windows and noise level when it trained on clip B. They are now engine operations
        // on the clip, which the plan recomputes each step: compiled training on B matches eager training on B.
        var eager = TrainFastDVDNetOnTwoClips(compile: false);
        var compiled = TrainFastDVDNetOnTwoClips(compile: true);

        Assert.Equal(0, eager.FusedSteps);
        // Both steps ran the compiled plan; an eager fallback would make the comparison below vacuous.
        Assert.True(compiled.FusedSteps == 2,
            $"compiled training ran {compiled.FusedSteps} of 2 steps fused; last fallback: {compiled.Fallback ?? "none"}");

        for (int step = 0; step < 2; step++)
        {
            double lossScale = Math.Max(Math.Abs(eager.Losses[step]), 1e-12);
            Assert.True(Math.Abs(compiled.Losses[step] - eager.Losses[step]) <= 1e-9 * lossScale,
                $"step {step}: compiled loss {compiled.Losses[step]:R}, eager {eager.Losses[step]:R}");
        }

        // The update on clip B (parameters after B minus after A) is the gradient step on B.
        double worst = 0, scale = 0;
        for (int i = 0; i < eager.Parameters[1].Length; i++)
        {
            double eagerDelta = eager.Parameters[1][i] - eager.Parameters[0][i];
            double compiledDelta = compiled.Parameters[1][i] - compiled.Parameters[0][i];
            scale = Math.Max(scale, Math.Abs(eagerDelta));
            worst = Math.Max(worst, Math.Abs(compiledDelta - eagerDelta));
        }

        Assert.True(scale > 0, "the step on clip B did not move the parameters.");
        Assert.True(worst <= 1e-6 * scale, $"compiled update on clip B differs from eager by {worst:G6} (update scale {scale:G6}).");
    }

    [Fact(Timeout = 120000)]
    public async Task FastDVDNet_ZeroWeights_ReturnsTheCenterFrame()
    {
        await Task.Yield();
        // Each denoising block subtracts its (here zero) output from its center input, so the cascade returns frame 2.
        using var m = new FastDVDNet<double>(Arch(8), new FastDVDNetOptions { NumFeatures = 4 });
        m.SetTrainingMode(false);
        var frames = FastDVDNetFrames();
        m.DenoiseFrame(frames, 25.0);
        m.SetParameters(new Vector<double>(new double[m.ParameterCount]));
        var y = m.DenoiseFrame(frames, 25.0);
        Assert.Equal(frames[2].ToVector().ToArray(), y.ToVector().ToArray());
    }

    [Fact(Timeout = 120000)]
    public async Task BasicVSRPlusPlus_Upsampler_IsMmagicsWithTheBilinearResidual()
    {
        await Task.Yield();
        // mmagic basicvsr_plusplus_net.py upsample(): upconv1 (mid -> 4 mid), upconv2 (mid -> 4 * 64), conv_hr
        // (64 -> 64), conv_last (64 -> 3), plus img_upsample(lq) = Upsample(scale_factor=4, mode="bilinear",
        // align_corners=False). With every weight zero the output is that bilinear upscale. Reference values:
        // torch 2.16.0 float64, F.interpolate(clip, scale_factor=4, mode="bilinear", align_corners=False) with
        // clip.flatten()[i] = 0.5 + 0.5 sin(i), clip [3, 3, 16, 16].
        using var m = new BasicVSRPlusPlus<double>(Arch(16), new BasicVSRPlusPlusOptions
        { NumFeatures = 16, NumResidualBlocks = 1, NumPropagations = 1, ScaleFactor = 4 });
        using var clip = new Tensor<double>(new[] { 3, 3, 16, 16 });
        for (int i = 0; i < clip.Length; i++)
            clip.SetFlat(i, 0.5 + 0.5 * Math.Sin(i));
        m.EnhanceVideo(clip);
        Assert.Equal(3 * 64 * 9 + 3, m.Layers[m.Layers.Count - 1].ParameterCount);
        m.SetParameters(new Vector<double>(new double[m.ParameterCount]));

        var y = m.EnhanceVideo(clip);
        Assert.Equal(new[] { 3, 3, 64, 64 }, y.Shape.ToArray());
        var expected = new (int N, int C, int Y, int X, double V)[]
        {
            (0, 0, 0, 0, 0.5), (1, 2, 17, 33, 0.8113159330880612), (2, 1, 63, 63, 0.01584034404568685),
            (0, 1, 40, 5, 0.5719625136429998), (2, 0, 9, 58, 0.16529589382039553),
        };
        foreach (var e in expected)
            Assert.True(Math.Abs(y[e.N, e.C, e.Y, e.X] - e.V) <= 1e-12, $"y[{e.N},{e.C},{e.Y},{e.X}] = {y[e.N, e.C, e.Y, e.X]}, torch {e.V}");
    }

    private static VsrBuilder ClipBuilder(string name, double learningRate, List<ILayer<double>>? layers = null, int scale = 4)
    {
        var architecture = new NeuralNetworkArchitecture<double>(InputType.ThreeDimensional,
            NeuralNetworkTaskType.Regression, inputHeight: 16, inputWidth: 16, inputDepth: 3, outputSize: 3, layers: layers)
        { RandomSeed = 401 };
        var builder = new VsrBuilder();
        builder.ConfigureGpuAcceleration(new GpuAccelerationConfig { UsageLevel = GpuUsageLevel.AlwaysCpu });
        if (name == "BasicVSRPlusPlus")
            builder.ConfigureModel(new BasicVSRPlusPlus<double>(architecture, new BasicVSRPlusPlusOptions
            {
                NumFeatures = 16, NumResidualBlocks = 1, NumPropagations = 1,
                NumFrames = 2, ScaleFactor = scale, Seed = 401, LearningRate = learningRate,
            }));
        else
            builder.ConfigureModel(new MIAVSR<double>(architecture, new MIAVSROptions
            {
                NumFeatures = 8, NumHeads = 2, WindowSize = 4, NumPropagationBranches = 2,
                BlocksPerBranch = 1, ReconstructionChannels = 8, ScaleFactor = 4,
                Seed = 401, LearningRate = learningRate,
            }));
        return builder;
    }

    // A moving ramp in the byte-valued pixel domain used by CrowdTrainer. The two-frame
    // input exercises flow estimation, and the held-out ramp moves in the opposite direction.
    private static Tensor<double> Ramp(int side, bool heldOut, bool batched = false)
    {
        var pixels = new Tensor<double>([2, 3, side, side]);
        for (int t = 0; t < 2; t++)
            for (int c = 0; c < 3; c++)
                for (int y = 0; y < side; y++)
                    for (int x = 0; x < side; x++)
                        pixels[t, c, y, x] = 32 + 24 * c + 6 * (heldOut ? 1 - t : t) + (80 * x + 32 * y + 56.0) / side;
        // MIA-VSR's rank-four form is a batch of single pictures. Its clip input includes B.
        return batched ? pixels.Reshape([1, 2, 3, side, side]) : pixels;
    }

    [Theory(Timeout = 120000)]
    [InlineData("BasicVSRPlusPlus")]
    [InlineData("MIAVSR")]
    public async Task ClipEnlargement_CloneExecutesTheSameTemporalLayers(string name)
    {
        await Task.Yield();
        using var model = ClipBuilder(name, 1e-4).BuildForInference();
        using var input = Ramp(16, true, batched: true);
        using var prediction = model.Predict(input);
        using var copy = Assert.IsType<VsrResult>(model.Clone());
        using var repeat = copy.Predict(input);

        static (string Layer, double[] Output)[] Trace(VsrResult result, Tensor<double> clip)
        {
            using var observer = new AiDotNet.NeuralNetworks.Graph.LayerForwardObserver<double>();
            using var output = result.Predict(clip);
            return observer.Calls.Select(call =>
            {
                var layer = call.Layer as LayerBase<double>;
                string id = $"{call.Layer.GetType().Name}({layer?.ScalarActivation?.GetType().Name},training={layer?.InTrainingMode})";
                return (id, call.Output.ToArray());
            }).ToArray();
        }

        var left = Trace(model, input);
        var right = Trace(copy, input);
        Assert.Equal(left.Length, right.Length);
        for (int i = 0; i < left.Length; i++)
        {
            Assert.Equal(left[i].Layer, right[i].Layer);
            Assert.True(left[i].Output.SequenceEqual(right[i].Output), $"Layer call {i} ({left[i].Layer}) differs after cloning.");
        }
        Assert.Equal(prediction.ToArray(), repeat.ToArray());
    }

    [Fact(Timeout = 120000)]
    public async Task ClipEnlargement_ZeroWarmupCannotChangeRealFramePredictions()
    {
        await Task.Yield();
        using var source = ClipBuilder("MIAVSR", 1e-4).BuildForInference();
        using var input = Ramp(16, true, batched: true);
        using var cold = Assert.IsType<VsrResult>(source.Clone());
        using var warm = Assert.IsType<VsrResult>(source.Clone());
        using var zeros = new Tensor<double>([1, 2, 3, 16, 16]);
        using var warmup = warm.Predict(zeros);
        using var expected = cold.Predict(input);
        using var actual = warm.Predict(input);
        Assert.Equal(expected.ToArray(), actual.ToArray());
    }

    [Theory(Timeout = 120000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task ClipEnlargement_MiaReconstructionUsesTheSavedProjectionLayout(bool legacy)
    {
        await Task.Yield();
        var arch = new NeuralNetworkArchitecture<double>(InputType.ThreeDimensional,
            NeuralNetworkTaskType.Regression, inputHeight: 16, inputWidth: 16, inputDepth: 3, outputSize: 3);
        var layers = AiDotNet.Helpers.LayerHelper<double>.CreateDefaultMIAVSRLayers(arch,
            numFeatures: 8, windowSize: 4, numHeads: 2, feedForwardRatio: 2,
            numPropagationBranches: 2, blocksPerBranch: 1, scaleFactor: 4, reconstructionChannels: 8).ToList();
        // The old graph's last seven layers started with upconv1.
        if (legacy) layers.RemoveAt(layers.Count - 8);
        var builder = ClipBuilder("MIAVSR", 3e-5, layers);
        using var source = builder.BuildForInference();
        using var input = Ramp(16, true, batched: true);
        using (var observer = new AiDotNet.NeuralNetworks.Graph.LayerForwardObserver<double>())
        {
            using var probe = source.Predict(input);
            // The first block receives the current frame and two window-ordered
            // contexts. On the initial step the authors duplicate the current frame.
            var first = observer.Calls.Where(c => c.Layer is LayerNormalizationLayer<double>)
                .Take(3).Select(c => c.Input.ToArray()).ToArray();
            Assert.Equal(3, first.Length);
            Assert.Contains(first[0], value => value != 0);
            Assert.Equal(first[1], first[2]);
            if (legacy) Assert.All(first[1], value => Assert.Equal(0d, value));
            else Assert.Equal(first[0].OrderBy(value => value), first[1].OrderBy(value => value));

            // On the second frame mia_vsr_arch.py uses cond_n2 = cond_n1. Inspect
            // the second invocation of this block, excluding FFN and mask norms.
            var norm = observer.Calls.First(c => c.Layer is LayerNormalizationLayer<double>).Layer;
            // First prediction can execute both capture and its validation replay.
            // Check every complete two-frame trace, including the exact slot count.
            var calls = observer.Calls.Where(c => ReferenceEquals(c.Layer, norm)).ToArray();
            Assert.NotEmpty(calls);
            for (int start = 0; start < calls.Length; start += 6)
            {
                var trace = calls.Skip(start).Take(6).ToArray();
                Assert.Equal(6, trace.Length);
                var next = trace.Skip(3).Select(c => c.Input.ToArray()).ToArray();
                Assert.Equal(3, next.Length);
                Assert.Contains(next[1], value => value != 0);
                if (legacy) Assert.All(next[2], value => Assert.Equal(0d, value));
                else Assert.Equal(next[1], next[2]);
            }
        }
        var weights = new double[source.GetParameters().Length];
        Assert.Equal(legacy ? 12243 : 12827, weights.Length);

        // Map red through center taps only. With all branch convolutions zero, the
        // new layout uses a half-strength projection. The old layout doubles the
        // spatial feature and goes straight to the first pixel-shuffle stage.
        void Red(int layer, int copies, double value)
        {
            var conv = Assert.IsType<ConvolutionalLayer<double>>(layers[layer]);
            int start = checked((int)layers.Take(layer).Sum(l => l.ParameterCount));
            for (int c = 0; c < copies; c++)
                weights[start + c * conv.InputDepth * 9 + 4] = value;
        }
        Red(0, 1, 1);
        if (!legacy) Red(layers.Count - 8, 1, 0.5);
        Red(layers.Count - 7, 4, 1);
        Red(layers.Count - 5, 4, 1);
        Red(layers.Count - 3, 1, 1);
        Red(layers.Count - 2, 1, 0.125);
        using var model = Assert.IsType<VsrResult>(source.WithParameters(new Vector<double>(weights)));
        using var output = model.Predict(input);
        var pixels = output.ToArray();
        // Independent FP64 PyTorch conv2d center taps followed by two pixel_shuffle(2)
        // stages, leaky_relu(0.1), conv_hr, conv_last and the bilinear x4 input.
        var samples = new (int Pixel, double OldRed, double NewRed, double Green)[]
        {
            (0, 51.875, 44.09375, 65.5), (3, 53.75, 45.96875, 67.375),
            (4, 56.25, 47.53124999999999, 68.625), (67, 53.75, 45.96875, 67.375),
            (555, 120.5, 102.59375, 120.625), (2049, 71.125, 60.34375, 80.75),
            (4095, 183.12499999999997, 155.65624999999997, 170.5),
        };
        foreach (var (i, oldRed, newRed, green) in samples)
        {
            Assert.True(Math.Abs(pixels[i] - (legacy ? oldRed : newRed)) <= 1e-12);
            Assert.True(Math.Abs(pixels[64 * 64 + i] - green) <= 1e-12);
        }
        using var restored = new VsrBuilder().DeserializeModel(builder.SerializeModel(model));
        Assert.Equal(weights, restored.GetParameters().ToArray());
        Assert.Equal(pixels, restored.Predict(input).ToArray());
        using var clone = Assert.IsType<VsrResult>(restored.Clone());
        Assert.Equal(pixels, clone.Predict(input).ToArray());
    }

    [Fact(Timeout = 120000)]
    public async Task ClipEnlargement_MiaAveragesComposedFlowBeforeRounding()
    {
        await Task.Yield();
        var builder = ClipBuilder("MIAVSR", 3e-5);
        using var fitted = builder.BuildForInference();
        using var clip = new Tensor<double>([1, 3, 3, 16, 16]);
        for (int t = 0; t < 3; t++)
            for (int c = 0; c < 3; c++)
                for (int y = 0; y < 16; y++)
                    for (int x = 0; x < 16; x++)
                        clip[0, t, c, y, x] = 32 + 6 * t + 24 * c + (80 * x + 32 * y + 56.0) / 16;

        using var initial = fitted.Predict(clip);
        var weights = new double[fitted.GetParameters().Length];
        // Pass red through conv_first, retain it with zero branch residuals,
        // and set the finest SPyNet module's two biases to a constant flow.
        weights[4] = 1;
        int module = 2 * (8 * 7 * 7 + 1);
        int flow = weights.Length - 5 * module;
        weights[flow + module - 2] = 1.35;
        weights[flow + module - 1] = 0.35;
        using var model = Assert.IsType<VsrResult>(fitted.WithParameters(new Vector<double>(weights)));
        using var observer = new AiDotNet.NeuralNetworks.Graph.LayerForwardObserver<double>();
        using var output = model.Predict(clip);
        var norm = observer.Calls.First(c => c.Layer is LayerNormalizationLayer<double>).Layer;
        var calls = observer.Calls.Where(c => ReferenceEquals(c.Layer, norm)).ToArray();
        Assert.NotEmpty(calls);
        // PyTorch float64 grid_sample with zero padding, avg_pool2d(8), nearest
        // upsampling and nearest feature sampling. Averaging the dense two-hop
        // fields produces horizontal shifts 2.7 and 2.4721875 across the top row.
        var expected = new (int X, int Y, double One, double Two)[]
        {
            (0, 0, 46.5, 64.5), (5, 0, 71.5, 89.5), (7, 1, 83.5, 101.5),
            (8, 0, 86.5, 99.5), (13, 0, 111.5, 124.5), (14, 0, 116.5, 0),
            (15, 0, 0, 0), (0, 8, 62.5, 80.5), (10, 12, 120.5, 133.5),
            (0, 15, 76.5, 0), (15, 15, 0, 0),
        };
        for (int start = 0; start < calls.Length; start += 9)
        {
            var trace = calls.Skip(start).Take(9).ToArray();
            Assert.Equal(9, trace.Length);
            var two = trace[7].Input.ToArray();
            var one = trace[8].Input.ToArray();
            foreach (var (x, y, previous, earlier) in expected)
            {
                // Attention itself uses a custom 4x4 window, independent of pooling.
                int window = y / 4 * 4 + x / 4;
                int row = window * 16 + y % 4 * 4 + x % 4;
                Assert.True(Math.Abs(255 * one[row * 8] - previous) <= 1e-12,
                    $"One hop ({x},{y}): {255 * one[row * 8]} vs {previous}");
                Assert.True(Math.Abs(255 * two[row * 8] - earlier) <= 1e-12,
                    $"Two hops ({x},{y}): {255 * two[row * 8]} vs {earlier}");
            }
        }
        // A compiled predictor can inspect parameters after the real forward. That
        // must not inject a second, blank clip into the temporal trace or affect replay.
        using var replay = model.Predict(clip);
        Assert.Equal(output.ToArray(), replay.ToArray());
    }

    [Fact(Timeout = 120000)]
    public async Task ClipEnlargement_TwoScaleSecondOrderSurvivesDarkInputs()
    {
        // The old single-convolution pyramid at seed 31 displaced every pixel
        // outside the frame. Observe the actual i+2 alignment slot independently
        // of the direct output, with the i+1 recurrence disabled.
        await Task.Yield();
        var architecture = new NeuralNetworkArchitecture<double>(InputType.ThreeDimensional,
            NeuralNetworkTaskType.Regression, inputHeight: 32, inputWidth: 32, inputDepth: 3, outputSize: 2)
        { RandomSeed = 31 };
        var network = new BasicVSRPlusPlus<double>(architecture, new BasicVSRPlusPlusOptions
        {
            ScaleFactor = 2, NumFeatures = 8, NumResidualBlocks = 1, NumPropagations = 1, Seed = 31
        }) { DisableFirstOrderPropagationForTesting = true };
        var slot = Array.Empty<double>();
        network.BackwardAlignInputRecorder = (t, data) =>
        {
            if (t == 0) slot = data.ToArray().Skip(2 * 8 * 32 * 32).ToArray();
        };
        var builder = new VsrBuilder();
        builder.ConfigureGpuAcceleration(new GpuAccelerationConfig { UsageLevel = GpuUsageLevel.AlwaysCpu });
        builder.ConfigureModel(network);
        using var model = builder.BuildForInference();
        var random = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(2);
        using var clip = new Tensor<double>([3, 3, 32, 32]);
        for (int i = 0; i < clip.Length; i++) clip[i] = random.NextDouble();
        using var changed = new Tensor<double>(clip.ToArray(), [3, 3, 32, 32]);
        for (int i = 2 * 3 * 32 * 32; i < changed.Length; i++) changed[i] += 0.5;
        using var before = model.Predict(clip);
        var initial = slot;
        using var after = model.Predict(changed);
        Assert.Equal(8 * 32 * 32, initial.Length);
        Assert.True(initial.Zip(slot, (x, y) => Math.Abs(x - y)).Max() > 1e-9);
        Assert.True(before.ToArray().Zip(after.ToArray(), (x,y) => Math.Abs(x-y)).Take(3 * 64 * 64).Max() > 1e-9);
    }

    [Fact(Timeout = 120000)]
    public async Task ClipEnlargement_OriginalTwoFoldFlowStillRoundTripsExactly()
    {
        await Task.Yield();
        // The original 2x RGB checkpoint begins with a single SpyNetLayer.
        // Its coefficients and predictions must survive loading with the new
        // native default, including re-saving after a clone.
        var layers = AiDotNet.Helpers.LayerHelper<double>.CreateBasicVSRPlusPlusLayers(
            channels: 3, height: 16, width: 16, numFeatures: 16, scaleFactor: 2,
            numResidualBlocks: 1, numPropagations: 1, numLevels: 5, deformGroups: 8,
            growthChannels: 32).ToList();
        var builder = ClipBuilder("BasicVSRPlusPlus", 3e-5, layers, scale: 2);
        using var legacy = builder.BuildForInference();
        using var clip = Ramp(16, true, batched: true);
        using var before = legacy.Predict(clip);
        Assert.Equal(new[] { 1, 2, 3, 32, 32 }, before.Shape.ToArray());
        var weights = legacy.GetParameters().ToArray();
        using var current = ClipBuilder("BasicVSRPlusPlus", 3e-5, scale: 2).BuildForInference();
        using var output = current.Predict(clip);
        Assert.NotEqual(weights.Length, current.GetParameters().Length);
        using var restored = new VsrBuilder().DeserializeModel(builder.SerializeModel(legacy));
        using var copy = Assert.IsType<VsrResult>(restored.Clone());
        using var resaved = new VsrBuilder().DeserializeModel(builder.SerializeModel(copy));
        foreach (var model in new[] { restored, copy, resaved })
        {
            Assert.Equal(weights, model.GetParameters().ToArray());
            using var prediction = model.Predict(clip);
            Assert.Equal(before.ToArray(), prediction.ToArray());
        }
    }

    [Fact(Timeout = 120000)]
    public async Task ClipEnlargement_TwoScaleExtensionRetainsTrainingAndCheckpoints()
    {
        Assert.Equal(7, new BasicVSRPlusPlusOptions().NumResidualBlocks);
        Assert.Equal(15, new BasicVSRPlusPlusOptions { ScaleFactor = 2 }.NumResidualBlocks);
        Assert.Equal(3, new BasicVSRPlusPlusOptions { NumResidualBlocks = 3, ScaleFactor = 2 }.NumResidualBlocks);
        var builder = ClipBuilder("BasicVSRPlusPlus", 3e-5, scale: 2);
        using var baseline = ClipBuilder("BasicVSRPlusPlus", 3e-5, scale: 2).BuildForInference();
        using var clip = Ramp(16, true, batched: true);
        using var before = baseline.Predict(clip);
        builder.ConfigureDataLoader(DataLoaders.Streaming<double, Tensor<double>, Tensor<double>>(
            1, (_, _) => Task.FromResult((Ramp(16, false), Ramp(32, false))), batchSize: 1),
            new StreamingTrainingOptions<double, Tensor<double>, Tensor<double>> { MaxSteps = 1, Seed = 401 });
        using var fitted = await builder.BuildAsync();
        using var output = fitted.Predict(clip);
        Assert.Equal(new[] { 1, 2, 3, 32, 32 }, output.Shape.ToArray());
        var expected = output.ToArray();
        Assert.False(expected.SequenceEqual(before.ToArray()));
        using var restored = new VsrBuilder().DeserializeModel(builder.SerializeModel(fitted));
        Assert.Equal(fitted.GetParameters().ToArray(), restored.GetParameters().ToArray());
        Assert.Equal(expected, restored.Predict(clip).ToArray());
        using var clone = Assert.IsType<VsrResult>(restored.Clone());
        Assert.Equal(expected, clone.Predict(clip).ToArray());
    }

    [Fact(Timeout = 120000)]
    public async Task ClipEnlargement_SecondOrderGridMatchesTorchvisionOffsetsAndComposedFlow()
    {
        await Task.Yield();
        var builder = ClipBuilder("BasicVSRPlusPlus", 1e-4);
        using var fitted = builder.BuildForInference();
        using var clip = new Tensor<double>([1, 3, 3, 16, 16]);
        for (int t = 0; t < 3; t++)
            for (int c = 0; c < 3; c++)
                for (int y = 0; y < 16; y++)
                    for (int x = 0; x < 16; x++)
                        clip[0, t, c, y, x] = 32 + 6 * t + 24 * c + (80 * x + 32 * y + 56.0) / 16;
        using var prediction = fitted.Predict(clip);
        var weights = new double[fitted.GetParameters().Length];
        int cursor = 0;
        int Conv(int input, int output, int kernel = 3)
        {
            int start = cursor;
            cursor += output * (input * kernel * kernel + 1);
            return start;
        }
        int Trunk(int input, int blocks)
        {
            int start = Conv(input, 16);
            for (int i = 0; i < 2 * blocks; i++) Conv(16, 16);
            return start;
        }

        // A constant flow of (+0.5,+0.25) on SPyNet's 32x32 lattice is resized to
        // (+0.25,+0.125) on this 16x16 clip. The two-hop flow must also be warped.
        for (int level = 0; level < 6; level++)
        {
            Conv(8, 32, 7);
            Conv(32, 64, 7);
            Conv(64, 32, 7);
            Conv(32, 16, 7);
            Conv(16, 2, 7);
        }
        weights[cursor - 2] = 0.5;
        weights[cursor - 1] = 0.25;
        weights[Trunk(3, 5) + 4] = 1;
        for (int branch = 0; branch < 2; branch++)
        {
            Conv(52, 16);
            Conv(16, 16);
            Conv(16, 16);
            Conv(16, 432);
            // Nonzero offsets and distinct masks on the center taps of both sources.
            int bias = cursor - 432;
            weights[bias + 8] = 0.025;
            weights[bias + 9] = -0.05;
            weights[bias + 152] = -0.02;
            weights[bias + 153] = 0.015;
            weights[bias + 292] = 0.25;
            weights[bias + 364] = -0.5;
            int deform = Conv(32, 16);
            weights[deform + 4] = 0.5;
            weights[deform + 16 * 9 + 4] = 0.25;
            weights[Trunk(32 + 16 * branch, 1) + 4] = 1;
        }
        int reconstruction = Trunk(48, 5);
        weights[reconstruction + 16 * 9 + 4] = 0.5;
        weights[reconstruction + 32 * 9 + 4] = 0.25;
        foreach (int channels in new[] { 64, 256 })
        {
            int shuffle = Conv(16, channels);
            for (int c = 0; c < 4; c++) weights[shuffle + c * 16 * 9 + 4] = 1;
        }
        weights[Conv(64, 64) + 4] = 1;
        weights[Conv(64, 3) + 4] = 0.125;
        Assert.Equal(weights.Length, cursor);
        using var model = Assert.IsType<VsrResult>(fitted.WithParameters(new Vector<double>(weights)));
        using var output = model.Predict(clip);
        Assert.Equal(new[] { 1, 3, 3, 64, 64 }, output.Shape.ToArray());
        // PyTorch float64 grid_sample(align_corners=True), torchvision deform_conv2d with
        // 16 groups of interleaved dy/dx and sigmoid masks, then two pixel_shuffle(2).
        var samples = new (int Index, double A, double B, double C)[]
        {
            (0, 39.82134558128747, 46.265666099889046, 52.39765604880468),
            (4, 43.80030187096761, 50.24932422788104, 56.172910670723056),
            (555, 101.79944388885336, 108.1343233783531, 113.46751103002546),
            (2049, 56.921156750459765, 63.33206588629127, 69.32256163339083),
            (4095, 155.94569412571187, 162.65982099220489, 167.90688755915104),
        };
        var pixels = output.ToArray();
        foreach (var (index, first, middle, last) in samples)
        {
            var expected = new[] { first, middle, last };
            for (int t = 0; t < 3; t++)
            {
                double actual = pixels[t * (3 * 64 * 64) + index];
                Assert.True(Math.Abs(actual - expected[t]) <= 1e-12, $"Frame {t}, pixel {index}: {actual} vs {expected[t]}");
            }
        }
        using var restored = new VsrBuilder().DeserializeModel(builder.SerializeModel(model));
        Assert.Equal(weights, restored.GetParameters().ToArray());
        Assert.Equal(pixels, restored.Predict(clip).ToArray());
    }

    // Check the actual generated group names. A round-trip on one revision
    // cannot detect a renamed group, because that reader and writer agree.
    private sealed class BasicVsrLayoutProbe : BasicVSRPlusPlus<double>
    {
        internal BasicVsrLayoutProbe(NeuralNetworkArchitecture<double> architecture)
            : base(architecture, new BasicVSRPlusPlusOptions
            {
                NumFeatures = 16, NumResidualBlocks = 1, NumPropagations = 1,
                NumFrames = 2, ScaleFactor = 4, Seed = 401,
            }) { }

        internal void AssertHistoricalAliases(bool grid)
        {
            var groups = GetGeneratedAdditionalLayerGroups().ToDictionary(group => group.StableId);
            foreach (var (id, index) in new[] {
                ("AiDotNet.Video.Enhancement.BasicVSRPlusPlus<T>::FeatExtract", 1),
                ("AiDotNet.Video.Enhancement.BasicVSRPlusPlus<T>::OutputConv", Layers.Count - 1),
                ("AiDotNet.Video.Enhancement.BasicVSRPlusPlus<T>::FlowEstimator", 0) })
            {
                Assert.True(groups.ContainsKey(id), $"Historical auxiliary-layer group {id} disappeared.");
                var members = groups[id].Get().Where(layer => layer is not null).ToList();
                if (grid) Assert.Empty(members);
                else Assert.Same(Layers[index], Assert.Single(members));
            }
        }
    }

    [Theory(Timeout = 120000)]
    [InlineData(true)]
    [InlineData(false)]
    public async Task ClipEnlargement_PreservesLegacyMemberIdentifiersForBothLayouts(bool grid)
    {
        await Task.Yield();
        var layers = grid ? null : AiDotNet.Helpers.LayerHelper<double>.CreateBasicVSRPlusPlusLayers(
            channels: 3, height: 16, width: 16, numFeatures: 16, numResidualBlocks: 1, numPropagations: 1).ToList();
        var architecture = new NeuralNetworkArchitecture<double>(InputType.ThreeDimensional,
            NeuralNetworkTaskType.Regression, inputHeight: 16, inputWidth: 16, inputDepth: 3,
            outputSize: 3, layers: layers) { RandomSeed = 401 };
        var probe = new BasicVsrLayoutProbe(architecture);
        var builder = new VsrBuilder();
        builder.ConfigureGpuAcceleration(new GpuAccelerationConfig { UsageLevel = GpuUsageLevel.AlwaysCpu });
        builder.ConfigureModel(probe);
        using var model = builder.BuildForInference();
        using var input = Ramp(16, true, batched: true);
        using var prediction = model.Predict(input);
        Assert.Equal(new[] { 1, 2, 3, 64, 64 }, prediction.Shape.ToArray());
        probe.AssertHistoricalAliases(grid);
    }

    [Fact(Timeout = 120000)]
    public async Task ClipEnlargement_RetainsOlderFrameOnlyAlignmentWidthsOnReload()
    {
        await Task.Yield();
        var layers = AiDotNet.Helpers.LayerHelper<double>.CreateBasicVSRPlusPlusLayers(
            channels: 3, height: 16, width: 16, numFeatures: 16, numResidualBlocks: 1, numPropagations: 1).ToList();
        // The previous sequential layout bound both deformable layers and both
        // propagation convolutions to C channels instead of 3C and 2C.
        for (int i = 3; i < 7; i++)
            Assert.IsAssignableFrom<LayerBase<double>>(layers[i]).ResolveFromShape([16, 16, 16]);

        var builder = ClipBuilder("BasicVSRPlusPlus", 3e-5, layers);
        using var fitted = builder.BuildForInference();
        using var input = Ramp(16, true, batched: true);
        using var prediction = fitted.Predict(input);
        var expected = prediction.ToArray();
        Assert.Equal(new[] { 1, 2, 3, 64, 64 }, prediction.Shape.ToArray());
        using var changed = Ramp(16, true, batched: true);
        changed[0, 0, 0, 8, 8] += 91;
        using var other = fitted.Predict(changed);
        var pixels = other.ToArray();
        int frame = 3 * 64 * 64;
        Assert.False(expected.Take(frame).SequenceEqual(pixels.Take(frame)));
        Assert.Equal(expected.Skip(frame), pixels.Skip(frame));
        using var restored = new VsrBuilder().DeserializeModel(builder.SerializeModel(fitted));
        Assert.Equal(fitted.GetParameters().ToArray(), restored.GetParameters().ToArray());
        Assert.Equal(expected, restored.Predict(input).ToArray());
        using var clone = Assert.IsType<VsrResult>(restored.Clone());
        Assert.Equal(expected, clone.Predict(input).ToArray());
    }

    [Theory(Timeout = 120000)]
    [InlineData(1)]
    [InlineData(2)]
    public async Task ClipEnlargement_PropagationDoesNotMixClips(int count)
    {
        await Task.Yield();
        using var model = ClipBuilder("BasicVSRPlusPlus", 1e-4).BuildForInference();
        using var first = Ramp(16, false);
        using var second = Ramp(16, true);
        var clips = new[] { first, second }.Take(count).ToArray();
        using var batch = new Tensor<double>(clips.SelectMany(x => x.ToArray()).ToArray(), [count, 2, 3, 16, 16]);
        using var together = model.Predict(batch);
        Assert.Equal(new[] { count, 2, 3, 64, 64 }, together.Shape.ToArray());
        var separate = clips.SelectMany(clip => model.Predict(clip).ToArray()).ToArray();
        Assert.Equal(separate, together.ToArray());
        // A singleton batch previously bypassed both propagation directions because the
        // batch dimension was used as the frame count. Change only the first input frame.
        var altered = batch.ToArray();
        Array.Copy(second.ToArray(), altered, 3 * 16 * 16);
        using var changed = new Tensor<double>(altered, [count, 2, 3, 16, 16]);
        var output = model.Predict(changed).ToArray();
        const int frameSize = 3 * 64 * 64;
        Assert.False(separate.Skip(frameSize).Take(frameSize).SequenceEqual(output.Skip(frameSize).Take(frameSize)));
        Assert.Equal(separate.Skip(2 * frameSize), output.Skip(2 * frameSize));
    }

    [Theory(Timeout = 120000)]
    [InlineData("BasicVSRPlusPlus")]
    [InlineData("MIAVSR")]
    public async Task ClipEnlargement_UsesTheReleasedConv2dInitialization(string name)
    {
        await Task.Yield();
        using var fitted = ClipBuilder(name, 1e-4).BuildForInference();
        using var input = Ramp(16, false, batched: name == "MIAVSR");
        using var prediction = fitted.Predict(input);
        var values = fitted.GetParameters().ToArray();
        // The authors leave nn.Conv2d.reset_parameters in effect for BasicVSR++ conv_last
        // (the last layer, 64 -> 3), and MIA-VSR conv_first (the first layer, 3 -> 8).
        // PyTorch uses kaiming_uniform_(a=sqrt(5)) for the weights and the same uniform
        // bounds for the bias. The flat parameter order is [kernel, bias] per convolution.
        bool last = name == "BasicVSRPlusPlus";
        int inputs = last ? 64 : 3, outputs = last ? 3 : 8;
        int fanIn = 3 * 3 * inputs;
        int length = outputs * (fanIn + 1);
        int offset = last ? values.Length - length : 0;
        double bound = 1.0 / Math.Sqrt(fanIn);
        var block = values.Skip(offset).Take(length).ToArray();
        Assert.Equal(length, block.Length);
        Assert.All(block, value => Assert.InRange(value, -bound, bound));
        Assert.Contains(block.Skip(fanIn * outputs), value => value != 0);
    }

    [Theory(Timeout = 120000)]
    [InlineData("BasicVSRPlusPlus", 1e-4)]
    [InlineData("MIAVSR", 2e-4)]
    [InlineData("BasicVSRPlusPlus", 3e-5)]
    [InlineData("MIAVSR", 3e-5)]
    public async Task ClipEnlargement_FirstAdamUpdateHonorsTheRate(string name, double rate)
    {
        var caller = AiDotNetEngine.Current;
        using var baseline = ClipBuilder(name, rate).BuildForInference();
        using var heldOut = Ramp(16, true, batched: name == "MIAVSR");
        var before = baseline.Predict(heldOut).ToArray();
        var initial = baseline.GetParameters().ToArray();

        var builder = ClipBuilder(name, rate);
        builder.ConfigureDataLoader(DataLoaders.Streaming<double, Tensor<double>, Tensor<double>>(
            1, (_, _) => Task.FromResult((Ramp(16, false), Ramp(64, false))), batchSize: 1),
            new StreamingTrainingOptions<double, Tensor<double>, Tensor<double>> { MaxSteps = 1, Seed = 401 });
        using var trained = await builder.BuildAsync();
        var prediction = trained.Predict(heldOut);
        var expectedShape = name == "MIAVSR" ? new[] { 1, 2, 3, 64, 64 } : new[] { 2, 3, 64, 64 };
        Assert.Equal(expectedShape, prediction.Shape.ToArray());
        var after = prediction.ToArray();
        Assert.All(after, value => Assert.InRange(value, 0, 255));
        Assert.False(before.SequenceEqual(after));
        // Adam's first bias-corrected update is lr * gradient / (abs(gradient) + epsilon).
        // The largest gradient here is well above epsilon, so the extremal step is the peak rate.
        var final = trained.GetParameters().ToArray();
        Assert.Equal(initial.Length, final.Length);
        double largest = initial.Zip(final, (x, y) => Math.Abs(x - y)).Max();
        Assert.InRange(largest, rate * 0.999, rate * 1.000001);
        using var clone = Assert.IsType<VsrResult>(trained.Clone());
        Assert.Equal(after, clone.Predict(heldOut).ToArray());
        Assert.Equal(before, baseline.Predict(heldOut).ToArray());
        Assert.Same(caller, AiDotNetEngine.Current);
    }

    [Theory(Timeout = 120000)]
    [InlineData("BasicVSRPlusPlus")]
    [InlineData("MIAVSR")]
    public async Task ClipEnlargement_SeededHeadSurvivesReload(string name)
    {
        await Task.Yield();
        var builder = ClipBuilder(name, 3e-5);
        using var fitted = builder.BuildForInference();
        using var input = Ramp(16, true, batched: name == "MIAVSR");
        var before = fitted.Predict(input).ToArray();
        using var restored = new VsrBuilder().DeserializeModel(builder.SerializeModel(fitted));
        Assert.Equal(before, restored.Predict(input).ToArray());
    }
}
