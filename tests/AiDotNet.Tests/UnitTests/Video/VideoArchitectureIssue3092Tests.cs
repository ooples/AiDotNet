using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Video.Denoising;
using AiDotNet.Video.Enhancement;
using AiDotNet.Video.Options;
using Xunit;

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
}
