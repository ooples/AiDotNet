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
