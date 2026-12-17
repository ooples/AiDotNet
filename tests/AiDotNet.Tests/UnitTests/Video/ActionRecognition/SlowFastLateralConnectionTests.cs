using System.Reflection;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Video.ActionRecognition;
using AiDotNet.Video.Options;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Video.ActionRecognition;

/// <summary>
/// Regression tests for issue #2998 item 3: SlowFast fuses the fast pathway into the slow one through lateral
/// connections (Feichtenhofer et al. 2019, Sec. 3.4), and accepts rank-5 clips.
/// </summary>
public class SlowFastLateralConnectionTests
{
    private static SlowFast<double> Create() => new(
        new NeuralNetworkArchitecture<double>(InputType.ThreeDimensional, NeuralNetworkTaskType.MultiClassClassification,
            inputHeight: 32, inputWidth: 32, inputDepth: 3, outputSize: 5),
        new SlowFastOptions { NumClasses = 5, SlowFrames = 2, Alpha = 4, SlowChannels = 8, FastChannels = 2 });

    private static Tensor<double> Clip(int seed, params int[] shape)
    {
        var r = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(seed);
        var t = new Tensor<double>(shape);
        for (int i = 0; i < t.Length; i++) t[i] = r.NextDouble();
        return t;
    }

    [Fact]
    public void Classify_Rank5Clips_MatchFrameStackedInput()
    {
        var model = Create();
        var stacked = Clip(1, 1, 24, 32, 32);           // [B, T * C, H, W], frame-major
        var expected = model.Classify(stacked);

        // [B, T, C, H, W] is the same memory; [B, C, T, H, W] is its transpose.
        var btc = new Tensor<double>(new[] { 1, 8, 3, 32, 32 });
        var bct = new Tensor<double>(new[] { 1, 3, 8, 32, 32 });
        for (int t = 0; t < 8; t++)
            for (int c = 0; c < 3; c++)
                for (int y = 0; y < 32; y++)
                    for (int x = 0; x < 32; x++)
                    {
                        double v = stacked[0, t * 3 + c, y, x];
                        btc[0, t, c, y, x] = v;
                        bct[0, c, t, y, x] = v;
                    }

        var fromBtc = model.Classify(btc);
        var fromBct = model.Classify(bct);
        Assert.Equal(new[] { 1, 5 }, fromBct.Shape.ToArray());
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.Equal(expected[i], fromBtc[i], 12);
            Assert.Equal(expected[i], fromBct[i], 12);
        }
    }

    [Fact]
    public void Classify_AmbiguousRank5Clip_IsRejectedWithClearMessage()
    {
        var model = Create();
        var ex = Assert.Throws<ArgumentException>(() => model.Classify(new Tensor<double>(new[] { 1, 4, 5, 32, 32 })));
        Assert.Contains("rank-5", ex.Message);
    }

    [Fact]
    public void LateralConnections_CarryFastFeaturesIntoTheSlowPathway()
    {
        var model = Create();
        var clip = Clip(2, 1, 24, 32, 32);
        var before = model.Classify(clip);

        var field = typeof(SlowFast<double>).GetField("_lateralLayers", BindingFlags.Instance | BindingFlags.NonPublic);
        Assert.NotNull(field);
        var laterals = (List<ILayer<double>>)(field?.GetValue(model) ?? throw new InvalidOperationException());
        Assert.Equal(3, laterals.Count);

        // Every lateral is live: perturbing any one of them changes the prediction.
        foreach (var lateral in laterals)
        {
            var p = lateral.GetParameters();
            var original = new Vector<double>(p.ToArray());
            for (int i = 0; i < p.Length; i++) p[i] += 0.5;
            lateral.SetParameters(p);
            var after = model.Classify(clip);
            lateral.SetParameters(original);

            double diff = 0;
            for (int i = 0; i < before.Length; i++) diff = Math.Max(diff, Math.Abs(before[i] - after[i]));
            Assert.True(diff > 1e-9, "A lateral connection had no effect on the output.");
        }
    }
}
