using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Diffusion.StyleTransfer;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Diffusion;

/// <summary>
/// A default U-Net whose attention blocks were decorated after construction (T-LoRA adapters) clones with the same
/// decorations and adapter state. The clone is rebuilt from constructor arguments, which do not record a decoration,
/// so it used to come back undecorated and predict without the source's adapters.
/// </summary>
public class DecoratedUNetCloneTests
{
    private static UNetNoisePredictor<float> Build() => new(
        inputChannels: 4, outputChannels: 4, baseChannels: 32, channelMultipliers: new[] { 1, 2 },
        numResBlocks: 1, attentionResolutions: new[] { 1 }, contextDim: 64, inputHeight: 8, seed: 42);

    private static Vector<float> Wave(int length, double frequency, double scale)
    {
        var v = new Vector<float>(length);
        for (int i = 0; i < length; i++) v[i] = (float)(scale * Math.Sin(frequency * (i + 1)));
        return v;
    }

    private static List<TLoRAAttentionAdapter<float>> Adapters(UNetNoisePredictor<float> predictor)
    {
        var found = new List<TLoRAAttentionAdapter<float>>();
        predictor.DecorateAttentionBlocks((block, _, _) =>
        {
            if (block is TLoRAAttentionAdapter<float> adapter) found.Add(adapter);
            return block;
        });
        return found;
    }

    [Fact]
    public void Clone_OfADecoratedDefaultUNet_KeepsItsAdaptersAndPredictsTheSame()
    {
        using var source = Build();
        var random = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(5);
        int wrapped = source.DecorateAttentionBlocks((block, channels, _) =>
            new TLoRAAttentionAdapter<float>(block, channels, rank: 4, totalTimesteps: 1000, random: random));
        Assert.True(wrapped > 0);

        // Every weight non-zero, the adapters' zero-initialized up-projections included, so each adapter reaches the
        // output.
        source.SetParameters(Wave((int)source.ParameterCount, 0.618, 0.05));
        var adapters = Adapters(source);
        Assert.Equal(wrapped, adapters.Count);
        foreach (var adapter in adapters) adapter.SetAdapterState(Wave(adapter.AdapterParameterCount, 0.31, 0.2));

        var sample = new Tensor<float>(new[] { 1, 4, 8, 8 });
        for (int i = 0; i < sample.Length; i++) sample[i] = (float)Math.Sin(0.3 * i);
        var context = new Tensor<float>(new[] { 1, 1, 64 });
        for (int i = 0; i < context.Length; i++) context[i] = (float)Math.Cos(0.7 * i);
        var expected = source.PredictNoise(sample, 10, context).ToArray();
        Assert.Equal(expected, source.PredictNoise(sample, 10, context).ToArray());

        using var clone = Assert.IsType<UNetNoisePredictor<float>>(source.Clone());
        var cloneAdapters = Adapters(clone);
        Assert.Equal(adapters.Count, cloneAdapters.Count);
        for (int i = 0; i < adapters.Count; i++)
        {
            Assert.NotSame(adapters[i], cloneAdapters[i]);
            Assert.Equal(adapters[i].Adapter.GetParameters().ToArray(), cloneAdapters[i].Adapter.GetParameters().ToArray());
        }
        Assert.Equal(source.GetParameters().ToArray(), clone.GetParameters().ToArray());
        Assert.Equal(expected, clone.PredictNoise(sample, 10, context).ToArray());
        Assert.Equal(expected, source.PredictNoise(sample, 10, context).ToArray());

        // Independent: retraining the source's adapters leaves the clone's prediction where it was.
        foreach (var adapter in adapters) adapter.SetAdapterState(Wave(adapter.AdapterParameterCount, 0.17, 0.3));
        Assert.NotEqual(expected, source.PredictNoise(sample, 10, context).ToArray());
        Assert.Equal(expected, clone.PredictNoise(sample, 10, context).ToArray());
    }
}
