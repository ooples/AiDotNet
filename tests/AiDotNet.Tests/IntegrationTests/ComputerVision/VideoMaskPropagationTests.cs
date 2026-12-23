using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.ComputerVision.Segmentation.Foundation;
using AiDotNet.ComputerVision.Segmentation.Medical;
using AiDotNet.ComputerVision.Segmentation.Video;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Video.Options;
using AiDotNet.Video.Segmentation;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.ComputerVision;

/// <summary>Following marked regions through a video on a build result, with every kind of model that can do it.</summary>
public class VideoMaskPropagationTests
{
    private const int Side = 64;

    private static NeuralNetworkArchitecture<double> Architecture(int channels = 3) => new(inputType: InputType.ThreeDimensional,
        taskType: NeuralNetworkTaskType.BinaryClassification, inputHeight: Side, inputWidth: Side, inputDepth: channels, outputSize: 1);

    private static EfficientTAM<double> Tam() => new(Architecture(), options: new EfficientTAMOptions
    {
        ModelSize = EfficientTAMModelSize.Tiny, ImageSize = 32, VitEmbeddingDimension = 16, VitDepth = 2, VitHeadCount = 2, VitWindowSize = 2,
        VitGlobalAttentionBlockIndexes = new[] { 1 }, ModelDimension = 32, MemoryDimension = 16, DecoderHeadCount = 2, MaskDecoderMlpDimension = 32,
        MemoryAttentionLayerCount = 1, MemoryAttentionFeedForwardDimension = 32, MemoryFuserDimension = 32, MemoryBankSize = 3, Seed = 5,
        MemoryCrossAttention = MemoryCrossAttention.PooledScores,
    });

    // Every model that can follow a region from the frames alone, at a small size.
    private static IFullModel<double, Tensor<double>, Tensor<double>> Create(string name) => name switch
    {
        "Cutie" => new Cutie<double>(Architecture(), options: new CutieOptions { NumFeatures = 16, MemorySize = 4 }),
        "XMem" => new XMem<double>(Architecture(), new XMemOptions { NumFeatures = 16 }),
        "EfficientTAM" => Tam(),
        "SAM2" => new SAM2<double>(Architecture(), options: new SAM2Options
        {
            HieraEmbeddingDimension = 16, HieraStageDepths = new[] { 1, 1, 1, 1 }, HieraInitialHeadCount = 1, HieraWindowSizes = new[] { 8, 4, 2, 1 },
            HieraGlobalAttentionBlockIndexes = new[] { 2 }, ModelDimension = 16, MemoryDimension = 8, DecoderHeadCount = 4,
            MemoryAttentionLayerCount = 1, MemoryAttentionFeedForwardDimension = 32, MemoryFuserDimension = 32, MaskDecoderMlpDimension = 64,
        }),
        "SAM21" => new SAM21<double>(Architecture(), options: new SAM21Options
        {
            ModelSize = SAM21ModelSize.Tiny, ImageSize = 32, HieraEmbeddingDimension = 8, HieraStageDepths = new[] { 1, 1, 1, 1 },
            HieraInitialHeadCount = 1, HieraWindowSizes = new[] { 4, 4, 2, 1 }, HieraGlobalAttentionBlockIndexes = new[] { 2 },
            ModelDimension = 32, MemoryDimension = 16, DecoderHeadCount = 2, MaskDecoderMlpDimension = 32, MemoryAttentionLayerCount = 1,
            MemoryAttentionFeedForwardDimension = 32, MemoryFuserDimension = 32, MemoryBankSize = 3, Seed = 5,
        }),
        "MedSAM2" => new MedSAM2<double>(Architecture(channels: 1), options: new MedSAM2Options
        {
            ImageSize = 32, HieraEmbeddingDimension = 8, HieraStageDepths = new[] { 1, 1, 1, 1 }, HieraInitialHeadCount = 1,
            HieraWindowSizes = new[] { 4, 4, 2, 1 }, HieraGlobalAttentionBlockIndexes = new[] { 2 }, ModelDimension = 32, MemoryDimension = 16,
            DecoderHeadCount = 2, MaskDecoderMlpDimension = 32, MemoryAttentionLayerCount = 1, MemoryAttentionFeedForwardDimension = 32,
            MemoryFuserDimension = 32, MemoryBankSize = 3, Seed = 5,
        }),
        _ => throw new ArgumentOutOfRangeException(nameof(name), name, null),
    };

    private static int Channels(string name) => name == "MedSAM2" ? 1 : 3;

    private static AiModelResult<double, Tensor<double>, Tensor<double>> Result(IFullModel<double, Tensor<double>, Tensor<double>> model) =>
        new() { Model = model };

    private static Tensor<double> Video(int frames, int channels = 3)
    {
        var video = new Tensor<double>(new[] { frames, channels, Side, Side });
        for (int i = 0; i < video.Length; i++) video[i] = 0.5 + (0.5 * Math.Sin((0.23 * i) + (i / (channels * Side * Side))));
        return video;
    }

    private static Tensor<double> Masks(int objects)
    {
        var masks = new Tensor<double>(new[] { objects, Side, Side });
        for (int o = 0; o < objects; o++)
            for (int y = 8; y < 30; y++)
                for (int x = 6 + (28 * o); x < 26 + (28 * o); x++) masks[o, y, x] = 0.9;
        return masks;
    }

    private static double[] Binary(Tensor<double> mask) => mask.ToArray().Select(value => value > 0.5 ? 1.0 : 0.0).ToArray();

    private static double[] Part(Tensor<double> masks, int frame)
    {
        int size = masks.Length / masks.Shape[0];
        return masks.ToArray().Skip(frame * size).Take(size).ToArray();
    }

    [Theory(Timeout = 600000)]
    [InlineData("Cutie")]
    [InlineData("XMem")]
    [InlineData("EfficientTAM")]
    [InlineData("SAM2")]
    [InlineData("SAM21")]
    [InlineData("MedSAM2")]
    public async Task SeveralRegions_GiveOneMaskPerFrameAndObject(string name)
    {
        await Task.Yield();
        var result = Result(Create(name));
        var video = Video(3, Channels(name));
        var masks = result.PropagateMask(video, Masks(2));
        Assert.Equal(new[] { 3, 2, Side, Side }, masks.Shape.ToArray());
        Assert.All(masks.ToArray(), value => Assert.True(value is 0.0 or 1.0));
        Assert.Equal(Binary(Masks(2)), Part(masks, 0));

        // A call leaves no state behind.
        Assert.Equal(masks.ToArray(), result.PropagateMask(video, Masks(2)).ToArray());

        var one = result.PropagateMask(video, new Tensor<double>(Masks(1).ToArray(), new[] { Side, Side }));
        Assert.Equal(new[] { 3, Side, Side }, one.Shape.ToArray());
    }

    [Theory(Timeout = 600000)]
    [InlineData("EfficientTAM")]
    [InlineData("SAM2")]
    [InlineData("SAM21")]
    [InlineData("MedSAM2")]
    public async Task AMaskInALaterFrame_IsFollowedInBothDirections(string name)
    {
        await Task.Yield();
        int channels = Channels(name), size = channels * Side * Side;
        var result = Result(Create(name));
        var video = Video(4, channels);
        var masks = result.PropagateMask(video, Masks(1), maskFrame: 2);
        Assert.Equal(new[] { 4, 1, Side, Side }, masks.Shape.ToArray());
        Assert.Equal(Binary(Masks(1)), Part(masks, 2));

        // After the mask's frame it equals a video that starts there.
        var rest = new Tensor<double>(video.ToArray().Skip(2 * size).ToArray(), new[] { 2, channels, Side, Side });
        Assert.Equal(Part(result.PropagateMask(rest, Masks(1)), 1), Part(masks, 3));

        // MedSAM2 starts the backward pass afresh, so there it equals the reversed video too.
        if (name != "MedSAM2") return;
        var back = new Tensor<double>(Enumerable.Range(0, 3).SelectMany(i => video.ToArray().Skip((2 - i) * size).Take(size)).ToArray(),
            new[] { 3, channels, Side, Side });
        var reversed = result.PropagateMask(back, Masks(1));
        Assert.Equal(Part(reversed, 1), Part(masks, 1));
        Assert.Equal(Part(reversed, 2), Part(masks, 0));
    }

    [Theory(Timeout = 600000)]
    [InlineData(true)]
    [InlineData(false)]
    public async Task ModelsThatTrackFrameByFrame_GiveTheMasksOfTheirTracking(bool deva)
    {
        await Task.Yield();
        const int side = 32;
        var architecture = new NeuralNetworkArchitecture<double>(InputType.ThreeDimensional, NeuralNetworkTaskType.Regression,
            NetworkComplexity.Deep, 0, side, side, 3, 0);
        NeuralNetworkBase<double> model = deva
            ? new DEVA<double>(architecture, options: new DEVAOptions { ModelSize = DEVAModelSize.Base })
            : new UniVS<double>(architecture, options: new UniVSOptions { ModelSize = UniVSModelSize.R50 });
        var video = new Tensor<double>(new[] { 3, 3, side, side });
        for (int i = 0; i < video.Length; i++) video[i] = 0.5 + (0.5 * Math.Sin(0.23 * i));
        var mask = new Tensor<double>(new[] { 1, side, side });
        for (int y = 8; y < 24; y++)
            for (int x = 8; x < 24; x++) mask[0, y, x] = 1;
        Tensor<double> Frame(int i) => new(Part(video, i), new[] { 3, side, side });

        var followed = Result(model).PropagateMask(video, mask);
        var tracking = (IVideoSegmentation<double>)model;
        tracking.InitializeTracking(Frame(0), mask);
        Assert.Throws<InvalidOperationException>(() => Result(model).PropagateMask(video, mask));
        for (int i = 1; i < 3; i++)
        {
            // DEVA may add objects it found itself; the marked one keeps its place at the front.
            var expected = Part(tracking.PropagateToFrame(Frame(i)).Masks, 0);
            Assert.Equal(expected.Select(value => value > 0.5 ? 1.0 : 0.0), Part(followed, i));
        }

        tracking.ResetTracking();
        Assert.Throws<NotSupportedException>(() => Result(model).PropagateMask(video, mask, maskFrame: 1));
    }

    [Fact(Timeout = 600000)]
    public async Task WhatAModelCannotDo_IsRefused()
    {
        await Task.Yield();
        var cutie = Result(new Cutie<double>(Architecture(), options: new CutieOptions { NumFeatures = 16, MemorySize = 4 }));
        Assert.Contains("first frame", Assert.Throws<NotSupportedException>(() => cutie.PropagateMask(Video(3), Masks(1), maskFrame: 1)).Message);
        Assert.Throws<ArgumentOutOfRangeException>(() => cutie.PropagateMask(Video(3), Masks(1), maskFrame: 3));
        Assert.Throws<ArgumentException>(() => cutie.PropagateMask(Video(3), new Tensor<double>(new[] { 8, 8 })));

        var other = Result(new FeedForwardNeuralNetwork<double>(new NeuralNetworkArchitecture<double>(inputFeatures: 4, outputSize: 2)));
        Assert.Throws<NotSupportedException>(() => other.PropagateMask(Video(2), Masks(1)));
    }

    [Fact(Timeout = 600000)]
    public async Task RunningTracking_IsNotDiscarded()
    {
        await Task.Yield();
        using var model = Tam();
        var tracking = (IVideoSegmentation<double>)model;
        Tensor<double> Frame(int i) => new(Part(Video(3), i), new[] { 3, Side, Side });
        tracking.InitializeTracking(Frame(0), Masks(1));
        var followed = Result(model).PropagateMask(Video(3), Masks(1));
        // EfficientTAM follows a region with a tracker of its own, so the running tracking goes on.
        var next = tracking.PropagateToFrame(Frame(1)).Masks;
        Assert.Equal(Binary(next), Part(followed, 1));
    }
}
