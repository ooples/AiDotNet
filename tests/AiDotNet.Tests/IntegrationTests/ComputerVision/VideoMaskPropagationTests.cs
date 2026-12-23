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

    private static NeuralNetworkArchitecture<double> Architecture() => new(inputType: InputType.ThreeDimensional,
        taskType: NeuralNetworkTaskType.BinaryClassification, inputHeight: Side, inputWidth: Side, inputDepth: 3, outputSize: 1);

    private static EfficientTAM<double> Tam() => new(Architecture(), options: new EfficientTAMOptions
    {
        ModelSize = EfficientTAMModelSize.Tiny, ImageSize = 32, VitEmbeddingDimension = 16, VitDepth = 2, VitHeadCount = 2, VitWindowSize = 2,
        VitGlobalAttentionBlockIndexes = new[] { 1 }, ModelDimension = 32, MemoryDimension = 16, DecoderHeadCount = 2, MaskDecoderMlpDimension = 32,
        MemoryAttentionLayerCount = 1, MemoryAttentionFeedForwardDimension = 32, MemoryFuserDimension = 32, MemoryBankSize = 3, Seed = 5,
        MemoryCrossAttention = MemoryCrossAttention.PooledScores,
    });

    private static AiModelResult<double, Tensor<double>, Tensor<double>> Result(IFullModel<double, Tensor<double>, Tensor<double>> model) =>
        new() { Model = model };

    private static Tensor<double> Video(int frames)
    {
        var video = new Tensor<double>(new[] { frames, 3, Side, Side });
        for (int i = 0; i < video.Length; i++) video[i] = 0.5 + (0.5 * Math.Sin((0.23 * i) + (i / (3 * Side * Side))));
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
    public async Task SeveralRegions_GiveOneMaskPerFrameAndObject(string name)
    {
        await Task.Yield();
        IFullModel<double, Tensor<double>, Tensor<double>> model = name switch
        {
            "Cutie" => new Cutie<double>(Architecture(), options: new CutieOptions { NumFeatures = 16, MemorySize = 4 }),
            "XMem" => new XMem<double>(Architecture(), new XMemOptions { NumFeatures = 16 }),
            _ => Tam(),
        };
        var result = Result(model);
        var masks = result.PropagateMask(Video(3), Masks(2));
        Assert.Equal(new[] { 3, 2, Side, Side }, masks.Shape.ToArray());
        Assert.All(masks.ToArray(), value => Assert.True(value is 0.0 or 1.0));
        Assert.Equal(Binary(Masks(2)), Part(masks, 0));

        // A call leaves no state behind.
        Assert.Equal(masks.ToArray(), result.PropagateMask(Video(3), Masks(2)).ToArray());

        var one = result.PropagateMask(Video(3), new Tensor<double>(Masks(1).ToArray(), new[] { Side, Side }));
        Assert.Equal(new[] { 3, Side, Side }, one.Shape.ToArray());
    }

    [Fact(Timeout = 600000)]
    public async Task AMaskInALaterFrame_IsFollowedInBothDirections()
    {
        await Task.Yield();
        using var model = Tam();
        var masks = Result(model).PropagateMask(Video(4), Masks(1), maskFrame: 2);
        Assert.Equal(new[] { 4, 1, Side, Side }, masks.Shape.ToArray());
        Assert.Equal(Binary(Masks(1)), Part(masks, 2));

        // After the mask's frame it equals a video that starts there.
        var video = Video(4);
        var rest = new Tensor<double>(video.ToArray().Skip(2 * 3 * Side * Side).ToArray(), new[] { 2, 3, Side, Side });
        Assert.Equal(Part(Result(model).PropagateMask(rest, Masks(1)), 1), Part(masks, 3));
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
