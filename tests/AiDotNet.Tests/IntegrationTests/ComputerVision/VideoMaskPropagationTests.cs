using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.ComputerVision.Segmentation;
using AiDotNet.ComputerVision.Segmentation.Foundation;
using AiDotNet.ComputerVision.Segmentation.Medical;
using AiDotNet.ComputerVision.Segmentation.Video;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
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

    private static EfficientTAM<double> Tam(int seed = 2) => new(Architecture(), options: new EfficientTAMOptions
    {
        ModelSize = EfficientTAMModelSize.Tiny, ImageSize = 32, VitEmbeddingDimension = 16, VitDepth = 2, VitHeadCount = 2, VitWindowSize = 2,
        VitGlobalAttentionBlockIndexes = new[] { 1 }, ModelDimension = 32, MemoryDimension = 16, DecoderHeadCount = 2, MaskDecoderMlpDimension = 32,
        MemoryAttentionLayerCount = 1, MemoryAttentionFeedForwardDimension = 32, MemoryFuserDimension = 32, MemoryBankSize = 3, Seed = seed,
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

    private sealed class CountedFrames(Tensor<double>[] frames) : IReadOnlyList<Tensor<double>>
    {
        internal int[] Reads { get; } = new int[frames.Length];
        public int Count => frames.Length;
        public Tensor<double> this[int index]
        {
            get
            {
                Reads[index]++;
                return frames[index];
            }
        }

        public IEnumerator<Tensor<double>> GetEnumerator() => Enumerable.Range(0, Count).Select(i => this[i]).GetEnumerator();
        System.Collections.IEnumerator System.Collections.IEnumerable.GetEnumerator() => GetEnumerator();
    }

    [Theory(Timeout = 600000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Sam2Regions_ShareFrameEncodingAndKeepSeparateMemory(bool freshReverse)
    {
        await Task.Yield();
        using var model = Assert.IsType<SAM2<double>>(Create("SAM2"));
        var runtime = model.Runtime;
        var video = Video(4);
        var frames = Enumerable.Range(0, 4).Select(i => new Tensor<double>(
            Part(video, i), new[] { 1, 3, Side, Side })).ToArray();
        var counted = new CountedFrames(frames);
        var masks = Masks(2);
        runtime.Network.Training = false;
        var together = runtime.Follow(counted, masks, maskFrame: 2, freshReverse: freshReverse);
        Assert.Equal(new[] { 1, 1, 1, 1 }, counted.Reads);

        // Compare the probabilities with the independent single-object tracker in both directions.
        for (int i = 0; i < 2; i++)
        {
            var region = new Tensor<double>(Part(masks, i), new[] { Side, Side });
            var prompts = new Dictionary<int, Sam2Prompt<double>> { [2] = runtime.MaskPrompt(region, Side, Side) };
            var separate = runtime.Track(frames, prompts, freshReverse);
            for (int t = 0; t < frames.Length; t++)
                Assert.Equal(t == 2 ? Part(masks, i) : runtime.VideoProbabilities(separate[t], Side, Side).ToArray(),
                    Part(together[t], i));
        }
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
        using var model = Create(name);
        var result = Result(model);
        var runtime = result.Model switch
        {
            EfficientTAM<double> tam => tam.Runtime,
            SAM2<double> sam => sam.Runtime,
            SAM21<double> sam => sam.Runtime,
            MedSAM2<double> medical => medical.Runtime,
            _ => throw new InvalidOperationException(name)
        };
        var video = Video(4, channels);
        runtime.Network.Training = true;
        var masks = result.PropagateMask(video, Masks(1), maskFrame: 2);
        Assert.True(runtime.Network.Training);
        // A bad frame fails during encoding, after Follow has disabled stochastic depth.
        var invalid = new Tensor<double>(new[] { 1, 2, Side, Side });
        Assert.Throws<ArgumentException>(() => runtime.Follow(new[] { invalid }, Masks(1), 0));
        Assert.True(runtime.Network.Training);
        runtime.Network.Training = false;
        Assert.Equal(new[] { 4, 1, Side, Side }, masks.Shape.ToArray());
        Assert.Equal(Binary(Masks(1)), Part(masks, 2));
        // A uniform reference would let a missing or constant backward pass go unnoticed.
        for (int i = 0; i < 2; i++)
        {
            var earlier = Part(masks, i);
            Assert.Contains(1.0, earlier);
            Assert.Contains(0.0, earlier);
        }

        // After the mask's frame it equals a video that starts there.
        var rest = new Tensor<double>(video.ToArray().Skip(2 * size).ToArray(), new[] { 2, channels, Side, Side });
        Assert.Equal(Part(result.PropagateMask(rest, Masks(1)), 1), Part(masks, 3));

        if (model is MedSAM2<double>)
        {
            // MedSAM2 restarts with only the prompt, so a reversed video gives its backward pass.
            var back = new Tensor<double>(Enumerable.Range(0, 3).SelectMany(i => Part(video, 2 - i)).ToArray(),
                new[] { 3, channels, Side, Side });
            var reversed = result.PropagateMask(back, Masks(1));
            Assert.Equal(Part(reversed, 1), Part(masks, 1));
            Assert.Equal(Part(reversed, 2), Part(masks, 0));
        }
        else
        {
            CheckBackwardFrames(runtime.Network, video, masks);
        }
    }

    private static void CheckBackwardFrames(Sam2Network<double> network, Tensor<double> video, Tensor<double> masks)
    {
        using var noGrad = new NoGradScope<double>();
        var engine = AiDotNetEngine.Current;
        int size = network.Configuration.ImageSize;
        var tracker = new Sam2VideoTracker<double>(engine, network) { Frames = 4 };
        var region = new Tensor<double>(Binary(Masks(1)), new[] { 1, 1, Side, Side });
        if (size != Side) region = SpatialResampling.ResizeAntialias(engine, region, size, size);
        var prompt = new Sam2Prompt<double>(null, null, new Tensor<double>(
            region.ToArray().Select(v => v >= 0.5 ? 1.0 : 0.0).ToArray(), new[] { 1, 1, size, size }));

        Sam2FrameOutput<double> Step(int frame, bool reverse)
        {
            var image = new Tensor<double>(Part(video, frame), new[] { 1, 3, Side, Side });
            if (size != Side) image = SpatialResampling.ResizeBicubicAntialias(engine, image, size, size);
            var features = network.EncodeFeatures(network.Normalize(image));
            return tracker.TrackFrame(frame, frame == 2, features, frame == 2 ? prompt : null, reverse);
        }

        // These models retain the forward memory when they turn around at the prompt.
        Step(2, reverse: false);
        Step(3, reverse: false);
        for (int frame = 1; frame >= 0; frame--)
        {
            var output = Step(frame, reverse: true);
            var logits = Sam2Runtime<double>.FillHoles(output.LowRes, Sam2Runtime<double>.FillHoleArea);
            var expected = engine.Sigmoid(SpatialResampling.Resize(engine, logits, Side, Side));
            Assert.Equal(Binary(expected), Part(masks, frame));
        }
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

        model.SetTrainingMode(true);
        var followed = Result(model).PropagateMask(video, mask);
        Assert.True(model.IsTrainingMode);
        // Match PropagateMask's inference mode during the independent tracking pass.
        model.SetTrainingMode(false);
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

    [Theory(Timeout = 600000)]
    [InlineData(32, 32)]
    [InlineData(32, 34)]
    public async Task Cutie_DecodesAtVideoSizeEvenWhenTheArchitectureDiffers(int height, int width)
    {
        await Task.Yield();
        using var model = Create("Cutie"); // Configured for 64 by 64.
        var video = new Tensor<double>(new[] { 2, 3, height, width });
        for (int i = 0; i < video.Length; i++) video[i] = 0.5 + 0.5 * Math.Sin(0.23 * i);
        var region = new Tensor<double>(new[] { height, width });
        for (int y = 8; y < 24; y++)
            for (int x = 16; x < width; x++) region[y, x] = 1.0;

        var masks = Result(model).PropagateMask(video, region);
        Assert.Equal(new[] { 2, height, width }, masks.Shape.ToArray());
        Assert.Equal(region.ToArray(), Part(masks, 0));
        Assert.All(Part(masks, 1), value => Assert.True(value is 0.0 or 1.0));
    }

    [Fact]
    public void CutieUsesVideoDimensionsWhenTheyDifferFromTheArchitecture()
    {
        using var model = new Cutie<double>(Architecture(), options: new CutieOptions { NumFeatures = 16, MemorySize = 4 });
        var video = new Tensor<double>(new[] { 2, 3, 32, 34 });
        var mask = new Tensor<double>(new[] { 32, 34 });
        mask[12, 30] = 1;
        var masks = ((IVideoMaskPropagation<double>)model).PropagateMask(video, mask, 0);
        Assert.Equal(new[] { 2, 32, 34 }, masks.Shape.ToArray());
        Assert.Equal(mask.ToArray(), masks.ToArray().Take(mask.Length).ToArray());
    }

    [Fact(Timeout = 600000)]
    public async Task XMem_CropsPaddingToTheOriginalFrameWidth()
    {
        await Task.Yield();
        const int height = 32, width = 34;
        var architecture = new NeuralNetworkArchitecture<double>(inputType: InputType.ThreeDimensional,
            taskType: NeuralNetworkTaskType.BinaryClassification, inputHeight: height, inputWidth: width, inputDepth: 3, outputSize: 1);
        using var model = new XMem<double>(architecture, new XMemOptions { NumFeatures = 16 });
        var video = new Tensor<double>(new[] { 2, 3, height, width });
        for (int i = 0; i < video.Length; i++) video[i] = 0.5 + 0.5 * Math.Sin(0.23 * i);
        var mask = new Tensor<double>(new[] { 1, height, width });
        for (int y = 8; y < 24; y++)
            for (int x = 16; x < width; x++) mask[0, y, x] = 1.0;

        var result = Result(model).PropagateMask(video, mask);
        Assert.Equal(new[] { 2, 1, height, width }, result.Shape.ToArray());
        Assert.Equal(mask.ToArray(), Part(result, 0));
        Assert.All(Part(result, 1), value => Assert.True(value is 0.0 or 1.0));
    }

    [Theory(Timeout = 120000)]
    [InlineData(true)]
    [InlineData(false)]
    public async Task ImageOnlyOnnxAdapters_RefuseMaskPropagation(bool cutie)
    {
        await Task.Yield();
        const string file = "segmentation_onnx_image.onnx";
        string path = Path.Combine("ComputerVision", "ReferenceData", file);
        string? onnx = null;
        for (var directory = new DirectoryInfo(AppContext.BaseDirectory); directory is not null; directory = directory.Parent)
        {
            var candidate = Path.Combine(directory.FullName, path);
            if (!File.Exists(candidate)) candidate = Path.Combine(directory.FullName, "tests", "AiDotNet.Tests", path);
            if (!File.Exists(candidate)) continue;
            onnx = candidate;
            break;
        }
        if (onnx is null) throw new FileNotFoundException(file);
        var architecture = new NeuralNetworkArchitecture<double>(inputType: InputType.ThreeDimensional,
            taskType: NeuralNetworkTaskType.BinaryClassification, inputHeight: 8, inputWidth: 10, inputDepth: 1, outputSize: 1);
        using var result = Result(cutie ? new Cutie<double>(architecture, onnx) : new XMem<double>(architecture, onnx));
        var video = new Tensor<double>(new[] { 2, 1, 8, 10 });
        var mask = new Tensor<double>(new[] { 8, 10 });
        mask[2, 3] = 1.0;
        Assert.Contains("ONNX", Assert.Throws<NotSupportedException>(() => result.PropagateMask(video, mask)).Message);
    }

    [Fact(Timeout = 120000)]
    public async Task XMem_TrimsStridePaddingOnBothAxesWithoutChangingThePrompt()
    {
        await Task.Yield();
        const int height = 33, width = 47;
        var architecture = new NeuralNetworkArchitecture<double>(inputType: InputType.ThreeDimensional,
            taskType: NeuralNetworkTaskType.BinaryClassification, inputHeight: height, inputWidth: width, inputDepth: 3, outputSize: 1);
        using var result = Result(new XMem<double>(architecture, new XMemOptions { NumFeatures = 16 }));
        var video = new Tensor<double>(new[] { 2, 3, height, width });
        var mask = new Tensor<double>(new[] { height, width });
        mask[height - 1, width - 1] = 1.0;
        var followed = result.PropagateMask(video, mask);
        Assert.Equal(new[] { 2, height, width }, followed.Shape.ToArray());
        Assert.Equal(mask.ToArray(), Part(followed, 0));
    }

    // The soft masks of a video, one frame at a time in memory.
    private static List<Tensor<double>> Track(NeuralNetworkBase<double> model, Tensor<double> video, Tensor<double> mask)
    {
        int channels = video.Shape[1], height = video.Shape[2], width = video.Shape[3];
        var frames = Enumerable.Range(0, video.Shape[0])
            .Select(i => new Tensor<double>(Part(video, i), new[] { channels, height, width })).ToList();
        return model switch
        {
            Cutie<double> cutie => cutie.TrackObject(frames, mask),
            XMem<double> xmem => xmem.TrackObjectLongTerm(frames, mask),
            _ => throw new ArgumentOutOfRangeException(nameof(model)),
        };
    }

    // Zeros around each picture [items, channels, height, width] or [items, height, width].
    private static Tensor<double> Surround(Tensor<double> pictures, int top, int left, int height, int width)
    {
        int rank = pictures.Rank, h = pictures.Shape[rank - 2], w = pictures.Shape[rank - 1], count = pictures.Length / (h * w);
        var shape = pictures.Shape.ToArray();
        shape[rank - 2] = height;
        shape[rank - 1] = width;
        var values = pictures.ToArray();
        var result = new double[count * height * width];
        for (int i = 0; i < count; i++)
            for (int y = 0; y < h; y++)
                Array.Copy(values, ((i * h) + y) * w, result, (((i * height) + top + y) * width) + left, w);
        return new Tensor<double>(result, shape);
    }

    [Theory(Timeout = 600000)]
    [InlineData("Cutie")]
    [InlineData("XMem")]
    public async Task AVideoOfAnotherSize_IsPaddedToSixteenOnBothSidesAndCroppedBack(string name)
    {
        await Task.Yield();
        // The models are built for 64 x 64. The official code pads 40 x 35 to 48 x 48: 4 and 4 rows, 6 and 7 columns.
        const int height = 40, width = 35;
        var video = new Tensor<double>(new[] { 2, 3, height, width });
        for (int i = 0; i < video.Length; i++) video[i] = 0.5 + (0.5 * Math.Sin(0.23 * i));
        var mask = new Tensor<double>(new[] { 1, height, width });
        for (int y = 8; y < 24; y++)
            for (int x = 16; x < width; x++) mask[0, y, x] = 1.0;

        var model = (NeuralNetworkBase<double>)Create(name);
        var masks = Result(model).PropagateMask(video, mask);
        Assert.Equal(new[] { 2, 1, height, width }, masks.Shape.ToArray());
        Assert.Equal(mask.ToArray(), Part(masks, 0));

        model.SetTrainingMode(false);
        var soft = Track(model, video, mask)[1];
        var padded = Track(model, Surround(video, 4, 6, 48, 48), Surround(mask, 4, 6, 48, 48))[1];
        Assert.Equal(new[] { 1, height, width }, soft.Shape.ToArray());
        Assert.True(soft.ToArray().Distinct().Count() > 1);
        for (int y = 0; y < height; y++)
            for (int x = 0; x < width; x++) Assert.Equal(padded[0, y + 4, x + 6], soft[0, y, x], 12);

        var frame = new Tensor<double>(Part(video, 0), new[] { 1, 3, height, width });
        Assert.Equal(new[] { 1, 1, height, width }, model.Predict(frame).Shape.ToArray());
    }

    // DEVA's coarsest features are 16 times smaller than the frame, those of UniVS 32 times. A mask that is resized instead
    // of padded doesn't line up with the frame.
    [Theory(Timeout = 600000)]
    [InlineData(true, 48, 48, 4, 6)]
    [InlineData(false, 64, 64, 12, 14)]
    public async Task ModelsThatTrackFrameByFrame_DoNotShiftTheMaskOfAnotherSize(bool deva, int paddedHeight, int paddedWidth, int top, int left)
    {
        await Task.Yield();
        const int height = 40, width = 35;
        var architecture = new NeuralNetworkArchitecture<double>(InputType.ThreeDimensional, NeuralNetworkTaskType.Regression,
            NetworkComplexity.Deep, 0, 32, 32, 3, 0);
        // Without merging, DEVA doesn't add objects that it found itself.
        using NeuralNetworkBase<double> model = deva
            ? new DEVA<double>(architecture, options: new DEVAOptions { ModelSize = DEVAModelSize.Base, MergeEvery = 0 })
            : new UniVS<double>(architecture, options: new UniVSOptions { ModelSize = UniVSModelSize.R50 });
        model.SetTrainingMode(false);
        if (!deva)
        {
            // Untrained, UniVS gives logits so large that every mask value rounds to 1. Smaller weights keep them apart.
            var weights = model.GetParameters();
            for (int i = 0; i < weights.Length; i++) weights[i] *= 0.3;
            model.SetParameters(weights);
        }

        var video = new Tensor<double>(new[] { 2, 3, height, width });
        for (int i = 0; i < video.Length; i++) video[i] = 0.5 + (0.5 * Math.Sin(0.23 * i));
        var mask = new Tensor<double>(new[] { 1, height, width });
        for (int y = 8; y < 24; y++)
            for (int x = 16; x < width; x++) mask[0, y, x] = 1.0;

        // One frame only: later ones also depend on the masks fed back to the memory, which end at the frame's border.
        Tensor<double> Follow(Tensor<double> frames, Tensor<double> region)
        {
            Tensor<double> Frame(int i) => new(Part(frames, i), new[] { 3, frames.Shape[2], frames.Shape[3] });
            var tracking = (IVideoSegmentation<double>)model;
            tracking.InitializeTracking(Frame(0), region);
            var followed = tracking.PropagateToFrame(Frame(1)).Masks;
            tracking.ResetTracking();
            return followed;
        }

        var actual = Follow(video, mask);
        var expected = Follow(Surround(video, top, left, paddedHeight, paddedWidth), Surround(mask, top, left, paddedHeight, paddedWidth));
        Assert.Equal(new[] { 1, height, width }, actual.Shape.ToArray());
        Assert.Equal(new[] { 1, paddedHeight, paddedWidth }, expected.Shape.ToArray());
        Assert.True(actual.ToArray().Distinct().Count() > 1);
        for (int y = 0; y < height; y++)
            for (int x = 0; x < width; x++) Assert.Equal(expected[0, y + top, x + left], actual[0, y, x], 12);
    }

    [Theory(Timeout = 600000)]
    [InlineData("Cutie")]
    [InlineData("XMem")]
    public async Task AFailedPropagation_RestoresTheTrainingMode(string name)
    {
        await Task.Yield();
        var model = (NeuralNetworkBase<double>)Create(name);
        var result = Result(model);
        result.PropagateMask(Video(2), Masks(1));
        model.SetTrainingMode(true);
        Assert.ThrowsAny<Exception>(() => result.PropagateMask(Video(2, channels: 5), Masks(1)));
        Assert.True(model.IsTrainingMode);
    }

    [Theory(Timeout = 600000)]
    [InlineData(0, 8)]
    [InlineData(2, 2)]
    public async Task RunningTracking_IsNotDiscarded(int maskFrame, int seed)
    {
        await Task.Yield();
        using var model = Tam(seed);
        using var control = Tam(seed);
        model.SetTrainingMode(false);
        control.SetTrainingMode(false);
        var tracking = (IVideoSegmentation<double>)model;
        var uninterrupted = (IVideoSegmentation<double>)control;
        var video = Video(4);
        Tensor<double> Frame(int i) => new(Part(video, i), new[] { 3, Side, Side });
        tracking.InitializeTracking(Frame(0), Masks(1));
        uninterrupted.InitializeTracking(Frame(0), Masks(1));
        Assert.Equal(uninterrupted.PropagateToFrame(Frame(1)).Masks.ToArray(), tracking.PropagateToFrame(Frame(1)).Masks.ToArray());

        var otherRegion = new Tensor<double>(Part(Masks(2), 1), new[] { 1, Side, Side });
        Result(model).PropagateMask(video, otherRegion, maskFrame);
        for (int frame = 2; frame < 4; frame++)
        {
            var expected = uninterrupted.PropagateToFrame(Frame(frame));
            var actual = tracking.PropagateToFrame(Frame(frame));
            Assert.Equal(expected.FrameIndex, actual.FrameIndex);
            Assert.Equal(expected.Masks.Shape.ToArray(), actual.Masks.Shape.ToArray());
            Assert.Equal(expected.Masks.ToArray(), actual.Masks.ToArray());
        }
    }
}
