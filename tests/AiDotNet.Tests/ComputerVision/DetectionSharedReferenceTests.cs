using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using System.Text.Json;
using AiDotNet.ComputerVision;
using AiDotNet.ComputerVision.Detection;
using AiDotNet.ComputerVision.Detection.ObjectDetection;
using AiDotNet.ComputerVision.Detection.ObjectDetection.RCNN;
using AiDotNet.ComputerVision.Detection.ObjectDetection.YOLO;
using AiDotNet.ComputerVision.Weights;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ComputerVision;

/// <summary>
/// What every detector shares: preprocessing options, a frozen backbone, options a model cannot honour, OpenCV's resize and
/// checkpoints that pickle a whole module (tools/reference-data/detection_shared_reference.py).
/// </summary>
public class DetectionSharedReferenceTests
{
    private static ObjectDetectionOptions<double> Small() => new()
    {
        Size = ModelSize.Nano, NumClasses = 2, InputSize = new[] { 64, 64 }
    };

    private static double[] Doubles(JsonElement e) => e.EnumerateArray().Select(v => v.GetDouble()).ToArray();

    private static int[] Ints(JsonElement e) => e.EnumerateArray().Select(v => v.GetInt32()).ToArray();

    private static Tensor<double> Wave(int height, int width, double scale)
    {
        var image = new Tensor<double>(new[] { 1, 3, height, width });
        for (int i = 0; i < image.Length; i++) image[i] = scale * (0.5 + (0.5 * Math.Sin((0.1 * i) + 0.3)));
        return image;
    }

    [Fact]
    public void ResizePixels_MatchesOpenCv()
    {
        foreach (var sample in PublishedDetectionCheckpoints.Data.Value.GetProperty("resized").EnumerateArray())
        {
            int[] from = Ints(sample.GetProperty("from")), to = Ints(sample.GetProperty("to"));
            // Whole pixel values, as an 8-bit image holds them.
            var pixels = Wave(from[0], from[1], 255.0);
            for (int i = 0; i < pixels.Length; i++) pixels[i] = Math.Round(pixels[i]);
            var actual = CvTensorOps<double>.ResizePixels(pixels, to[0], to[1]);
            Assert.Equal(new[] { 1, 3, to[0], to[1] }, actual.Shape.ToArray());
            Assert.Equal(Doubles(sample.GetProperty("pixels")), actual.ToArray());
        }

        // Values an 8-bit image cannot hold are interpolated exactly.
        var fractions = Wave(20, 30, 255.0);
        Assert.Equal(CvTensorOps<double>.ResizeBilinearHalfPixel(fractions, 40, 60).ToArray(),
            CvTensorOps<double>.ResizePixels(fractions, 40, 60).ToArray());
    }

    [Theory]
    [InlineData(ImageResizeMode.Stretch)]
    [InlineData(ImageResizeMode.ShortestEdge)]
    public void PreprocessingOptions_ShapeTheNetworkInput(ImageResizeMode mode)
    {
        var options = Small();
        options.InputSize = new[] { 64, 96 };
        options.ResizeMode = mode;
        options.PaddingValue = 51.0;
        options.ImageMean = new[] { 0.1, 0.2, 0.3 };
        options.ImageStd = new[] { 0.5, 0.25, 2.0 };
        using var model = new FasterRCNN<double>(options);
        var image = new Tensor<double>(new[] { 1, 3, 40, 90 });
        for (int i = 0; i < image.Length; i++) image[i] = 255.0;

        var preprocess = typeof(ObjectDetectorBase<double>).GetMethod("Preprocess", BindingFlags.Instance | BindingFlags.NonPublic, null,
            new[] { typeof(Tensor<double>) }, null) ?? throw new MissingMethodException("Preprocess");
        var input = (Tensor<double>)(preprocess.Invoke(model, new object[] { image }) ?? throw new InvalidOperationException("No input."));

        // 40x90 at the scale 96/90 is 42x96, padded at the bottom to the next multiple of 32.
        Assert.Equal(new[] { 1, 3, 64, 96 }, input.Shape.ToArray());
        for (int c = 0; c < 3; c++)
        {
            double border = (0.2 - options.ImageMean[c]) / options.ImageStd[c], inside = (1.0 - options.ImageMean[c]) / options.ImageStd[c];
            Assert.Equal(inside, input[0, c, 0, 48], 9);
            Assert.Equal(inside, input[0, c, 32, 48], 9);
            Assert.Equal(mode == ImageResizeMode.ShortestEdge ? border : inside, input[0, c, 63, 48], 9);
        }
    }

    [Fact]
    public void OptionsAModelCannotHonour_Throw()
    {
        var image = Wave(64, 64, 255.0);
        var several = Small();
        several.UseMultiScale = true;
        using var multiScale = new YOLOv8<double>(several);
        Assert.Throws<NotSupportedException>(() => multiScale.Detect(image));

        var edge = Small();
        edge.ResizeMode = ImageResizeMode.ShortestEdge;
        using var shortestEdge = new YOLOv8<double>(edge);
        Assert.Throws<NotSupportedException>(() => shortestEdge.Detect(image));

        var foreign = Small();
        foreign.Backbone = BackboneType.ResNet50;
        Assert.Throws<ArgumentException>(() => new YOLOv8<double>(foreign));
        Assert.Throws<ArgumentException>(() => new YOLOv9<double>(foreign));
        Assert.Throws<ArgumentException>(() => new YOLOv10<double>(foreign));
        Assert.Throws<ArgumentException>(() => new YOLOv11<double>(foreign));

        var zero = Small();
        zero.ImageStd = new[] { 1.0, 0.0, 1.0 };
        using var std = new YOLOv8<double>(zero);
        Assert.Throws<ArgumentException>(() => std.Detect(image));
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void FreezeBackbone_KeepsTheBackboneWhileTheHeadTrains(bool freeze)
    {
        var options = Small();
        options.FreezeBackbone = freeze;
        using var model = new YOLOv8<double>(options);
        var input = Wave(64, 64, 1.0);
        model.Predict(input); // resolves every lazily shaped layer
        var backbone = (AiDotNet.Models.Parameters.IParameterChunkSource<double>)(typeof(ObjectDetectorBase<double>)
            .GetProperty("Backbone", BindingFlags.Instance | BindingFlags.NonPublic)?.GetValue(model)
            ?? throw new InvalidOperationException("The detector has no backbone."));
        double[] State() => backbone.GetParameterStateChunks().SelectMany(c => c.Tensor.ToArray()).ToArray();
        var before = State();
        var all = model.GetParameters().ToArray();

        model.TrainDetections(input, new DetectionTrainingBatch<double>(new[]
        {
            new[] { new DetectionTrainingTarget<double>(1, 0.5, 0.5, 0.5, 0.5) }
        }));

        Assert.Equal(freeze, before.SequenceEqual(State()));
        Assert.False(all.SequenceEqual(model.GetParameters().ToArray()));
    }

    [Fact]
    public void SgdVelocity_SurvivesTheArenaOfTheStepThatMadeIt()
    {
        var parameter = new Tensor<double>(new[] { 64 });
        var gradient = new Tensor<double>(new[] { 64 });
        gradient.Fill(1.0);
        var optimizer = new ReferenceSgdOptimizer<double>(null, learningRate: 1.0, momentum: 0.9, weightDecay: 0.0);
        void Step() => optimizer.Step(new TapeStepContext<double>(new[] { parameter },
            new Dictionary<Tensor<double>, Tensor<double>> { [parameter] = gradient }, 0.0));

        using (var arena = TensorArena.Create())
        {
            Step();
            arena.Reset();
            // The next step's own tensors take the buffers the first step gave back.
            for (int i = 0; i < 8; i++) AiDotNetEngine.Current.TensorMultiplyScalar(gradient, 1000.0);
            Step();
        }

        // Velocities 1 and 0.9 + 1.
        Assert.All(parameter.ToArray(), value => Assert.Equal(-2.9, value, 12));
    }

    [Fact]
    public void WeightLoader_ReadsAPickledModule()
    {
        var tensors = new WeightLoader().LoadWeights(PublishedDetectionCheckpoints.DataFile("pickled_module.pt"));

        // {"model": None, "ema": module}: the names state_dict() gives, under the entry's key.
        Assert.Equal(new[] { 3, 2, 1, 1 }, tensors["ema.model.0.weight"].Shape.ToArray());
        // The generator's values: 0.25 * index + the length of the state-dict name.
        Assert.Equal(new[] { 14f, 14.25f, 14.5f, 14.75f, 15f, 15.25f }, tensors["ema.model.0.weight"].ToArray());
        Assert.Equal(new[] { 20f, 20.25f, 20.5f }, tensors["ema.model.1.running_mean"].ToArray());
        Assert.Contains("ema.model.1.weight", tensors.Keys);
        Assert.Contains("ema.model.1.bias", tensors.Keys);
        Assert.Contains("ema.model.1.running_var", tensors.Keys);
    }
}
