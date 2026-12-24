using System;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Text.Json;
using AiDotNet.ComputerVision;
using AiDotNet.ComputerVision.Detection;
using AiDotNet.ComputerVision.Detection.ObjectDetection;
using AiDotNet.ComputerVision.Detection.ObjectDetection.RCNN;
using AiDotNet.ComputerVision.Detection.ObjectDetection.YOLO;
using AiDotNet.ComputerVision.Segmentation.InstanceSegmentation;
using AiDotNet.ComputerVision.Weights;
using AiDotNet.Models.Options;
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

    [Fact]
    public void DetectorOptionCopies_PreserveUnsetValuesAndRejectNullSources()
    {
        Assert.Equal("other", Assert.Throws<ArgumentNullException>(() => new DetrOptions(null!)).ParamName);
        Assert.Equal("other", Assert.Throws<ArgumentNullException>(() => new RcnnOptions(null!)).ParamName);
        var detr = new DetrOptions();
        var rcnn = new RcnnOptions();
        Assert.Equivalent(detr, new DetrOptions(detr), strict: true);
        Assert.Equivalent(rcnn, new RcnnOptions(rcnn), strict: true);
    }

    [Fact]
    public void DetrOptionCopy_PreservesEveryOverrideIncludingZeroAndFalse()
    {
        var original = new DetrOptions
        {
            Seed = 17, HiddenDimension = 48, AttentionHeads = 4, EncoderLayers = 0, DecoderLayers = 2,
            FeedForwardDimension = 96, Queries = 7, Dropout = 0.25, PreNorm = true,
            LearnedPositionEmbedding = true, AuxiliaryLosses = false, BackboneLearningRate = 0, MaxGradientNorm = 1
        };
        var copy = new DetrOptions(original);
        copy.Validate();
        Assert.Equivalent(original, copy, strict: true);
    }

    [Fact]
    public void RcnnOptionCopy_PreservesEveryOverrideAndOwnsItsAnchorArrays()
    {
        var original = new RcnnOptions
        {
            Seed = 23, Preset = RcnnPreset.MMDetection, TrainingProposals = 512, InferenceProposals = 256,
            ProposalNmsThreshold = 0.6, AnchorSizes = new[] { 16.0, 32, 64, 128, 256 },
            AnchorAspectRatios = new[] { 0.25, 1, 4 }, SmoothL1Beta = 0.25, ProposalSmoothL1Beta = 0,
            RoiSamplingRatio = 1, AlignedRoiPooling = false, DownsampleInFirstConvolution = true, BgrInput = true,
            TrainBackboneNormWeights = false, IgnoreAnchorsOutsideImage = true
        };
        var copy = new RcnnOptions(original);
        Assert.Equivalent(original, copy, strict: true);
        Assert.Equal(original.AnchorSizes, copy.AnchorSizes);
        Assert.Equal(original.AnchorAspectRatios, copy.AnchorAspectRatios);
        copy.AnchorSizes![0] = 8;
        copy.AnchorAspectRatios![0] = 0.5;
        Assert.Equal(16.0, original.AnchorSizes[0]);
        Assert.Equal(0.25, original.AnchorAspectRatios[0]);
    }

    [Fact]
    public void FamilySeed_OverridesOnlyInitializationAndFallsBackToParentWhenCleared()
    {
        var options = new ObjectDetectionOptions<double> { Seed = 13, Detr = new DetrOptions { Seed = 0 } };
        Assert.Equal(0, options.InitializationSeed);
        options.Detr.Seed = null;
        Assert.Equal(13, options.InitializationSeed);
        options.Detr = null;

        var rcnn = new RcnnOptions { Seed = 5 };
        options.Rcnn = rcnn;
        var mask = new AiDotNet.ComputerVision.Segmentation.InstanceSegmentation.InstanceSegmentationOptions<double>
        {
            RandomSeed = 29, Rcnn = rcnn
        };
        Assert.Equal(5, options.InitializationSeed);
        Assert.Equal(5, mask.InitializationSeed);
        Assert.Equal(13, options.Seed);
        Assert.Equal(29, mask.RandomSeed);
        rcnn.Seed = null;
        Assert.Equal(13, options.InitializationSeed);
        Assert.Equal(29, mask.InitializationSeed);
        options.Seed = mask.RandomSeed = null;
        Assert.Null(options.InitializationSeed);
        Assert.Null(mask.InitializationSeed);
    }

    [Fact]
    public void DetectorConstruction_RejectsConflictingFamilySettings()
    {
        var options = Small();
        options.Detr = new DetrOptions { Seed = 3 };
        options.Rcnn = new RcnnOptions { Seed = 7 };
        Assert.Throws<NotSupportedException>(() => new FasterRCNN<double>(options));
        Assert.Throws<NotSupportedException>(() => new AiDotNet.ComputerVision.Detection.ObjectDetection.DETR.DETR<double>(options));
        Assert.Throws<NotSupportedException>(() => new YOLOv8<double>(options));
    }

    private static double[] Doubles(JsonElement e) => e.EnumerateArray().Select(v => v.GetDouble()).ToArray();

    private static int[] Ints(JsonElement e) => e.EnumerateArray().Select(v => v.GetInt32()).ToArray();

    private static Tensor<double> Wave(int height, int width, double scale)
    {
        var image = new Tensor<double>(new[] { 1, 3, height, width });
        for (int i = 0; i < image.Length; i++) image[i] = scale * (0.5 + (0.5 * Math.Sin((0.1 * i) + 0.3)));
        return image;
    }

    [Fact]
    public void Stretch_PreservesTheSelectedInterpolation()
    {
        var image = Wave(37, 43, 255.0);
        for (int i = 0; i < image.Length; i++) image[i] = Math.Round(image[i]);
        double[] Resize(PixelInterpolation mode)
            => DetectionImageTransform.Create(ImageResizeMode.Stretch, 37, 43, 32, 32, mode).Resize(image).ToArray();

        Assert.Equal(CvTensorOps<double>.ResizeBilinearHalfPixel(image, 32, 32).ToArray(), Resize(PixelInterpolation.Exact));
        Assert.Equal(CvTensorOps<double>.ResizePixels(image, 32, 32).ToArray(), Resize(PixelInterpolation.OpenCv));
        var pillow = CvTensorOps<double>.ResizePillow(image, 32, 32).ToArray();
        Assert.Equal(pillow, Resize(PixelInterpolation.Pillow));
        Assert.Equal(pillow, Resize(PixelInterpolation.PillowUnpadded));
    }

    [Fact]
    public void InstanceInputSize_RecognizesBothInPlaceEditsAndExplicitDefaults()
    {
        var options = new InstanceSegmentationOptions<double>();
        Assert.False(options.HasInputSize);
        options.InputSize[0] = 320;
        Assert.True(options.HasInputSize);
        options.InputSize = new[] { 640, 640 };
        Assert.True(options.HasInputSize);
    }

    [Fact]
    public void CheckpointCache_DistinguishesPathsAndQueriesAndKeepsTheFileType()
    {
        const string path = "https://weights.example/a_b.pth";
        string name = DetectorCheckpoint.CacheName(path);
        Assert.Equal(name, DetectorCheckpoint.CacheName(path));
        Assert.NotEqual(name, DetectorCheckpoint.CacheName("https://weights.example/a/b.pth"));
        string versioned = DetectorCheckpoint.CacheName(path + "?version=2");
        Assert.NotEqual(name, versioned);
        Assert.EndsWith(".pth", versioned);
        Assert.True(DetectorCheckpoint.CacheName(path + "?" + new string('x', 4096)).Length < 100);
    }

    private static string WritePickle(string base64)
    {
        string path = Path.Combine(Path.GetTempPath(), Guid.NewGuid().ToString("N") + ".pkl");
        File.WriteAllBytes(path, Convert.FromBase64String(base64));
        return path;
    }

    [Fact]
    public void NumpyPickle_ProtocolTwoLoadsLatin1PayloadsAndSharedDictionaries()
    {
        // d = {"w": np.array([1.25, -2.5], dtype="<f4")}
        // pickle.dumps({"left": d, "right": d}, protocol=2)
        string path = WritePickle(
            "gAJ9cQAoWAQAAABsZWZ0cQF9cQJYAQAAAHdxA2NudW1weS5fY29yZS5tdWx0aWFycmF5Cl9yZWNvbnN0cnVjdApxBGNudW1weQpu" +
            "ZGFycmF5CnEFSwCFcQZjX2NvZGVjcwplbmNvZGUKcQdYAQAAAGJxCFgGAAAAbGF0aW4xcQmGcQpScQuHcQxScQ0oSwFLAoVxDmNudW1w" +
            "eQpkdHlwZQpxD1gCAAAAZjRxEImIh3ERUnESKEsDWAEAAAA8cRNOTk5K/////0r/////SwB0cRRiiWgHWAoAAAAAAMKgPwAAIMOAcRVoCYZxFlJxF3RxGGJzWAUAAAByaWdodHEZaAJ1Lg==");
        try
        {
            var weights = new WeightLoader().LoadWeights(path);
            Assert.Equal(new[] { 1.25f, -2.5f }, weights["left.w"].ToArray());
            Assert.Equal(new[] { 1.25f, -2.5f }, weights["right.w"].ToArray());
        }
        finally { File.Delete(path); }
    }

    [Fact]
    public void NumpyPickle_CutAnywhere_IsRefusedByName()
    {
        // {"first": np.array([1.25, -2.5]), "second": np.array([3.0])}, protocol 3, each entry stored by its own instruction.
        byte[] whole = Convert.FromBase64String(
            "gAN9cQBYBQAAAGZpcnN0cQFjbnVtcHkuX2NvcmUubXVsdGlhcnJheQpfcmVjb25zdHJ1Y3QKcQJjbnVtcHkKbmRhcnJheQpxA0sAhXEEQwFicQWHcQZS" +
            "cQcoSwFLAoVxCGNudW1weQpkdHlwZQpxCVgCAAAAZjRxComIh3ELUnEMKEsDWAEAAAA8cQ1OTk5K/////0r/////SwB0cQ5iiUMIAACgPwAAIMBxD3Rx" +
            "EGJzWAYAAABzZWNvbmRxEWgCaANLAIVxEmgFh3ETUnEUKEsBSwGFcRVoDIlDBAAAQEBxFnRxF2JzLg==");
        string path = WritePickle(Convert.ToBase64String(whole));
        try
        {
            Assert.Equal(new[] { "first", "second" }, new WeightLoader().LoadWeights(path).Keys.OrderBy(k => k, StringComparer.Ordinal));
            for (int length = 0; length < whole.Length; length++)
            {
                File.WriteAllBytes(path, whole.Take(length).ToArray());
                var error = Record.Exception(() => new WeightLoader().LoadWeights(path));
                Assert.True(error is EndOfStreamException or InvalidDataException, $"{length} of {whole.Length} bytes: {error}");
                Assert.Contains(path, error?.Message);
            }
        }
        finally { File.Delete(path); }
    }

    [Fact]
    public void NumpyPickle_KeepsPlainValuesOutAndRefusesOtherObjects()
    {
        // {"model": {"w": np.array([1.25, -2.5])}, "__author__": "x", "iteration": np.int64(5), "steps": [1, 2.5, None]}
        string plain = WritePickle(
            "gAJ9cQAoWAUAAABtb2RlbHEBfXECWAEAAAB3cQNjbnVtcHkuX2NvcmUubXVsdGlhcnJheQpfcmVjb25zdHJ1Y3QKcQRjbnVtcHkKbmRhcnJheQpxBUsA" +
            "hXEGY19jb2RlY3MKZW5jb2RlCnEHWAEAAABicQhYBgAAAGxhdGluMXEJhnEKUnELh3EMUnENKEsBSwKFcQ5jbnVtcHkKZHR5cGUKcQ9YAgAAAGY0cRCJ" +
            "iIdxEVJxEihLA1gBAAAAPHETTk5OSv////9K/////0sAdHEUYoloB1gKAAAAAADCoD8AACDDgHEVaAmGcRZScRd0cRhic1gKAAAAX19hdXRob3JfX3EZ" +
            "WAEAAAB4cRpYCQAAAGl0ZXJhdGlvbnEbY251bXB5Ll9jb3JlLm11bHRpYXJyYXkKc2NhbGFyCnEcaA9YAgAAAGk4cR2JiIdxHlJxHyhLA2gTTk5OSv//" +
            "//9K/////0sAdHEgYmgHWAgAAAAFAAAAAAAAAHEhaAmGcSJScSOGcSRScSVYBQAAAHN0ZXBzcSZdcScoSwFHQAQAAAAAAABOZXUu");
        // {"w": np.array([1.25, -2.5]), "odd": complex(1, 2)}
        string other = WritePickle(
            "gAJ9cQAoWAEAAAB3cQFjbnVtcHkuX2NvcmUubXVsdGlhcnJheQpfcmVjb25zdHJ1Y3QKcQJjbnVtcHkKbmRhcnJheQpxA0sAhXEEY19jb2RlY3MKZW5j" +
            "b2RlCnEFWAEAAABicQZYBgAAAGxhdGluMXEHhnEIUnEJh3EKUnELKEsBSwKFcQxjbnVtcHkKZHR5cGUKcQ1YAgAAAGY0cQ6JiIdxD1JxEChLA1gBAAAA" +
            "PHERTk5OSv////9K/////0sAdHESYoloBVgKAAAAAADCoD8AACDDgHETaAeGcRRScRV0cRZiWAMAAABvZGRxF2NfX2J1aWx0aW5fXwpjb21wbGV4CnEY" +
            "Rz/wAAAAAAAAR0AAAAAAAAAAhnEZUnEadS4=");
        try
        {
            Assert.Equal(new[] { 1.25f, -2.5f }, Assert.Single(new WeightLoader().LoadWeights(plain)).Value.ToArray());
            string message = Assert.Throws<InvalidDataException>(() => new WeightLoader().LoadWeights(other)).Message;
            Assert.Contains("'odd'", message);
            Assert.Contains(other, message);
        }
        finally
        {
            File.Delete(plain);
            File.Delete(other);
        }
    }

    [Theory]
    [InlineData("")]
    [InlineData(".weights")]
    [InlineData(".safetensors")]
    [InlineData(".pkl")]
    [InlineData(".pth")]
    public void Checkpoints_AreRecognizedByContentUnderAnyName(string extension)
    {
        // {"w": [1.25, -2.5]} from torch.save before PyTorch 1.6, from safetensors, and as a pickled NumPy array.
        string[] files =
        {
            "gAKKCmz8nEb5IGqoUBkugAJN6QMugAJ9cQAoWBAAAABwcm90b2NvbF92ZXJzaW9ucQFN6QNYDQAAAGxpdHRsZV9lbmRpYW5xAohYCgAAAHR5cGVfc2l6" +
            "ZXNxA31xBChYBQAAAHNob3J0cQVLAlgDAAAAaW50cQZLBFgEAAAAbG9uZ3EHSwR1dS6AAn1xAFgBAAAAd3EBY3RvcmNoLl91dGlscwpfcmVidWlsZF90" +
            "ZW5zb3JfdjIKcQIoKFgHAAAAc3RvcmFnZXEDY3RvcmNoCkZsb2F0U3RvcmFnZQpxBFgNAAAAMjcyMTQ1NTE2MzE2OHEFWAMAAABjcHVxBksCTnRxB1FL" +
            "AEsChXEISwGFcQmJY2NvbGxlY3Rpb25zCk9yZGVyZWREaWN0CnEKKVJxC3RxDFJxDXMugAJdcQBYDQAAADI3MjE0NTUxNjMxNjhxAWEuAgAAAAAAAAAA" +
            "AKA/AAAgwA==",
            "OAAAAAAAAAB7InciOnsiZHR5cGUiOiJGMzIiLCJzaGFwZSI6WzJdLCJkYXRhX29mZnNldHMiOlswLDhdfX0gIAAAoD8AACDA",
            "gAN9cQBYAQAAAHdxAWNudW1weS5fY29yZS5tdWx0aWFycmF5Cl9yZWNvbnN0cnVjdApxAmNudW1weQpuZGFycmF5CnEDSwCFcQRDAWJxBYdxBlJxByhL" +
            "AUsChXEIY251bXB5CmR0eXBlCnEJWAIAAABmNHEKiYiHcQtScQwoSwNYAQAAADxxDU5OTkr/////Sv////9LAHRxDmKJQwgAAKA/AAAgwHEPdHEQYnMu"
        };
        foreach (string file in files)
        {
            string path = Path.Combine(Path.GetTempPath(), Guid.NewGuid().ToString("N") + extension);
            File.WriteAllBytes(path, Convert.FromBase64String(file));
            try
            {
                Assert.True(DetectorCheckpoint.IsTorch(path));
                DetectorCheckpoint.Load(path, "test", "w", source => Assert.Equal(new[] { 1.25, -2.5 }, source.Read("w", new[] { 2 })), _ => false);
            }
            finally { File.Delete(path); }
        }
    }

    [Fact]
    public void NumpyPickle_RejectsAReferenceToAnAncestor()
    {
        // d = {} ; d["self"] = d ; pickle.dumps(d, protocol=2)
        string path = WritePickle("gAJ9cQBYBAAAAHNlbGZxAWgAcy4=");
        try
        {
            var error = Assert.Throws<InvalidDataException>(() => new WeightLoader().LoadWeights(path));
            Assert.Contains("cycle", error.Message);
        }
        finally { File.Delete(path); }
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
