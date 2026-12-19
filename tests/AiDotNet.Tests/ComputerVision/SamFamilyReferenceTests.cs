using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Threading.Tasks;
using AiDotNet.ComputerVision.Segmentation.Efficient;
using AiDotNet.ComputerVision.Segmentation.Foundation;
using AiDotNet.ComputerVision.Segmentation.Medical;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ComputerVision;

/// <summary>
/// The SAM family on the shared Segment Anything network against each model's official code
/// (tools/reference-data/sam_family_reference.py): MobileSAM's TinyViT, EdgeSAM's RepViT, SlimSAM's pruned ViT and
/// EfficientSAM's plain ViT with its own prompt encoder and decoder, each with the prompt sets, outputs and one SGD step;
/// and MedSAM's inference and fine-tuning loss.
/// </summary>
public class SamFamilyReferenceTests
{
    private static JsonElement Fixture(string model)
    {
        string name = $"{model}_reference.json";
        string relative = Path.Combine("ComputerVision", "ReferenceData", name);
        string path = Path.Combine(AppContext.BaseDirectory, relative);
        if (!File.Exists(path))
        {
            var dir = new DirectoryInfo(AppContext.BaseDirectory);
            while (dir is not null && !File.Exists(Path.Combine(dir.FullName, "tests", "AiDotNet.Tests", relative))) dir = dir.Parent;
            path = Path.Combine(dir?.FullName ?? throw new FileNotFoundException(name), "tests", "AiDotNet.Tests", relative);
        }
        return JsonDocument.Parse(File.ReadAllText(path)).RootElement;
    }

    private static double[] Values(JsonElement e) => e.EnumerateArray().Select(v => v.GetDouble()).ToArray();

    private static void AssertClose(double[] expected, Tensor<double> actual, double tolerance, string what)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) < tolerance, $"{what}[{i}]: {expected[i]} vs {actual[i]}");
    }

    /// <summary>
    /// The official models register pixel_mean and pixel_std as float32 buffers (torch.Tensor), and the fixtures run them
    /// as those float32 values in float64, so the tests normalize with the same float32 values of the published constants.
    /// </summary>
    private static double[] Float32(double[] values, double scale = 1) => values.Select(v => (double)(float)v * scale).ToArray();

    /// <summary>The fixtures' prompt encoder and decoder: 16 wide, two heads, MLP 32, IoU head hidden 16.</summary>
    private static SamConfiguration Small(SamConfiguration c) => c with
    {
        ImageSize = 64, PatchSize = 16, OutChannels = 16, MaskInChannels = 8, DecoderDepth = 2, DecoderHeads = 2,
        DecoderMlp = 32, IouHidden = 16,
    };

    private static (SamNetwork<double> Net, List<LayerBase<double>> Layers) Load(JsonElement k, SamConfiguration configuration)
    {
        var layers = new List<LayerBase<double>>();
        var net = new SamNetwork<double>(AiDotNetEngine.Current, layers, configuration);
        var state = k.GetProperty("state");
        net.LoadTorchWeights((name, shape) =>
        {
            var v = Values(state.GetProperty(name));
            Assert.Equal(shape.Aggregate(1, (a, b) => a * b), v.Length);
            return v;
        });
        // The reference runs BatchNorm in eval mode (its running statistics).
        foreach (var layer in layers) layer.SetTrainingMode(false);
        return (net, layers);
    }

    private static void Step(IEnumerable<Tensor<double>> parameters, Dictionary<Tensor<double>, Tensor<double>> grads)
    {
        var engine = AiDotNetEngine.Current;
        foreach (var p in parameters)
        {
            if (!grads.TryGetValue(p, out var g)) continue;
            for (int i = 0; i < p.Length; i++) p[i] -= 0.1 * g[i];
            engine.InvalidatePersistentTensor(p);
        }
    }

    private static Tensor<double> Prompt(JsonElement p, string name, int length)
        => new(new[] { 1, length }, new Vector<double>(Values(p.GetProperty(name))));

    /// <summary>Runs the SAM-style fixture (MobileSAM, EdgeSAM, SlimSAM): the image padded to the square, four prompt sets,
    /// single and multimask, postprocessed to the image, and one SGD step.</summary>
    private static void SamStyle(string model, SamConfiguration configuration)
    {
        var k = Fixture(model);
        var (net, layers) = Load(k, Small(configuration with { PixelMean = Float32(configuration.PixelMean), PixelStd = Float32(configuration.PixelStd) }));
        var imageShape = k.GetProperty("image_shape").EnumerateArray().Select(v => v.GetInt32()).ToArray();
        int h = imageShape[1], w = imageShape[2];
        var image = new Tensor<double>(new[] { 1, 3, h, w }, new Vector<double>(Values(k.GetProperty("image"))));
        var lowMask = new Tensor<double>(new[] { 1, 1, 16, 16 }, new Vector<double>(Values(k.GetProperty("low_res_mask"))));
        var prompts = k.GetProperty("prompts").EnumerateArray().ToArray();

        List<(Tensor<double> Logits, Tensor<double> Iou, Tensor<double> Masks)> Run(out Tensor<double> embedding)
        {
            embedding = net.EncodeImage(net.Preprocess(image));
            var positional = net.DensePositional();
            var outputs = new List<(Tensor<double>, Tensor<double>, Tensor<double>)>();
            foreach (var p in prompts)
            {
                Tensor<double>? points = null, labels = null, boxes = null;
                if (p.TryGetProperty("points", out var pts))
                {
                    var list = pts.EnumerateArray().Select(Values).ToArray();
                    points = new Tensor<double>(new[] { 1, list.Length, 2 }, new Vector<double>(list.SelectMany(x => x).ToArray()));
                    labels = Prompt(p, "labels", list.Length);
                }
                if (p.TryGetProperty("box", out _)) boxes = Prompt(p, "box", 4);
                var masks = p.TryGetProperty("mask", out _) ? lowMask : null;
                var (sparse, dense) = net.EncodePrompts(points, labels, boxes, masks);
                foreach (bool multi in new[] { true, false })
                {
                    var (logits, iou) = net.DecodeMasks(embedding, positional, sparse, dense, multi);
                    outputs.Add((logits, iou, net.Postprocess(logits, h, w, h, w)));
                }
            }
            return outputs;
        }

        Compare(k, layers, Run);
    }

    private delegate List<(Tensor<double> Logits, Tensor<double> Iou, Tensor<double> Masks)> Runner(out Tensor<double> embedding);

    private static void Compare(JsonElement k, List<LayerBase<double>> layers, Runner run)
    {
        var engine = AiDotNetEngine.Current;
        var parameters = AiDotNet.Training.TapeTrainingStep<double>.CollectParameters(layers);
        Dictionary<Tensor<double>, Tensor<double>> grads;
        Tensor<double> loss, embedding;
        List<(Tensor<double> Logits, Tensor<double> Iou, Tensor<double> Masks)> results;
        using (var tape = new GradientTape<double>())
        {
            results = run(out embedding);
            loss = results.Select(r => engine.TensorAdd(engine.ReduceMean(engine.TensorMultiply(r.Logits, r.Logits), Enumerable.Range(0, 4).ToArray(), false),
                engine.ReduceMean(engine.TensorMultiply(r.Iou, r.Iou), new[] { 0, 1 }, false))).Aggregate(engine.TensorAdd);
            grads = tape.ComputeGradients(loss, sources: parameters);
        }
        AssertClose(Values(k.GetProperty("embedding")), embedding, 1e-9, "image embedding");
        var expected = k.GetProperty("results").EnumerateArray().ToArray();
        Assert.Equal(expected.Length, results.Count);
        for (int i = 0; i < results.Count; i++)
        {
            string what = $"{expected[i].GetProperty("prompt").GetString()} multimask={expected[i].GetProperty("multimask").GetBoolean()}";
            Assert.Equal(expected[i].GetProperty("logits_shape").EnumerateArray().Select(v => v.GetInt32()).ToArray(), results[i].Logits.Shape.ToArray());
            AssertClose(Values(expected[i].GetProperty("logits")), results[i].Logits, 1e-9, what + " logits");
            AssertClose(Values(expected[i].GetProperty("iou")), results[i].Iou, 1e-9, what + " iou");
            AssertClose(Values(expected[i].GetProperty("masks")), results[i].Masks, 1e-9, what + " masks");
        }
        Assert.True(Math.Abs(k.GetProperty("loss").GetDouble() - loss[0]) < 1e-9, $"{k.GetProperty("loss").GetDouble()} vs {loss[0]}");
        Step(parameters, grads);
        double after;
        using (new NoGradScope<double>())
            after = run(out _).Sum(r => r.Logits.ToArray().Average(v => v * v) + r.Iou.ToArray().Average(v => v * v));
        Assert.True(Math.Abs(k.GetProperty("loss_after_sgd").GetDouble() - after) < 1e-9, $"{k.GetProperty("loss_after_sgd").GetDouble()} vs {after}");
    }

    [Fact(Timeout = 300000)]
    public async Task MobileSam_TinyViT_MatchesTheOfficialCode_AndAfterOneSgdStep()
    {
        await Task.Yield();
        SamStyle("mobilesam", new SamConfiguration
        {
            Encoder = SamEncoderKind.TinyViT,
            TinyViT = new TinyViTConfiguration
            {
                EmbedDims = new[] { 16, 24, 32, 40 }, Depths = new[] { 1, 1, 2, 1 }, Heads = new[] { 1, 2, 2, 4 },
                WindowSizes = new[] { 3, 3, 3, 3 },
            },
        });
    }

    [Fact(Timeout = 300000)]
    public async Task EdgeSam_RepViT_MatchesTheOfficialCode_AndAfterOneSgdStep()
    {
        await Task.Yield();
        SamStyle("edgesam", new SamConfiguration
        {
            Encoder = SamEncoderKind.RepViT,
            RepViT = new RepViTConfiguration
            {
                Stages = RepViTConfiguration.Table(new[]
                {
                    (3, 2, 8, 1, 0, 1), (3, 2, 8, 0, 0, 1),
                    (3, 2, 16, 0, 0, 2), (3, 2, 16, 1, 0, 1),
                    (3, 2, 24, 0, 1, 2), (3, 2, 24, 1, 1, 1),
                    (3, 2, 32, 0, 1, 2), (3, 2, 32, 1, 1, 1),
                }),
                FuseChannels = 16,
            },
        });
    }

    [Fact(Timeout = 300000)]
    public async Task SlimSam_PrunedViT_MatchesTheOfficialCode_AndAfterOneSgdStep()
    {
        await Task.Yield();
        SamStyle("slimsam", new SamConfiguration
        {
            EncoderDim = 24, EncoderDepth = 3, EncoderHeads = 2, EncoderMlpDim = 40, WindowSize = 4, GlobalAttention = new[] { 1 },
        });
    }

    [Fact(Timeout = 300000)]
    public async Task EfficientSam_MatchesTheOfficialCode_AndAfterOneSgdStep()
    {
        await Task.Yield();
        var engine = AiDotNetEngine.Current;
        var k = Fixture("efficientsam");
        var (net, layers) = Load(k, Small(new SamConfiguration
        {
            Encoder = SamEncoderKind.PlainViT, EncoderDim = 16, EncoderDepth = 2, EncoderHeads = 2, RelativePositions = false,
            GlobalAttention = new[] { 0, 1 }, DecoderStyle = SamDecoderStyle.EfficientSam, MaxPromptPoints = 6,
            PixelMean = Float32(new[] { 0.485, 0.456, 0.406 }, 255),
            PixelStd = Float32(new[] { 0.229, 0.224, 0.225 }, 255),
        }));
        var predictor = new SamPredictor<double>(engine, net, SamImageTransform.SquareBilinear);
        var imageShape = k.GetProperty("image_shape").EnumerateArray().Select(v => v.GetInt32()).ToArray();
        int h = imageShape[1], w = imageShape[2];
        var image = new Tensor<double>(new[] { 1, 3, h, w }, new Vector<double>(Values(k.GetProperty("image"))));
        var prompts = k.GetProperty("prompts").EnumerateArray().ToArray();
        // predict_masks scales x by img_size / input_w and y by img_size / input_h.
        double[] Scaled(double[] xy) => xy.Select((v, i) => v * 64.0 / (i % 2 == 0 ? w : h)).ToArray();

        List<(Tensor<double> Logits, Tensor<double> Iou, Tensor<double> Masks)> Run(out Tensor<double> embedding)
        {
            embedding = net.EncodeImage(predictor.Prepare(image));
            var positional = net.DensePositional();
            var outputs = new List<(Tensor<double>, Tensor<double>, Tensor<double>)>();
            foreach (var p in prompts)
            {
                Tensor<double>? points = null, labels = null, boxes = null;
                if (p.TryGetProperty("points", out var pts))
                {
                    var list = pts.EnumerateArray().Select(Values).Select(Scaled).ToArray();
                    points = new Tensor<double>(new[] { 1, list.Length, 2 }, new Vector<double>(list.SelectMany(x => x).ToArray()));
                    labels = Prompt(p, "labels", list.Length);
                }
                if (p.TryGetProperty("box", out var box))
                    boxes = new Tensor<double>(new[] { 1, 4 }, new Vector<double>(Scaled(Values(box))));
                var (sparse, dense) = net.EncodePrompts(points, labels, boxes, null);
                foreach (bool multi in new[] { true, false })
                {
                    var (logits, iou) = net.DecodeMasks(embedding, positional, sparse, dense, multi);
                    outputs.Add((logits, iou, predictor.Postprocess(logits, 64, 64, h, w)));
                }
            }
            return outputs;
        }

        Compare(k, layers, Run);
    }

    // ------------------------------------------------------------------ model behaviour (small native models)

    private static AiDotNet.NeuralNetworks.NeuralNetworkArchitecture<double> SmallArchitecture(int size = 32) => new(
        AiDotNet.Enums.InputType.ThreeDimensional, AiDotNet.Enums.NeuralNetworkTaskType.Regression,
        AiDotNet.Enums.NetworkComplexity.Deep, 0, size, size, 3, 0);

    private static SAMOptions SmallSamOptions(int? seed = null) => new()
    {
        NumClasses = 1, EncoderDim = 32, EncoderDepth = 1, EncoderHeads = 2, GlobalAttentionBlocks = new[] { 0 }, Seed = seed,
    };

    private static Tensor<double> Picture(int channels, int height, int width, double phase = 0) => new(
        Enumerable.Range(0, channels * height * width).Select(i => 127.5 + 100 * Math.Sin(0.37 * i + phase)).ToArray(),
        new[] { channels, height, width });

    private static void Same(Tensor<double> expected, Tensor<double> actual, string what)
    {
        Assert.Equal(expected.Shape.ToArray(), actual.Shape.ToArray());
        var e = expected.ToArray();
        var a = actual.ToArray();
        for (int i = 0; i < e.Length; i++)
            Assert.True(Math.Abs(e[i] - a[i]) <= 1e-9 * Math.Max(1.0, Math.Abs(e[i])), $"{what}[{i}]: expected {e[i]:R}, got {a[i]:R}");
    }

    [Fact]
    public void SamFamilyOptions_RejectNonFiniteValues_Dropout_AndAMobileSamWithoutFourStages()
    {
        Assert.Throws<ArgumentException>(() => new EdgeSAMOptions { FocalGamma = double.NaN }.Validate());
        Assert.Throws<ArgumentException>(() => new EdgeSAMOptions { MaskFocalWeight = double.PositiveInfinity }.Validate());
        Assert.Throws<ArgumentException>(() => new EfficientSAMOptions { MlpRatio = double.PositiveInfinity }.Validate());
        Assert.Throws<ArgumentException>(() => new EfficientSAMOptions { LearningRate = double.NaN }.Validate());
        Assert.Throws<ArgumentException>(() => new EfficientSAMOptions { WeightDecay = double.PositiveInfinity }.Validate());
        Assert.Throws<ArgumentException>(() => new MobileSAMOptions { MbConvExpandRatio = double.NaN }.Validate());
        Assert.Throws<ArgumentException>(() => new SlimSAMOptions { FocalAlpha = double.NaN }.Validate());
        Assert.Throws<ArgumentException>(() => new SlimSAMOptions { LearningRate = double.PositiveInfinity }.Validate());
        // No SAM encoder here has dropout, so a dropout rate would silently do nothing.
        Assert.Throws<ArgumentException>(() => new SlimSAMOptions { DropRate = 0.1 }.Validate());
        Assert.Throws<ArgumentException>(() => new MedSAMOptions { DropRate = 0.1 }.Validate());
        Assert.Throws<ArgumentException>(() => new EdgeSAMOptions { DropRate = 0.1 }.Validate());
        // TinyViT's four stages bring the image to the decoder's grid; two stages would not.
        Assert.Throws<ArgumentException>(() => new MobileSAMOptions
        {
            EmbedDims = new[] { 64, 128 }, Depths = new[] { 2, 2 }, NumHeads = new[] { 2, 4 }, WindowSizes = new[] { 7, 7 },
        }.Validate());
        new MobileSAMOptions().Validate();
    }

    [Fact]
    public void OnnxConstructors_ValidateTheOptions_BeforeOpeningTheModel()
    {
        var architecture = SmallArchitecture();
        string missing = Path.Combine(Path.GetTempPath(), $"missing-{Guid.NewGuid():N}.onnx");
        Assert.Throws<ArgumentException>(() => new EdgeSAM<double>(architecture, missing, new EdgeSAMOptions { FocalAlpha = 2 }));
        Assert.Throws<ArgumentException>(() => new MobileSAM<double>(architecture, missing, new MobileSAMOptions { FocalAlpha = 2 }));
        Assert.Throws<ArgumentException>(() => new SlimSAM<double>(architecture, missing, new SlimSAMOptions { FocalAlpha = 2 }));
        Assert.Throws<ArgumentException>(() => new EfficientSAM<double>(architecture, missing, new EfficientSAMOptions { FocalAlpha = 2 }));
        Assert.Throws<ArgumentException>(() => new SAM<double>(architecture, missing, new SAMOptions { NumClasses = 2 }));
        Assert.Throws<ArgumentException>(() => new MedSAM<double>(architecture, missing, new MedSAMOptions { BoxShift = -1 }));
    }

    private sealed class EncodingSam : SAM<double>
    {
        public EncodingSam() : base(SmallArchitecture(), options: SmallSamOptions()) { }
        public int Encodings { get; private set; }
        public bool Fail { get; set; }
        protected override Tensor<double> EncodeImage(Tensor<double> image)
        {
            Encodings++;
            if (Fail) throw new InvalidOperationException("encoder failure");
            return base.EncodeImage(image);
        }
    }

    [Fact(Timeout = 300000)]
    public async Task Sam_SetImage_UsesTheModelsEncoder_AndAFailedEncodingKeepsThePreviousImage()
    {
        await Task.Run(() =>
        {
            var model = new EncodingSam();
            var box = new Tensor<double>(new[] { 4.0, 4.0, 20.0, 24.0 }, new[] { 4 });
            model.SetImage(Picture(3, 32, 32));
            Assert.Equal(1, model.Encodings);
            var before = model.SegmentFromBox(box).LowResLogits;
            model.Fail = true;
            Assert.Throws<InvalidOperationException>(() => model.SetImage(Picture(3, 24, 40, phase: 1)));
            Assert.Equal(2, model.Encodings);
            Same(before, model.SegmentFromBox(box).LowResLogits, "after a failed SetImage");
        });
    }

    [Fact(Timeout = 300000)]
    public async Task Sam_MaskPrompt_IsReadByItsShape_NotItsLength()
    {
        await Task.Run(() =>
        {
            // ImageSize 32, a 2x2 grid: the logits plane is 8x8 = 64 values, as is a 4x16 image's map.
            var model = new SAM<double>(SmallArchitecture(), options: SmallSamOptions());
            model.SetImage(Picture(3, 4, 16));
            var values = Enumerable.Range(0, 64).Select(i => Math.Sin(0.5 * i)).ToArray();
            var imageMap = model.SegmentFromMask(new Tensor<double>(values, new[] { 4, 16 })).LowResLogits;
            var logitsPlane = model.SegmentFromMask(new Tensor<double>(values, new[] { 8, 8 })).LowResLogits;
            Assert.NotEqual(imageMap.ToArray(), logitsPlane.ToArray());
            Assert.Throws<ArgumentException>(() => model.SegmentFromMask(new Tensor<double>(values, new[] { 64 })));
        });
    }

    [Fact(Timeout = 300000)]
    public async Task Sam_FourierMatrix_SurvivesSaveAndLoadIntoAnInstanceSeededDifferently()
    {
        await Task.Run(() =>
        {
            var saved = new SAM<double>(SmallArchitecture(), options: SmallSamOptions(seed: 7));
            var fresh = new SAM<double>(SmallArchitecture(), options: SmallSamOptions(seed: 42));
            var image = new Tensor<double>(Picture(3, 32, 32).ToArray(), new[] { 1, 3, 32, 32 });
            var expected = saved.Predict(image);
            fresh.Deserialize(saved.Serialize());
            Same(expected, fresh.Predict(image), "restored SAM");
        });
    }

    [Fact(Timeout = 300000)]
    public async Task EdgeSam_SetImage_EncodesInEvaluationMode_AndLeavesTheModeAndStatisticsAlone()
    {
        await Task.Run(() =>
        {
            var model = new EdgeSAM<double>(SmallArchitecture());
            var image = Picture(3, 32, 32);
            var box = new Tensor<double>(new[] { 4.0, 4.0, 20.0, 24.0 }, new[] { 4 });
            model.SetTrainingMode(false);
            model.SetImage(image);
            var evaluation = model.SegmentFromBox(box).LowResLogits;
            model.SetTrainingMode(true);
            model.SetImage(image);
            Assert.True(model.IsTrainingMode);
            Same(evaluation, model.SegmentFromBox(box).LowResLogits, "SetImage in training mode");
            model.SetTrainingMode(false);
            model.SetImage(image);
            Same(evaluation, model.SegmentFromBox(box).LowResLogits, "running statistics after SetImage");
        });
    }

    [Fact(Timeout = 300000)]
    public async Task EdgeSam_PredictsAnImageLargerThanItsEncoder_AtTheImagesSize()
    {
        await Task.Run(() =>
        {
            var model = new EdgeSAM<double>(SmallArchitecture());
            model.SetTrainingMode(false);
            var output = model.Predict(new Tensor<double>(Picture(3, 64, 48).ToArray(), new[] { 1, 3, 64, 48 }));
            Assert.Equal(new[] { 1, 1, 64, 48 }, output.Shape.ToArray());
            Assert.All(output.ToArray(), v => Assert.False(double.IsNaN(v) || double.IsInfinity(v)));
        });
    }

    [Fact(Timeout = 300000)]
    public async Task EdgeSam_RoundTripsIntoAFreshInstance_AndTrainsOnABatch()
    {
        await Task.Run(() =>
        {
            var saved = new EdgeSAM<double>(SmallArchitecture(), options: new EdgeSAMOptions { Seed = 7 });
            var fresh = new EdgeSAM<double>(SmallArchitecture(), options: new EdgeSAMOptions { Seed = 42 });
            saved.SetTrainingMode(false);
            fresh.SetTrainingMode(false);
            var image = new Tensor<double>(Picture(3, 32, 32).ToArray(), new[] { 1, 3, 32, 32 });
            var expected = saved.Predict(image);
            fresh.Deserialize(saved.Serialize());
            Same(expected, fresh.Predict(image), "restored EdgeSAM");

            // A batch of two images and their masks takes one step on the mean of their interactive losses.
            var batch = new Tensor<double>(Picture(3, 32, 32).ToArray().Concat(Picture(3, 32, 32, phase: 2).ToArray()).ToArray(),
                new[] { 2, 3, 32, 32 });
            var masks = new Tensor<double>(Enumerable.Range(0, 2 * 32 * 32)
                .Select(i => (i % 32 >= 8 && (i / 32) % 32 < 20 + i / 1024) ? 1.0 : 0.0).ToArray(), new[] { 2 * 32 * 32 });
            var before = fresh.GetParameters().ToArray();
            fresh.SetTrainingMode(true);
            fresh.Train(batch, masks);
            var after = fresh.GetParameters().ToArray();
            Assert.All(after, v => Assert.False(double.IsNaN(v) || double.IsInfinity(v)));
            Assert.Contains(Enumerable.Range(0, before.Length), i => before[i] != after[i]);
        });
    }

    [Fact]
    public void RepViTBlock_RebuildsWithItsTokenMixerForm()
    {
        var original = new RepViTBlockLayer<double>(4, 4, 1, false, RepViTTokenMixerForm.BranchNorm);
        var input = new Tensor<double>(Enumerable.Range(0, 2 * 4 * 5 * 5).Select(i => Math.Sin(0.3 * i)).ToArray(), new[] { 2, 4, 5, 5 });
        original.SetTrainingMode(false);
        var expected = original.Forward(input);
        var metadata = original.GetMetadata().ToDictionary(kv => kv.Key, kv => (object)kv.Value);
        var rebuilt = Assert.IsType<RepViTBlockLayer<double>>(AiDotNet.Helpers.DeserializationHelper.CreateLayerFromType<double>(
            typeof(RepViTBlockLayer<>).Name, original.GetInputShape(), original.GetOutputShape(), metadata));
        rebuilt.SetTrainingMode(false);
        rebuilt.Forward(input);
        Assert.Equal("BranchNorm", rebuilt.GetMetadata()["TokenMixerForm"]);
        Assert.Equal(original.ParameterCount, rebuilt.ParameterCount);
        rebuilt.SetParameters(original.GetParameters());
        Same(expected, rebuilt.Forward(input), "rebuilt RepViT block");
    }

    [Theory]
    [InlineData(1, 5)]
    [InlineData(7, 19)]
    [InlineData(19, 7)]
    [InlineData(40, 9)]
    public void SkimageResize_MatchesItsDenseDefinition(int input, int output)
    {
        var engine = AiDotNetEngine.Current;
        var x = new Tensor<double>(Enumerable.Range(0, 2 * 2 * input * (input + 3)).Select(i => Math.Sin(0.7 * i) * 50 + 0.01 * i).ToArray(),
            new[] { 2, 2, input, input + 3 });
        var dense = AiDotNet.ComputerVision.Segmentation.SpatialResampling.Apply(engine, x,
            AiDotNet.ComputerVision.Segmentation.SpatialResampling.SkimageCubic(input, output),
            AiDotNet.ComputerVision.Segmentation.SpatialResampling.SkimageCubic(input + 3, output + 2));
        var data = x.ToArray();
        int image = 2 * input * (input + 3);
        var expected = dense.ToArray();
        int outImage = 2 * output * (output + 2);
        for (int n = 0; n < 2; n++)
        {
            double low = data.Skip(n * image).Take(image).Min(), high = data.Skip(n * image).Take(image).Max();
            for (int i = n * outImage; i < (n + 1) * outImage; i++) expected[i] = Math.Max(Math.Min(expected[i], high), low);
        }
        var actual = AiDotNet.ComputerVision.Segmentation.SpatialResampling.ResizeSkimageCubic(engine, x, output, output + 2);
        Same(new Tensor<double>(expected, new[] { 2, 2, output, output + 2 }), actual, $"resize {input} to {output}");
    }

    [Fact]
    public void MedSam_Resize_MatchesSkimage_UpscalingAndDownscaling()
    {
        var engine = AiDotNetEngine.Current;
        foreach (var r in Fixture("medsam").GetProperty("resizes").EnumerateArray())
        {
            var shape = r.GetProperty("shape").EnumerateArray().Select(v => v.GetInt32()).ToArray();
            int size = r.GetProperty("size").GetInt32();
            var input = new Tensor<double>(new[] { 1 }.Concat(shape).ToArray(), new Vector<double>(Values(r.GetProperty("input"))));
            var output = AiDotNet.ComputerVision.Segmentation.SpatialResampling.ResizeSkimageCubic(engine, input, size, size);
            AssertClose(Values(r.GetProperty("output")), output, 1e-9, $"resize {shape[1]}x{shape[2]} to {size}");
        }
    }

    [Fact(Timeout = 300000)]
    public async Task MedSam_InferenceAndFineTuningLoss_MatchTheOfficialCode_AndAfterOneSgdStep()
    {
        await Task.Yield();
        var engine = AiDotNetEngine.Current;
        var k = Fixture("medsam");
        var (net, layers) = Load(k, Small(new SamConfiguration
        {
            EncoderDim = 32, EncoderDepth = 2, EncoderHeads = 2, WindowSize = 3, GlobalAttention = new[] { 1 },
            PixelMean = new[] { 0.0 }, PixelStd = new[] { 1.0 },
        }));
        var predictor = new SamPredictor<double>(engine, net, SamImageTransform.SquareMinMax);
        var image = new Tensor<double>(new[] { 1, 3, 64, 64 }, new Vector<double>(Values(k.GetProperty("image"))));
        var box = new Tensor<double>(new[] { 1, 4 }, new Vector<double>(Values(k.GetProperty("box"))));
        var mask = new Tensor<double>(new[] { 1, 1, 64, 64 }, new Vector<double>(Values(k.GetProperty("mask"))));

        using (new NoGradScope<double>())
        {
            AssertClose(Values(k.GetProperty("embedding")), net.EncodeImage(predictor.Prepare(image)), 1e-9, "image embedding");
            AssertClose(Values(k.GetProperty("probability")), predictor.Forward(image, box, probabilities: true), 1e-9, "probability");
            AssertClose(Values(k.GetProperty("logits")), predictor.Forward(image, box), 1e-9, "logits");
        }

        var parameters = AiDotNet.Training.TapeTrainingStep<double>.CollectParameters(layers);
        Dictionary<Tensor<double>, Tensor<double>> grads;
        Tensor<double> loss;
        using (var tape = new GradientTape<double>())
        {
            loss = MedSAMTraining.Loss(engine, net, predictor, image, box, mask);
            grads = tape.ComputeGradients(loss, sources: parameters);
        }
        Assert.True(Math.Abs(k.GetProperty("loss").GetDouble() - loss[0]) < 1e-9, $"{k.GetProperty("loss").GetDouble()} vs {loss[0]}");
        Step(parameters, grads);
        double after;
        using (new NoGradScope<double>())
            after = MedSAMTraining.Loss(engine, net, predictor, image, box, mask)[0];
        Assert.True(Math.Abs(k.GetProperty("loss_after_sgd").GetDouble() - after) < 1e-9, $"{k.GetProperty("loss_after_sgd").GetDouble()} vs {after}");
    }

    // The SAM encoders apply no dropout, so a nonzero DropRate is rejected rather than silently ignored; non-finite loss,
    // ratio and optimizer settings are rejected before the range checks NaN would slip through; MobileSAM's TinyViT must
    // have the four stages that reach SAM's stride-16 decoder grid.
    [Fact]
    public void SamOptions_RejectDropoutNonFiniteValuesAndOtherStageCounts()
    {
        static void Rejects(Action validate) => Assert.Throws<ArgumentException>(validate);
        foreach (double bad in new[] { double.NaN, double.PositiveInfinity, double.NegativeInfinity })
        {
            Rejects(() => new AiDotNet.ComputerVision.Segmentation.Efficient.EdgeSAMOptions { MaskFocalWeight = bad }.Validate());
            Rejects(() => new AiDotNet.ComputerVision.Segmentation.Efficient.EdgeSAMOptions { FocalGamma = bad }.Validate());
            Rejects(() => new AiDotNet.ComputerVision.Segmentation.Efficient.EdgeSAMOptions { FocalAlpha = bad }.Validate());
            Rejects(() => new AiDotNet.ComputerVision.Segmentation.Efficient.EfficientSAMOptions { MaskDiceWeight = bad }.Validate());
            Rejects(() => new AiDotNet.ComputerVision.Segmentation.Efficient.EfficientSAMOptions { MlpRatio = bad }.Validate());
            Rejects(() => new AiDotNet.ComputerVision.Segmentation.Efficient.EfficientSAMOptions { LearningRate = bad }.Validate());
            Rejects(() => new AiDotNet.ComputerVision.Segmentation.Efficient.EfficientSAMOptions { WeightDecay = bad }.Validate());
            Rejects(() => new AiDotNet.ComputerVision.Segmentation.Efficient.MobileSAMOptions { FocalGamma = bad }.Validate());
            Rejects(() => new AiDotNet.ComputerVision.Segmentation.Efficient.MobileSAMOptions { MlpRatio = bad }.Validate());
            Rejects(() => new AiDotNet.ComputerVision.Segmentation.Efficient.MobileSAMOptions { MbConvExpandRatio = bad }.Validate());
        }
        Rejects(() => new AiDotNet.ComputerVision.Segmentation.Efficient.EdgeSAMOptions { DropRate = 0.1 }.Validate());
        Rejects(() => new AiDotNet.ComputerVision.Segmentation.Efficient.EfficientSAMOptions { DropRate = 0.1 }.Validate());
        Rejects(() => new AiDotNet.ComputerVision.Segmentation.Efficient.MobileSAMOptions { DropRate = 0.1 }.Validate());
        Rejects(() => new AiDotNet.ComputerVision.Segmentation.Efficient.MobileSAMOptions
        {
            EmbedDims = new[] { 64, 128, 160 }, Depths = new[] { 2, 2, 6 }, NumHeads = new[] { 2, 4, 5 }, WindowSizes = new[] { 7, 7, 14 },
        }.Validate());
        Rejects(() => new AiDotNet.ComputerVision.Segmentation.Efficient.MobileSAMOptions
        {
            EmbedDims = new[] { 64, 128, 160, 320, 320 }, Depths = new[] { 2, 2, 6, 2, 2 }, NumHeads = new[] { 2, 4, 5, 10, 10 },
            WindowSizes = new[] { 7, 7, 14, 7, 7 },
        }.Validate());

        // Endpoints and custom four-stage widths stay valid.
        new AiDotNet.ComputerVision.Segmentation.Efficient.EdgeSAMOptions { FocalAlpha = 0, FocalGamma = 0 }.Validate();
        new AiDotNet.ComputerVision.Segmentation.Efficient.EfficientSAMOptions { FocalAlpha = 1, WeightDecay = 0 }.Validate();
        new AiDotNet.ComputerVision.Segmentation.Efficient.MobileSAMOptions
        {
            EmbedDims = new[] { 16, 24, 32, 40 }, Depths = new[] { 1, 1, 2, 1 }, NumHeads = new[] { 1, 2, 2, 4 }, WindowSizes = new[] { 3, 3, 3, 3 },
        }.Validate();
    }

    // Invalid options must throw before the ONNX constructor opens an inference session: the missing model file would
    // otherwise be reported (or a session opened and leaked) instead of the bad option.
    [Fact]
    public void MedSam_OnnxConstructor_ValidatesOptionsBeforeOpeningTheModel()
    {
        var architecture = new AiDotNet.NeuralNetworks.NeuralNetworkArchitecture<double>(
            AiDotNet.Enums.InputType.ThreeDimensional, AiDotNet.Enums.NeuralNetworkTaskType.Regression,
            AiDotNet.Enums.NetworkComplexity.Deep, 0, 32, 32, 3, 0);
        string missing = Path.Combine(Path.GetTempPath(), $"medsam-missing-{Guid.NewGuid():N}.onnx");
        var error = Assert.Throws<ArgumentException>(() => new MedSAM<double>(architecture, missing, new MedSAMOptions { BoxShift = -1 }));
        Assert.Equal("BoxShift", error.ParamName);
    }

    // Clone and deserialization rebuild a RepViT block through its generated factory; EdgeSAM's branch-normalized token
    // mixer must come back as itself, not as RepViT's outer-normalized form.
    [Fact]
    public void RepViTBlock_EdgeSamTokenMixerForm_SurvivesRebuild()
    {
        var block = new RepViTBlockLayer<double>(8, 8, 1, true, RepViTTokenMixerForm.BranchNorm);
        var input = new Tensor<double>(new[] { 1, 8, 6, 6 });
        for (int i = 0; i < input.Length; i++) input[i] = Math.Sin(0.37 * i + 0.1);
        block.SetTrainingMode(false);
        var original = block.Forward(input).ToArray();

        var clone = Assert.IsType<RepViTBlockLayer<double>>(block.Clone());
        Assert.Equal("BranchNorm", clone.GetMetadata()["TokenMixerForm"]);
        Assert.Equal(block.ParameterCount, clone.ParameterCount);
        clone.SetTrainingMode(false);
        var cloned = clone.Forward(input).ToArray();
        Assert.Equal(original.Length, cloned.Length);
        for (int i = 0; i < original.Length; i++)
            Assert.True(Math.Abs(original[i] - cloned[i]) <= 1e-12, $"clone differs at {i}: {original[i]:R} vs {cloned[i]:R}.");

        var metadata = block.GetMetadata().ToDictionary(kv => kv.Key, kv => (object)kv.Value);
        var rebuilt = AiDotNet.Helpers.DeserializationHelper.CreateLayerFromType<double>(
            "RepViTBlockLayer`1", new[] { 8, -1, -1 }, new[] { 8, -1, -1 }, metadata);
        Assert.Equal("BranchNorm", Assert.IsType<RepViTBlockLayer<double>>(rebuilt).GetMetadata()["TokenMixerForm"]);
    }
}
