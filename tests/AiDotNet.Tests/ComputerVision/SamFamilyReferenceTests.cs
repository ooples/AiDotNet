using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Threading.Tasks;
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
}
