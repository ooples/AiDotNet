using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Threading.Tasks;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.VisionLanguage.Grounding;
using Xunit;

namespace AiDotNet.Tests.VisionLanguage;

/// <summary>
/// Grounding DINO 1.5 Edge. Its code and weights were never released, so the reference
/// (tools/reference-data/grounding_dino_15_edge_reference.py) assembles the network its paper describes from timm's
/// EfficientViT, Hugging Face's Grounding DINO and RT-DETR's cross-scale fusion.
/// </summary>
public class GroundingDino15ReferenceTests
{
    private static JsonElement Fixture()
    {
        string relative = Path.Combine("tests", "AiDotNet.Tests", "VisionLanguage", "ReferenceData", "grounding_dino_15_edge_reference.json");
        string copied = Path.Combine(AppContext.BaseDirectory, "VisionLanguage", "ReferenceData", Path.GetFileName(relative));
        if (File.Exists(copied)) return JsonDocument.Parse(File.ReadAllText(copied)).RootElement;
        var directory = new DirectoryInfo(AppContext.BaseDirectory);
        while (directory is not null && !File.Exists(Path.Combine(directory.FullName, relative))) directory = directory.Parent;
        return JsonDocument.Parse(File.ReadAllText(Path.Combine(directory?.FullName ?? throw new FileNotFoundException(relative), relative))).RootElement;
    }

    private static double[] Values(JsonElement e) => e.EnumerateArray().Select(v => v.ValueKind == JsonValueKind.Null ? double.NaN : v.GetDouble()).ToArray();

    private static double Difference(JsonElement expected, Tensor<double> actual)
    {
        var values = Values(expected);
        if (values.Length != actual.Length) return double.PositiveInfinity;
        return values.Select((v, i) => double.IsNaN(v) ? (actual[i] <= GroundingDinoNetwork<double>.Masked ? 0 : double.PositiveInfinity)
            : Math.Abs(v - actual[i])).Max();
    }

    [Fact(Timeout = 600000)]
    public async Task EdgeNetwork_MatchesTheReference_AndAfterOneSgdStep()
    {
        await Task.Yield();
        var engine = AiDotNetEngine.Current;
        var fixture = Fixture();
        var layers = new List<LayerBase<double>>();
        var net = new GroundingDinoNetwork<double>(engine, layers, new GroundingDinoConfiguration
        {
            EfficientVit = new EfficientVitConfiguration { Widths = new[] { 2, 4, 8, 16, 32 }, Depths = new[] { 1, 1, 1, 1, 1 }, HeadDim = 8 },
            EfficientEnhancer = true,
            Text = new BertConfiguration { VocabSize = 2100, Hidden = 32, Layers = 2, Heads = 2, Intermediate = 64, MaxPositions = 64 },
            Dim = 32, EncoderLayers = 2, DecoderLayers = 2, EncoderHeads = 4, DecoderHeads = 4, EncoderFfn = 64, DecoderFfn = 64, Levels = 3,
            DecoderPoints = 2, Queries = 10, MaxTextLength = 16,
        });
        var state = fixture.GetProperty("state");
        var loaded = new HashSet<string>();
        net.LoadTorchWeights((name, shape) =>
        {
            loaded.Add(name);
            return Values(state.GetProperty(name));
        });
        net.Training = false;
        // Every weight of the reference is used, apart from its copies of the box head the decoder layers share.
        var unused = state.EnumerateObject().Select(p => p.Name).Where(n => !loaded.Contains(n)
            && !n.Contains("bbox_embed.") && !n.Contains(".pooler.")).ToArray();
        Assert.True(unused.Length == 0, string.Join(", ", unused));

        var images = new Tensor<double>(new[] { 2, 3, 64, 64 }, new Vector<double>(Values(fixture.GetProperty("images"))));
        int[][] Rows(string name) => fixture.GetProperty(name).EnumerateArray().Select(r => r.EnumerateArray().Select(v => v.GetInt32()).ToArray()).ToArray();
        int[][] idRows = Rows("ids"), maskRows = Rows("mask");
        int length = idRows[0].Length;
        var ids = new int[2, length];
        var mask = new bool[2, length];
        for (int i = 0; i < 2; i++)
            for (int j = 0; j < length; j++) { ids[i, j] = idRows[i][j]; mask[i, j] = maskRows[i][j] != 0; }

        Tensor<double> Loss(GroundingDinoOutput<double> output)
        {
            var valid = new Tensor<double>(new[] { 2, 10, 16 });
            int count = 0;
            for (int i = 0; i < 2; i++)
                for (int q = 0; q < 10; q++)
                    for (int t = 0; t < length; t++)
                        if (mask[i, t]) { valid[i, q, t] = 1; count++; }
            var total = new Tensor<double>(new[] { 1 });
            for (int layer = 0; layer < output.Logits.Length; layer++)
            {
                var boxes = engine.ReduceMean(engine.TensorMultiply(output.Boxes[layer], output.Boxes[layer]), new[] { 0, 1, 2 }, false);
                var masked = engine.TensorMultiply(output.Logits[layer], valid);
                var logits = engine.TensorMultiplyScalar(engine.ReduceSum(engine.TensorMultiply(masked, masked), new[] { 0, 1, 2 }, false), 1.0 / count);
                total = engine.TensorAdd(total, engine.Reshape(engine.TensorAdd(boxes, logits), new[] { 1 }));
            }
            return total;
        }

        net.Trace = new Dictionary<string, Tensor<double>>();
        using (new NoGradScope<double>()) net.Forward(images, ids, mask);
        var errors = fixture.GetProperty("trace").EnumerateObject().Select(p => (p.Name, Error: Difference(p.Value, net.Trace[p.Name]))).ToArray();
        net.Trace = null;
        Assert.True(errors.All(e => e.Error < 1e-8), string.Join("; ", errors.Select(e => $"{e.Name} {e.Error:G3}")));

        var parameters = AiDotNet.Training.TapeTrainingStep<double>.CollectParameters(layers);
        Dictionary<Tensor<double>, Tensor<double>> gradients;
        Tensor<double> loss;
        using (var tape = new GradientTape<double>())
        {
            var output = net.Forward(images, ids, mask);
            for (int layer = 0; layer < 2; layer++)
            {
                double boxes = Difference(fixture.GetProperty("boxes")[layer], output.Boxes[layer]);
                double logits = Difference(fixture.GetProperty("logits")[layer], output.Logits[layer]);
                Assert.True(boxes < 1e-8 && logits < 1e-8, $"layer {layer}: boxes {boxes:G3}, logits {logits:G3}");
            }
            loss = Loss(output);
            gradients = tape.ComputeGradients(loss, sources: parameters);
        }
        double expected = fixture.GetProperty("loss").GetDouble();
        Assert.True(Math.Abs(expected - loss[0]) < 1e-8 * expected, $"{expected} vs {loss[0]}");
        foreach (var p in parameters)
        {
            if (!gradients.TryGetValue(p, out var g)) continue;
            for (int i = 0; i < p.Length; i++) p[i] -= 0.00001 * g[i];
            engine.InvalidatePersistentTensor(p);
        }
        double after;
        using (new NoGradScope<double>()) after = Loss(net.Forward(images, ids, mask))[0];
        double expectedAfter = fixture.GetProperty("loss_after_sgd").GetDouble();
        Assert.True(Math.Abs(expectedAfter - after) < 1e-7 * expectedAfter, $"{expectedAfter} vs {after}");
    }

    private static NeuralNetworkArchitecture<double> Architecture() => new(inputType: InputType.ThreeDimensional,
        taskType: NeuralNetworkTaskType.ObjectDetection, inputHeight: 64, inputWidth: 64, inputDepth: 3, outputSize: 32);

    [Fact]
    public void SampleObjective_RejectsNonGradientOptimizer()
    {
        var sample = new GroundingSample<double>(new Tensor<double>([3, 64, 64]),
            "cat .", new[] { new GroundingBox("cat", 0.2, 0.3, 0.6, 0.7) });
        var builder = new AiModelBuilder<double, Tensor<double>, Tensor<double>>();
        builder.ConfigureModel(new GroundingDINO15<double>(Architecture(), Small()));
        builder.ConfigureSampleObjectiveTraining(new AiDotNet.Models.Options.SampleObjectiveTrainingOptions
        {
            Epochs = 1, ValidationFraction = 0, EarlyStoppingPatience = 0, Seed = 405,
        });
        builder.ConfigureOptimizer(new AiDotNet.Optimizers.GeneticAlgorithmOptimizer<double, Tensor<double>, Tensor<double>>(null));
        var error = Assert.Throws<NotSupportedException>(() => builder.Build(new[] { sample }));
        Assert.Contains("cannot update a neural sample objective", error.Message);
    }

    [Fact]
    public void SampleObjective_ChangesItsFirstStepWithTheConfiguredOptimizer()
    {
        var random = new Random(7);
        var image = new Tensor<double>(Enumerable.Range(0, 3 * 64 * 64).Select(_ => random.NextDouble()).ToArray(),
            [3, 64, 64]);
        var sample = new GroundingSample<double>(image, "cat .", new[] { new GroundingBox("cat", 0.2, 0.3, 0.6, 0.7) });

        double[] Step(double rate)
        {
            var architecture = Architecture();
            architecture.RandomSeed = 405;
            var builder = new AiModelBuilder<double, Tensor<double>, Tensor<double>>();
            builder.ConfigureModel(new GroundingDINO15<double>(architecture, Small()));
            builder.ConfigureSampleObjectiveTraining(new AiDotNet.Models.Options.SampleObjectiveTrainingOptions
            {
                Epochs = 1, ValidationFraction = 0, EarlyStoppingPatience = 0, Seed = 405,
            });
            builder.ConfigureOptimizer(new AiDotNet.Optimizers.AdamOptimizer<double, Tensor<double>, Tensor<double>>(null,
                new AiDotNet.Models.Options.AdamOptimizerOptions<double, Tensor<double>, Tensor<double>>
                {
                    InitialLearningRate = rate, UseAdaptiveLearningRate = false, Seed = 405,
                }));
            using var result = builder.Build(new[] { sample });
            return result.GetParameters().ToArray();
        }

        var initialRate = Step(0.0002);
        Assert.Equal(initialRate, Step(0.0002));
        Assert.False(initialRate.SequenceEqual(Step(0.001)));
    }

    private static GroundingDINO15Options Small() => new()
    {
        ImageSize = 64, VisionDim = 2, BackboneDepths = new[] { 1, 1, 1, 1, 1 }, BackboneHeadDim = 8, TextHiddenSize = 32, TextLayers = 1,
        TextHeads = 2, TextIntermediateSize = 64, DecoderDim = 32, NumVisionLayers = 1, NumDecoderLayers = 1, NumHeads = 4, FeedForwardDim = 64,
        NumSamplingPoints = 2, NumQueryPositions = 10, MaxSequenceLength = 16, MaxDetections = 10, FusionDropPathRate = 0, Seed = 3,
    };

    [Theory]
    [InlineData(0)]
    [InlineData(3)]
    public void NegativeStemAndStageDepthsAreRejected(int stage)
    {
        var options = Small();
        options.BackboneDepths[stage] = -1;
        var error = Assert.Throws<ArgumentException>(() => new GroundingDINO15<double>(Architecture(), options));
        Assert.Contains("non-negative", error.Message);
    }

    [Fact]
    public void ZeroDepthDoesNotRequireResidualBlocks()
    {
        var options = Small();
        options.BackboneDepths = new[] { 0, 1, 1, 0, 1 };
        using var model = new GroundingDINO15<double>(Architecture(), options);
    }

    [Fact]
    public void Defaults_BuildTheEdgeModelOfThePaper()
    {
        var options = new GroundingDINO15Options();
        var network = ((IGroundingDetectorOptions)options).NetworkConfiguration;
        Assert.Equal(640, options.ImageSize);
        Assert.True(network.EfficientEnhancer);
        Assert.Equal(new[] { 32, 64, 128, 256, 512 }, network.EfficientVit?.Widths);
        Assert.Equal(new[] { 1, 1, 1, 6, 6 }, network.EfficientVit?.Depths);
        Assert.Equal(3, network.Levels);
    }

    [Fact]
    public void ImageStatistics_ThatCannotNormalize_AreRejected()
    {
        foreach (var deviation in new[] { new[] { 0, 0.224, 0.225 }, new[] { 0.229, double.NaN, 0.225 }, new[] { 0.229, 0.224 } })
        {
            var options = Small();
            options.ImageStd = deviation;
            Assert.Contains("ImageStd", Assert.Throws<ArgumentException>(() => new GroundingDINO15<double>(Architecture(), options)).Message);
        }
    }

    [Fact(Timeout = 600000)]
    public async Task Evaluation_IsTheSameInEveryMode_AndChangesNothing()
    {
        await Task.Yield();
        using var model = new GroundingDINO15<double>(Architecture(), Small());
        var random = new Random(7);
        var image = new Tensor<double>(new[] { 3, 64, 64 });
        for (int i = 0; i < image.Length; i++) image[i] = random.NextDouble();
        var boxes = new[] { new GroundingBox("cat", 0.2, 0.3, 0.6, 0.7) };
        double fresh = model.EvaluateGroundingLoss(image, "cat .", boxes);
        model.SetTrainingMode(true);
        double training = model.EvaluateGroundingLoss(image, "cat .", boxes);
        var tokens = model.EncodeImage(image).ToArray();
        model.GroundText(image, "cat .");
        Assert.True(model.IsTrainingMode && model.Network.Training);
        model.SetTrainingMode(false);
        Assert.Equal(fresh, training, 12);
        Assert.Equal(fresh, model.EvaluateGroundingLoss(image, "cat .", boxes), 12);
        Assert.Equal(tokens, model.EncodeImage(image).ToArray());
    }

    [Fact(Timeout = 600000)]
    public async Task TrainGrounding_FitsOneImage_AndDetectionsHaveTheInterfaceFormats()
    {
        await Task.Yield();
        using var model = new GroundingDINO15<double>(Architecture(), Small());
        var random = new Random(7);
        var image = new Tensor<double>(new[] { 3, 64, 64 });
        for (int i = 0; i < image.Length; i++) image[i] = random.NextDouble();
        var boxes = new[] { new GroundingBox("cat", 0.2, 0.3, 0.6, 0.7) };
        double before = model.EvaluateGroundingLoss(image, "cat . dog .", boxes);
        for (int step = 0; step < 20; step++) model.TrainGrounding(image, "cat . dog .", boxes);
        double after = model.EvaluateGroundingLoss(image, "cat . dog .", boxes);
        Assert.True(after < before, $"{before} -> {after}");
        Assert.Equal(5, model.GroundText(image, "cat .").Shape[1]);
        Assert.Equal(6, model.DetectObjects(image, new[] { "cat", "dog" }).Shape[1]);
        Assert.Throws<NotSupportedException>(() => model.Train(image, image));
    }

    [Fact(Timeout = 600000)]
    public async Task Builder_TrainsOnSamples_AndTheModelSurvivesSavingAndCloning()
    {
        await Task.Yield();
        using var model = new GroundingDINO15<double>(Architecture(), Small());
        var random = new Random(7);
        var image = new Tensor<double>(new[] { 3, 64, 64 });
        for (int i = 0; i < image.Length; i++) image[i] = random.NextDouble();
        var sample = new GroundingSample<double>(image, "cat .", new[] { new GroundingBox("cat", 0.2, 0.3, 0.6, 0.7) });
        double before = model.EvaluateTrainingObjective(sample);
        var result = new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(model)
            .ConfigureSampleObjectiveTraining(new AiDotNet.Models.Options.SampleObjectiveTrainingOptions { Epochs = 10, ValidationFraction = 0, EarlyStoppingPatience = 0 })
            .Build(new[] { sample });
        Assert.Equal(10, result.GetTrainingMetricsHistory()?["train_loss"].Count);
        double after = model.EvaluateTrainingObjective(sample);
        Assert.True(after < before, $"{before} -> {after}");

        using var loaded = new GroundingDINO15<double>(Architecture(), Small());
        loaded.Deserialize(model.Serialize());
        using var clone = (GroundingDINO15<double>)model.DeepCopy();
        Assert.Equal(after, loaded.EvaluateTrainingObjective(sample), 10);
        Assert.Equal(after, clone.EvaluateTrainingObjective(sample), 10);
        Assert.Equal(model.Predict(image).ToArray(), loaded.Predict(image).ToArray());
    }

    [Fact(Timeout = 600000)]
    public async Task FileOfAnotherNetwork_IsRefused_AndTheModelStaysAsItWas()
    {
        await Task.Yield();
        using var model = new GroundingDINO15<double>(Architecture(), Small());
        var before = model.GetParameters().ToArray();
        var options = Small();
        options.NumDecoderLayers = 2;
        using var larger = new GroundingDINO15<double>(Architecture(), options);
        var error = Assert.Throws<NotSupportedException>(() => model.Deserialize(larger.Serialize()));
        Assert.Contains("earlier release", error.Message);
        Assert.Equal(before, model.GetParameters().ToArray());
    }
}
