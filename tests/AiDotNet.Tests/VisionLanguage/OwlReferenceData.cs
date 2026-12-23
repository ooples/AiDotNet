using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ComputerVision;
using AiDotNet.Tokenization;
using AiDotNet.Tokenization.Interfaces;
using AiDotNet.VisionLanguage.Grounding;
using Xunit;

namespace AiDotNet.Tests.VisionLanguage;

/// <summary>What the tests of OWL-ViT and OWLv2 share: the reference (<c>tools/reference-data/owl_reference.py</c>), small
/// options, and a small tokenizer.</summary>
internal static class OwlReferenceData
{
    private const int Size = 64, Start = 58, End = 59, Length = 6;

    public static JsonElement Fixture()
    {
        const string name = "owl_reference.json";
        string copied = Path.Combine(AppContext.BaseDirectory, "VisionLanguage", "ReferenceData", name);
        if (File.Exists(copied)) return JsonDocument.Parse(File.ReadAllText(copied)).RootElement;
        for (var directory = new DirectoryInfo(AppContext.BaseDirectory); directory is not null; directory = directory.Parent)
        {
            string path = Path.Combine(directory.FullName, "tests", "AiDotNet.Tests", "VisionLanguage", "ReferenceData", name);
            if (File.Exists(path)) return JsonDocument.Parse(File.ReadAllText(path)).RootElement;
        }
        throw new FileNotFoundException(name);
    }

    public static double[] Numbers(JsonElement e) => e.EnumerateArray().Select(v => v.GetDouble()).ToArray();

    public static void Close(double[] expected, double[] actual, double tolerance, string what)
    {
        Assert.Equal(expected.Length, actual.Length);
        double worst = expected.Zip(actual, (a, b) => Math.Abs(a - b) / Math.Max(1.0, Math.Abs(a))).Max();
        Assert.True(worst < tolerance, $"{what} differs by {worst:G3}");
    }

    /// <summary>The predictions, loss and one SGD step of the network, against the reference's.</summary>
    public static void CheckNetwork(bool objectness)
    {
        var fixture = Fixture();
        var expected = fixture.GetProperty(objectness ? "owlv2" : "owlvit");
        var engine = AiDotNetEngine.Current;
        var layers = new List<LayerBase<double>>();
        var net = new OwlNetwork<double>(engine, layers, new OwlConfiguration
        {
            Vision = new ClipVisionConfiguration { ImageSize = Size, PatchSize = 16, Hidden = 24, Intermediate = 40, Layers = 2, Heads = 3 },
            VocabSize = 60, QueryLength = Length, TextHidden = 32, TextIntermediate = 48, TextLayers = 2, TextHeads = 4, ProjectionDim = 32,
            Objectness = objectness, VisionLayerDrop = 0, TextLayerDrop = 0,
        }, seed: 1);
        net.LoadTorchWeights(AiDotNet.ModelLoading.TorchTensorSource.From(GlammReferenceTests.Synthetic));
        var images = new Tensor<double>(EastReferenceTests.Uniforms("image", 3 * Size * Size), new[] { 1, 3, Size, Size });
        var words = fixture.GetProperty("ids").EnumerateArray().Select(q => q.EnumerateArray().Select(v => v.GetInt32()).ToArray()).ToArray();
        var ids = new Tensor<double>(new[] { words.Length, Length });
        var ends = new Tensor<double>(new[] { words.Length });
        for (int q = 0; q < words.Length; q++)
        {
            ids[q, 0] = Start;
            for (int i = 0; i < words[q].Length; i++) ids[q, i + 1] = words[q][i];
            ids[q, words[q].Length + 1] = End;
            ends[q] = q * Length + words[q].Length + 1;
        }
        var target = new OwlTarget(fixture.GetProperty("boxes").EnumerateArray().Select(Numbers).ToArray(),
            fixture.GetProperty("names").EnumerateArray().Select(n => n.EnumerateArray().Select(v => v.GetInt32()).ToArray()).ToArray());
        OwlOutput<double> Forward(bool training) => net.Detect(images, net.EncodeQueries(ids, ends, training), training);

        var parameters = AiDotNet.Training.TapeTrainingStep<double>.CollectParameters(layers);
        Dictionary<Tensor<double>, Tensor<double>> gradients;
        var terms = new Dictionary<string, double>();
        using (var tape = new GradientTape<double>())
        {
            var output = Forward(training: true);
            Close(Numbers(expected.GetProperty("logits")), output.Logits.ToArray(), 1e-9, "logits");
            Close(Numbers(expected.GetProperty("boxes")), output.Boxes.ToArray(), 1e-9, "boxes");
            Assert.Equal(objectness, output.Objectness is not null);
            if (output.Objectness is not null) Close(Numbers(expected.GetProperty("objectness")), output.Objectness.ToArray(), 1e-9, "objectness");
            var loss = OwlLoss<double>.Compute(engine, output, target, 0.3, 2.0, terms);
            Close(new[] { expected.GetProperty("loss").GetDouble() }, new[] { loss[0] }, 1e-9, "loss");
            gradients = tape.ComputeGradients(loss, sources: parameters);
        }
        foreach (var term in terms) Close(new[] { expected.GetProperty(term.Key).GetDouble() }, new[] { term.Value }, 1e-9, term.Key);

        using var noGrad = new NoGradScope<double>();
        var (features, _) = net.EncodeImage(images, training: false);
        var embeddings = net.ClassEmbeddings(features).ToArray();
        var boxes = Numbers(expected.GetProperty("boxes"));
        Assert.Equal(expected.GetProperty("example_tokens").EnumerateArray().Select(v => v.GetInt32()),
            fixture.GetProperty("examples").EnumerateArray().Select(b => OwlExample.TokenFor(Numbers(b), boxes, embeddings)));

        double rate = fixture.GetProperty("learning_rate").GetDouble();
        foreach (var p in parameters)
        {
            if (!gradients.TryGetValue(p, out var g)) continue;
            for (int i = 0; i < p.Length; i++) p[i] -= rate * g[i];
            p.IncrementVersion();
            engine.InvalidatePersistentTensor(p);
        }
        double after = OwlLoss<double>.Compute(engine, Forward(training: false), target, 0.3, 2.0)[0];
        Close(new[] { expected.GetProperty("loss_after_sgd").GetDouble() }, new[] { after }, 1e-9, "loss after one step");
    }

    public static NeuralNetworkArchitecture<double> Architecture() => new(inputType: InputType.ThreeDimensional,
        taskType: NeuralNetworkTaskType.ObjectDetection, inputHeight: Size, inputWidth: Size, inputDepth: 3, outputSize: 24);

    public static TOptions Small<TOptions>(TOptions options) where TOptions : OpenVocabularyDetectorOptions
    {
        options.ImageSize = Size;
        options.PatchSize = 16;
        options.VisionDim = 24;
        options.VisionLayers = 2;
        options.VisionHeads = 3;
        options.VisionIntermediateSize = 40;
        options.TextDim = 32;
        options.TextLayers = 2;
        options.TextHeads = 4;
        options.TextIntermediateSize = 48;
        options.ProjectionDim = 32;
        options.VocabSize = 60;
        options.Seed = 3;
        options.LearningRate = 1e-3;
        options.TextLearningRate = 1e-3;
        options.WarmupSteps = 1;
        options.Tokenizer = Letters();
        return options;
    }

    /// <summary>CLIP's scheme with letters only: each letter is a token, and another one where it ends a word.</summary>
    public static ITokenizer Letters()
    {
        string folder = Path.Combine(Path.GetTempPath(), "owl-tokenizer-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(folder);
        try
        {
            var tokens = Enumerable.Range('a', 26).Select(c => ((char)c).ToString()).ToArray();
            var all = tokens.Concat(tokens.Select(t => t + "</w>")).Concat(new[] { "<|startoftext|>", "<|endoftext|>" });
            string vocab = Path.Combine(folder, "vocab.json"), merges = Path.Combine(folder, "merges.txt");
            File.WriteAllText(vocab, JsonSerializer.Serialize(all.Select((t, i) => (t, i)).ToDictionary(p => p.t, p => p.i)));
            File.WriteAllLines(merges, new[] { "#version: 0.2" });
            return ClipTokenizerFactory.FromPretrained(vocab, merges);
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }

    public static Tensor<double> Image(int seed = 7, int height = Size, int width = Size)
    {
        var random = new Random(seed);
        var image = new Tensor<double>(new[] { 3, height, width });
        for (int i = 0; i < image.Length; i++) image[i] = random.NextDouble();
        return image;
    }

    public static GroundingSample<double> Sample() => new(Image(), "cat . dog . red couch",
        new[] { new GroundingBox("cat", 0.2, 0.3, 0.6, 0.7), new GroundingBox("red couch", 0.05, 0.5, 0.9, 0.95) });

    /// <summary>Training through the builder lowers the loss, and a saved, loaded or cloned model is the same model.</summary>
    public static void CheckBuilder(OpenVocabularyDetectorBase<double> model, OpenVocabularyDetectorBase<double> blank)
    {
        var sample = Sample();
        double before = model.EvaluateTrainingObjective(sample);
        var result = new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(model)
            .ConfigureSampleObjectiveTraining(new AiDotNet.Models.Options.SampleObjectiveTrainingOptions { Epochs = 20, ValidationFraction = 0, EarlyStoppingPatience = 0 })
            .Build(new[] { sample });
        Assert.Equal(20, result.GetTrainingMetricsHistory()?["train_loss"].Count);
        double after = model.EvaluateTrainingObjective(sample);
        Assert.True(after < before, $"{before} -> {after}");

        blank.Deserialize(model.Serialize());
        using var clone = (OpenVocabularyDetectorBase<double>)model.DeepCopy();
        Assert.Equal(after, blank.EvaluateTrainingObjective(sample), 10);
        Assert.Equal(after, clone.EvaluateTrainingObjective(sample), 10);
        Assert.Equal(model.Ground(sample.Image, "cat . dog"), blank.Ground(sample.Image, "cat . dog"));
    }
}
