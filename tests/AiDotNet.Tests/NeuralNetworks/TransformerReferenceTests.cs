using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Enums;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Generation;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.NeuralNetworks;

/// <summary>
/// <see cref="Transformer{T}"/> against torch.nn's encoder and decoder with the same weights: predictions, the loss and the
/// updated weights of a training step, and the targets it writes (tools/reference-data/transformer_reference.py).
/// </summary>
public class TransformerReferenceTests
{
    private const int Pad = 0, Start = 1, End = 2;
    private static readonly Lazy<JObject> Fixture = new(() => JObject.Parse(File.ReadAllText(FixturePath())));

    private static string FixturePath()
    {
        string relative = Path.Combine("NeuralNetworks", "ReferenceData", "transformer_reference.json");
        string path = Path.Combine(AppContext.BaseDirectory, relative);
        if (File.Exists(path)) return path;
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir is not null && !File.Exists(Path.Combine(dir.FullName, "tests", "AiDotNet.Tests", relative))) dir = dir.Parent;
        return Path.Combine(dir?.FullName ?? throw new FileNotFoundException(relative), "tests", "AiDotNet.Tests", relative);
    }

    private static JToken Get(JToken parent, string name) => parent[name] ?? throw new InvalidDataException($"The fixture has no '{name}'.");

    private static double[] Values(JToken parent, string name) => Flat(Get(parent, name)).ToArray();

    private static IEnumerable<double> Flat(JToken token) => token is JArray array ? array.SelectMany(Flat) : new[] { (double)token };

    private static Tensor<double> Tensor(JToken parent, string name, params int[] shape) => new(Values(parent, name), shape);

    private static void Same(double[] expected, IReadOnlyList<double> actual, string what, double tolerance = 1e-10)
    {
        Assert.Equal(expected.Length, actual.Count);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) < tolerance, $"{what}[{i}]: expected {expected[i]:R}, got {actual[i]:R}");
    }

    // ---- The models of the fixture ----

    private static TransformerArchitecture<double> Architecture(NeuralNetworkTaskType task, int input, int output, int vocabulary,
        int encoders = 2, int decoders = 2, double temperature = 1.0) =>
        new(InputType.OneDimensional, task, encoders, decoders, numHeads: 2, modelDimension: 8, feedForwardDimension: 12,
            inputSize: input, outputSize: output, dropoutRate: 0, maxSequenceLength: 6, vocabularySize: vocabulary, temperature: temperature, randomSeed: 3);

    private static GradientDescentOptimizer<double, Tensor<double>, Tensor<double>> PlainStep() => new(null,
        new GradientDescentOptimizerOptions<double, Tensor<double>, Tensor<double>>
        {
            InitialLearningRate = (double)Get(Fixture.Value, "learning_rate"),
            EnableGradientClipping = false,
        });

    private static TransformerOptions Options(string name) => name == "pre"
        ? new TransformerOptions { PadTokenId = Pad, DecoderStartTokenId = Start, EndTokenId = End, ShareEmbeddings = false, TieOutputWeights = false }
        : new TransformerOptions
        {
            PadTokenId = Pad, DecoderStartTokenId = Start, EndTokenId = End, NormPlacement = TransformerNormPlacement.PostNorm,
            FeedForwardActivation = ActivationFunction.GELU, LayerNormEpsilon = 1e-6, UseAttentionBias = true,
        };

    private static Transformer<double> TokenModel(string name, double temperature = 1.0, TransformerOptions? options = null,
        AiDotNet.Interfaces.ILossFunction<double>? loss = null, bool load = true)
    {
        var reference = Get(Fixture.Value, name);
        var model = new Transformer<double>(
            Architecture(NeuralNetworkTaskType.Translation, 5, (int)Get(reference, "vocabulary"), 11, temperature: temperature),
            loss, PlainStep(), options ?? Options(name));
        if (load) Load(model, reference);
        return model;
    }

    private static Transformer<double> NumberModel()
    {
        var model = new Transformer<double>(Architecture(NeuralNetworkTaskType.TimeSeriesForecasting, 3, 2, 0, encoders: 1), optimizer: PlainStep());
        Load(model, Get(Fixture.Value, "numbers"), Numbers("source", 5, 3), Numbers("target", 4, 2));
        return model;
    }

    private static Tensor<double> Numbers(string name, int steps, int width) => Tensor(Get(Fixture.Value, "numbers"), name, 2, steps, width);

    private static Tensor<double> Source(string name = "pre") => Tensor(Get(Fixture.Value, name), "source", 2, 5);

    private static Tensor<double> Target(string name = "pre") => Tensor(Get(Fixture.Value, name), "target", 2, 5);

    private static Tensor<double> Given(string name = "pre") => Tensor(Get(Fixture.Value, name), "given", 2, 5);

    private static IEnumerable<(string Name, LayerBase<double> Layer)> Leaves(Transformer<double> model)
    {
        int encoder = 0, decoder = 0;
        bool sourceSeen = false;
        foreach (var layer in model.LayersReadOnly)
        {
            switch (layer)
            {
                case TransformerEncoderBlock<double> block:
                    yield return ($"encoder.{encoder}.attention", block.AttentionLayer);
                    yield return ($"encoder.{encoder}.up", block.FfnUpLayer);
                    yield return ($"encoder.{encoder}.down", block.FfnDownLayer);
                    yield return ($"encoder.{encoder}.norm1", block.Norm1Layer);
                    yield return ($"encoder.{encoder++}.norm2", block.Norm2Layer);
                    break;
                case TransformerDecoderBlock<double> block:
                    yield return ($"decoder.{decoder}.self", block.SelfAttentionLayer);
                    yield return ($"decoder.{decoder}.cross", block.CrossAttentionLayer);
                    yield return ($"decoder.{decoder}.up", block.FfnUpLayer);
                    yield return ($"decoder.{decoder}.down", block.FfnDownLayer);
                    yield return ($"decoder.{decoder}.norm1", block.Norms.SelfAttention);
                    yield return ($"decoder.{decoder}.norm2", block.Norms.CrossAttention);
                    yield return ($"decoder.{decoder++}.norm3", block.Norms.FeedForward);
                    break;
                case LayerNormalizationLayer<double> norm:
                    yield return (decoder == 0 ? "encoder.norm" : "decoder.norm", norm);
                    break;
                case EmbeddingLayer<double> or DenseLayer<double>:
                    yield return (!sourceSeen ? "source" : encoder > 0 && decoder == 0 && model.LayersReadOnly.OfType<TransformerDecoderBlock<double>>().Any() ? "target" : "head", (LayerBase<double>)layer);
                    sourceSeen = true;
                    break;
            }
        }
    }

    private static void Load(Transformer<double> model, JToken reference, Tensor<double>? source = null, Tensor<double>? given = null)
    {
        // Allocates every weight first.
        if (model.LayersReadOnly.OfType<TransformerDecoderBlock<double>>().Any())
            _ = model.Predict(source ?? new Tensor<double>(Values(reference, "source"), new[] { 2, 5 }), given ?? new Tensor<double>(Values(reference, "given"), new[] { 2, 5 }));
        else
            _ = model.Predict(new Tensor<double>(Values(reference, "source"), new[] { 2, 4 }));
        var weights = Get(reference, "weights");
        var leaves = Leaves(model).ToList();
        Assert.Equal(((JObject)weights).Properties().Select(p => p.Name).OrderBy(n => n, StringComparer.Ordinal), leaves.Select(l => l.Name).OrderBy(n => n, StringComparer.Ordinal));
        foreach (var (name, layer) in leaves)
        {
            var values = Values(weights, name);
            Assert.True(values.Length == layer.ParameterCount, $"{name} has {layer.ParameterCount} parameters, the reference {values.Length}.");
            layer.SetParameters(new Vector<double>(values));
        }
    }

    private static void TrainedLike(Transformer<double> model, JToken reference)
    {
        Same(new[] { (double)Get(reference, "loss") }, new[] { model.GetLastLoss() }, "loss");
        var updated = Get(reference, "updated");
        foreach (var (name, layer) in Leaves(model)) Same(Values(updated, name), layer.GetParameters().ToArray(), name);
    }

    // ---- Tokens ----

    [Theory]
    [InlineData("pre")]
    [InlineData("post")]
    public void TokenProbabilities_MatchTorch(string name) =>
        Same(Values(Get(Fixture.Value, name), "probabilities"), TokenModel(name).Predict(Source(name), Given(name)).ToArray(), name);

    [Theory]
    [InlineData("pre")]
    [InlineData("post")]
    public void OneStep_MatchesTorch(string name)
    {
        var model = TokenModel(name);
        model.Train(Source(name), Target(name));
        TrainedLike(model, Get(Fixture.Value, name));
    }

    [Fact]
    public void ALossOverScores_TakesTheStepOfTheLossOverProbabilities()
    {
        var scores = TokenModel("pre", loss: new CrossEntropyWithLogitsLoss<double>());
        var probabilities = TokenModel("pre", loss: new CategoricalCrossEntropyLoss<double>());
        Same(probabilities.Predict(Source(), Given()).ToArray(), scores.Predict(Source(), Given()).ToArray(), "prediction");
        foreach (var model in new[] { scores, probabilities }) model.Train(Source(), Target());
        Same(new[] { probabilities.GetLastLoss() }, new[] { scores.GetLastLoss() }, "loss");
        Same(probabilities.GetParameters().ToArray(), scores.GetParameters().ToArray(), "updated");
    }

    [Fact]
    public void OneHotTargets_AnExplicitDecoderInput_AndCheckpointing_TakeTheSameStep()
    {
        var reference = Get(Fixture.Value, "pre");
        int vocabulary = (int)Get(reference, "vocabulary");
        var oneHot = new Tensor<double>(new[] { 2, 5, vocabulary });
        for (int i = 0; i < 10; i++) oneHot[i / 5, i % 5, (int)Target()[i]] = 1;

        var rows = TokenModel("pre");
        rows.Train(Source(), oneHot);
        TrainedLike(rows, reference);

        var given = TokenModel("pre");
        given.Train(Source(), Given(), Target());
        TrainedLike(given, reference);

        var checkpointed = TokenModel("pre");
        checkpointed.SetGradientCheckpointingSegmentSize(2);
        checkpointed.Train(Source(), Target());
        TrainedLike(checkpointed, reference);
    }

    [Theory]
    [InlineData("pre")]
    [InlineData("post")]
    public void WrittenTargets_MatchTorch(string name)
    {
        var expected = ((JArray)Get(Get(Fixture.Value, name), "greedy")).Select(row => row.Select(id => (int)id).ToArray()).ToArray();
        var model = TokenModel(name);

        var written = model.GenerateTokens(Source(name));
        Assert.Equal(expected.Length, written.Count);
        for (int row = 0; row < expected.Length; row++) Assert.Equal(expected[row], written[row]);

        // Predict writes the same tokens and returns each step's probabilities; a finished row goes on with padding.
        var probabilities = model.Predict(Source(name));
        int vocabulary = (int)Get(Get(Fixture.Value, name), "vocabulary");
        Assert.Equal(new[] { 2, 6, vocabulary }, probabilities.Shape.ToArray());
        for (int row = 0; row < 2; row++)
        {
            var ids = Enumerable.Range(0, 6).Select(step => Enumerable.Range(0, vocabulary).OrderByDescending(id => probabilities[row, step, id]).First()).ToArray();
            var full = expected[row].Concat(expected[row].Length < 6 ? new[] { End } : Array.Empty<int>()).ToList();
            while (full.Count < 6) full.Add(Pad);
            Assert.Equal(full, ids);
        }
    }

    [Fact]
    public void Beams_FindALikelierTarget_AndSamplingRepeatsWithItsSeed()
    {
        var model = TokenModel("pre");
        double Score(int[] tokens)
        {
            var target = tokens.Length < 6 ? tokens.Append(End).ToArray() : tokens;
            var given = new[] { Start }.Concat(target.Take(target.Length - 1)).Select(id => (double)id).ToArray();
            var source = new Tensor<double>(Source().ToArray().Take(5).ToArray(), new[] { 1, 5 });
            var probabilities = model.Predict(source, new Tensor<double>(given, new[] { 1, given.Length }));
            return target.Select((id, step) => Math.Log(probabilities[0, step, id])).Sum();
        }
        var greedy = model.GenerateTokens(Source())[0];
        // Every hypothesis of length n survives with this many beams at a length penalty of 0, so none can be likelier.
        var best = model.GenerateTokens(Source(), new TextGenerationOptions { BeamCount = 16, LengthPenalty = 0 })[0];
        Assert.True(Score(best) >= Score(greedy) - 1e-12, $"{Score(best)} < {Score(greedy)}");

        var sampled = new TextGenerationOptions { Sample = true, Temperature = 2, Seed = 5 };
        Assert.Equal(model.GenerateTokens(Source(), sampled), model.GenerateTokens(Source(), sampled));
        Assert.All(model.GenerateTokens(Source(), new TextGenerationOptions { MaxNewTokens = 2 }), row => Assert.True(row.Length <= 2));
        Assert.Throws<ArgumentException>(() => model.GenerateTokens(Source(), new TextGenerationOptions { StopSequences = new[] { "x" } }));
    }

    [Fact]
    public void Temperature_SharpensPredictions_AndLeavesTrainingAlone()
    {
        var expected = Values(Get(Fixture.Value, "pre"), "probabilities");
        int vocabulary = (int)Get(Get(Fixture.Value, "pre"), "vocabulary");
        var sharpened = new double[expected.Length];
        for (int row = 0; row < expected.Length; row += vocabulary)
        {
            var powers = expected.Skip(row).Take(vocabulary).Select(p => p * p).ToArray();
            for (int i = 0; i < vocabulary; i++) sharpened[row + i] = powers[i] / powers.Sum();
        }
        var model = TokenModel("pre", temperature: 0.5);
        Same(sharpened, model.Predict(Source(), Given()).ToArray(), "sharpened");
        model.Train(Source(), Target());
        TrainedLike(model, Get(Fixture.Value, "pre"));
    }

    [Theory]
    [InlineData("pre")]
    [InlineData("post")]
    public void SavedLoadedAndCloned_PredictTheSame(string name)
    {
        var model = TokenModel(name);
        model.Train(Source(name), Target(name));
        var expected = model.Predict(Source(name), Given(name)).ToArray();
        var written = model.GenerateTokens(Source(name));

        var loaded = TokenModel(name, load: false);
        loaded.Deserialize(model.Serialize());
        var clone = (Transformer<double>)model.Clone();
        foreach (var copy in new[] { loaded, clone })
        {
            Assert.Equal(expected, copy.Predict(Source(name), Given(name)).ToArray());
            Assert.Equal(written, copy.GenerateTokens(Source(name)));
        }

        // A tied table must still be one table: another step moves the copy exactly as the model.
        model.Train(Source(name), Target(name));
        clone.Train(Source(name), Target(name));
        Same(model.Predict(Source(name), Given(name)).ToArray(), clone.Predict(Source(name), Given(name)).ToArray(), "after a second step", 1e-12);
    }

    // ---- Numbers ----

    [Fact]
    public void Numbers_MatchTorch()
    {
        var reference = Get(Fixture.Value, "numbers");
        var source = Numbers("source", 5, 3);
        var target = Numbers("target", 4, 2);
        var given = new Tensor<double>(new[] { 2, 4, 2 });
        for (int row = 0; row < 2; row++)
            for (int step = 1; step < 4; step++)
                for (int i = 0; i < 2; i++) given[row, step, i] = target[row, step - 1, i];

        var model = NumberModel();
        Same(Values(reference, "values"), model.Predict(source, given).ToArray(), "values");
        var written = model.Predict(source);
        Assert.Equal(new[] { 2, 6, 2 }, written.Shape.ToArray());
        Same(Values(reference, "written"), written.ToArray(), "written");
        Assert.Throws<InvalidOperationException>(() => model.GenerateTokens(source));

        model.Train(source, target);
        TrainedLike(model, reference);
    }

    // ---- One stream with a mask ----

    [Fact]
    public void AttentionMask_MatchesTorch()
    {
        var reference = Get(Fixture.Value, "stream");
        var model = new Transformer<double>(Architecture(NeuralNetworkTaskType.SequenceClassification, 4, 5, 11, decoders: 0), optimizer: PlainStep());
        Load(model, reference);
        var source = Tensor(reference, "source", 2, 4);

        Same(Values(reference, "free"), model.Predict(source).ToArray(), "free");
        model.SetAttentionMask(Tensor(reference, "pairs", 2, 4, 4));
        Same(Values(reference, "paired"), model.Predict(source).ToArray(), "paired");
        model.SetAttentionMask(Tensor(reference, "padding", 2, 4));
        Same(Values(reference, "padded"), model.Predict(source).ToArray(), "padded");

        // The training forward sees the mask as well: its loss is that of the masked predictions.
        var target = new Tensor<double>(new[] { 2, 5 });
        target[0, 1] = target[1, 3] = 1;
        var predicted = Values(reference, "padded");
        model.Train(source, target);
        double Smoothed(int row, int label) => -Enumerable.Range(0, 5).Sum(i => ((i == label ? 0.9 : 0) + 0.02) * Math.Log(predicted[row * 5 + i]));
        Same(new[] { (Smoothed(0, 1) + Smoothed(1, 3)) / 2 }, new[] { model.GetLastLoss() }, "masked loss");

        model.AttentionMask = Tensor(reference, "padding", 4, 2);
        Assert.Throws<InvalidOperationException>(() => model.Predict(source));
        model.AttentionMask = null;
        Assert.Throws<InvalidOperationException>(() => model.Predict(source, source));
    }

    // ---- Heads and options ----

    [Fact]
    public void IndependentLabels_GetASigmoid()
    {
        foreach (var (task, outputs) in new[] { (NeuralNetworkTaskType.MultiLabelClassification, 4), (NeuralNetworkTaskType.BinaryClassification, 1) })
        {
            var model = new Transformer<double>(Architecture(task, 5, outputs, 11, decoders: 0));
            var values = model.Predict(Source()).ToArray();
            Assert.All(values, p => Assert.InRange(p, 1e-6, 1 - 1e-6));
            Assert.NotEqual(1.0, values.Take(outputs).Sum(), 6);
        }
    }

    public static IEnumerable<object[]> WrongOptions() => new[]
    {
        new object[] { new TransformerOptions { LayerNormEpsilon = 0 }, nameof(TransformerOptions.LayerNormEpsilon) },
        new object[] { new TransformerOptions { ShareEmbeddings = true }, nameof(TransformerOptions.ShareEmbeddings) },
        new object[] { new TransformerOptions { PadTokenId = 9 }, nameof(TransformerOptions.PadTokenId) },
        new object[] { new TransformerOptions { DecoderStartTokenId = -1 }, nameof(TransformerOptions.DecoderStartTokenId) },
        new object[] { new TransformerOptions { EndTokenId = 2, PadTokenId = 2 }, nameof(TransformerOptions.PadTokenId) },
        new object[] { new TransformerOptions { MaxTargetLength = 0 }, nameof(TransformerOptions.MaxTargetLength) },
        new object[] { new TransformerOptions { MaxGradNorm = -1 }, nameof(TransformerOptions.MaxGradNorm) },
    };

    [Theory]
    [MemberData(nameof(WrongOptions))]
    public void WrongOptions_AreNamed(TransformerOptions options, string name) =>
        Assert.Contains(name, Assert.Throws<ArgumentException>(() => TokenModel("pre", options: options, load: false)).Message);

    [Fact]
    public void OptionsWithoutEffect_AreRefused()
    {
        var oneStream = Architecture(NeuralNetworkTaskType.TextGeneration, 5, 11, 11);
        Assert.Contains(nameof(TransformerOptions.EndTokenId),
            Assert.Throws<ArgumentException>(() => new Transformer<double>(oneStream, options: new TransformerOptions { EndTokenId = 2 })).Message);
        Assert.Contains("Temperature", Assert.Throws<ArgumentException>(
            () => new Transformer<double>(Architecture(NeuralNetworkTaskType.Regression, 5, 1, 11, decoders: 0, temperature: 0.5))).Message);
        Assert.Throws<InvalidOperationException>(() => new Transformer<double>(oneStream).GenerateTokens(Source()));
    }

    [Fact]
    public void MaxTargetLength_AndMaxGradNorm_TakeEffect()
    {
        var options = Options("pre");
        options.MaxTargetLength = 3;
        options.EndTokenId = null;
        options.MaxGradNorm = 1e-3;
        var model = TokenModel("pre", options: options);
        Assert.Equal(3, model.Predict(Source()).Shape[1]);
        var before = model.GetParameters();
        model.Train(Source(), Target());
        var after = model.GetParameters();
        double norm = Math.Sqrt(Enumerable.Range(0, before.Length).Sum(i => (after[i] - before[i]) * (after[i] - before[i])));
        Assert.InRange(norm, 0.99 * 0.05e-3, 1.01 * 0.05e-3);
    }

    // ---- Through the builder ----

    [Fact(Timeout = 120000)]
    public async Task Builder_TeachesItToReverseASequence()
    {
        var random = new Random(7);
        const int rows = 64;
        var sources = new Tensor<double>(new[] { rows, 3 });
        var targets = new Tensor<double>(new[] { rows, 4 });
        for (int row = 0; row < rows; row++)
        {
            for (int i = 0; i < 3; i++) sources[row, i] = random.Next(3, 7);
            for (int i = 0; i < 3; i++) targets[row, i] = sources[row, 2 - i];
            targets[row, 3] = End;
        }
        var architecture = new TransformerArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Translation, 1, 1, 2, 16, 32,
            inputSize: 3, outputSize: 7, dropoutRate: 0, maxSequenceLength: 4, vocabularySize: 7, randomSeed: 11);
        var options = new TransformerOptions { DecoderStartTokenId = Start, EndTokenId = End, PadTokenId = Pad };
        var model = new Transformer<double>(architecture, options: options);
        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(model)
            .ConfigureOptimizer(new AdamOptimizer<double, Tensor<double>, Tensor<double>>(null, new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>>
            {
                InitialLearningRate = 5e-3, MaxIterations = 60, BatchSize = 16,
            }))
            .ConfigureDataLoader(AiDotNet.Data.Loaders.DataLoaders.FromTensors(sources, targets))
            .BuildAsync();

        var probabilities = result.Predict(sources);
        int right = 0;
        for (int row = 0; row < rows; row++)
            for (int step = 0; step < 4; step++)
                if (Enumerable.Range(0, 7).OrderByDescending(id => probabilities[row, step, id]).First() == (int)targets[row, step]) right++;
        Assert.True(right > 0.95 * rows * 4, $"{right} of {rows * 4} tokens are right.");
    }
}
