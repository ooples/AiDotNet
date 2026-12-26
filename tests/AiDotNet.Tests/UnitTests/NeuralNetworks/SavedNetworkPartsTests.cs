using System;
using System.IO;
using System.Linq;
using System.Text;
using System.Threading.Tasks;
using AiDotNet.Diffusion.Conditioning;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.UnitTests.Diffusion.Conditioning;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

/// <summary>A network built from its file has the optional parts it was saved with, or loading says which one is missing.</summary>
public class SavedNetworkPartsTests
{
    private static readonly Vector<double> Predicted = new(new[] { 0.0, 2.0 }), Actual = new(new[] { 0.1, 0.0 });

    private static NeuralNetworkArchitecture<double> Architecture() => new(
        inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.Regression, inputSize: 3, outputSize: 1);

    private static FeedForwardNeuralNetwork<double> Rebuild(FeedForwardNeuralNetwork<double> network)
    {
        using var file = new MemoryStream(network.Serialize(), writable: false);
        return Assert.IsType<FeedForwardNeuralNetwork<double>>(ModelTypeRegistry.CreateInstance<double>(network.GetType(), file));
    }

    [Theory]
    [InlineData(0.3)]
    [InlineData(1.7)]
    public void ALossWithItsOwnSetting_ComesBackWithIt(double delta)
    {
        using var network = new FeedForwardNeuralNetwork<double>(Architecture(), lossFunction: new HuberLoss<double>(delta));
        using var rebuilt = Rebuild(network);
        Assert.IsType<HuberLoss<double>>(rebuilt.DefaultLossFunction);
        Assert.Equal(network.DefaultLossFunction.CalculateLoss(Predicted, Actual), rebuilt.DefaultLossFunction.CalculateLoss(Predicted, Actual), 12);
    }

    /// <summary>Training with class numbers as targets leaves the rank and the class count in the loss. They are not settings.</summary>
    [Theory]
    [InlineData(null)]
    [InlineData(1)]
    public void ALossThatHasSeenClassNumbers_ComesBack(int? classAxis)
    {
        var loss = classAxis is { } axis ? new CrossEntropyWithLogitsLoss<double>(axis) : new CrossEntropyWithLogitsLoss<double>();
        using var network = new FeedForwardNeuralNetwork<double>(Architecture(), lossFunction: loss);
        var logits = new Tensor<double>(new[] { 2, 3 }, new Vector<double>(new[] { 0.1, 0.7, -0.4, 1.2, 0.3, 0.5 }));
        var labels = new Tensor<double>(new[] { 2 }, new Vector<double>(new[] { 1.0, 0.0 }));
        double before = loss.ComputeTapeLoss(logits, labels)[0];

        using var rebuilt = Rebuild(network);
        var restored = Assert.IsType<CrossEntropyWithLogitsLoss<double>>(rebuilt.DefaultLossFunction);
        Assert.Equal(classAxis, restored.ClassAxis);
        Assert.Equal(before, restored.ComputeTapeLoss(logits, labels)[0], 12);
    }

    [Fact]
    public void ASparseLossThatHasSeenClassNumbers_ComesBack()
    {
        var loss = new SparseCategoricalCrossEntropyLoss<double>();
        using var network = new FeedForwardNeuralNetwork<double>(Architecture(), lossFunction: loss);
        var scores = new Tensor<double>(new[] { 2, 3 }, new Vector<double>(new[] { 0.2, 0.5, 0.3, 0.6, 0.1, 0.3 }));
        var labels = new Tensor<double>(new[] { 2 }, new Vector<double>(new[] { 1.0, 0.0 }));
        double before = loss.ComputeTapeLoss(scores, labels)[0];

        using var rebuilt = Rebuild(network);
        var restored = Assert.IsType<SparseCategoricalCrossEntropyLoss<double>>(rebuilt.DefaultLossFunction);
        Assert.Equal(before, restored.ComputeTapeLoss(scores, labels)[0], 12);
    }

    [Fact]
    public void ASpectrogramLossThatHasBeenUsed_KeepsItsFrameSizes()
    {
        var loss = new MultiResolutionStftLoss<double>(new[] { 16, 32 });
        using var network = new FeedForwardNeuralNetwork<double>(Architecture(), lossFunction: loss);
        var played = new Tensor<double>(new[] { 1, 96 }, new Vector<double>(Enumerable.Range(0, 96).Select(i => Math.Sin(0.3 * i)).ToArray()));
        var wanted = new Tensor<double>(new[] { 1, 96 }, new Vector<double>(Enumerable.Range(0, 96).Select(i => Math.Cos(0.2 * i)).ToArray()));
        double before = loss.ComputeTapeLoss(played, wanted)[0];

        using var rebuilt = Rebuild(network);
        var restored = Assert.IsType<MultiResolutionStftLoss<double>>(rebuilt.DefaultLossFunction);
        Assert.Equal(before, restored.ComputeTapeLoss(played, wanted)[0], 12);
    }

    [Fact]
    public void ALossAFileCannotHold_IsNamed()
    {
        using var network = new FeedForwardNeuralNetwork<double>(Architecture(), lossFunction: new WeightedLoss(_ => 2));
        var error = Assert.Throws<InvalidOperationException>(() => Rebuild(network));
        Assert.Contains("lossFunction", error.Message, StringComparison.Ordinal);
        Assert.Contains("which a file cannot hold", error.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void TheDefaultLoss_IsLeftToTheConstructor()
    {
        using var network = new FeedForwardNeuralNetwork<double>(Architecture());
        using var rebuilt = Rebuild(network);
        Assert.IsType(network.DefaultLossFunction.GetType(), rebuilt.DefaultLossFunction);
    }

    [Fact(Timeout = 120000)]
    public async Task AResultFileOfAnEarlierRelease_StillLoads()
    {
        var x = new Tensor<double>(new[] { 12, 3 }, new Vector<double>(Enumerable.Range(0, 36).Select(i => Math.Sin(0.7 * i)).ToArray()));
        var y = new Tensor<double>(new[] { 12, 1 }, new Vector<double>(Enumerable.Range(0, 12).Select(i => i % 2 * 1.0).ToArray()));
        using var network = new FeedForwardNeuralNetwork<double>(Architecture());
        using var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(network)
            .ConfigureDataLoader(AiDotNet.Data.Loaders.DataLoaders.FromTensors(x, y))
            .ConfigureOptimizer(new AdamWOptimizer<double, Tensor<double>, Tensor<double>>(network,
                new AdamWOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 1e-2, MaxIterations = 3, BatchSize = 4 }))
            .BuildAsync();
        var type = result.Model!.GetType();
        string path = Path.Combine(Path.GetTempPath(), Guid.NewGuid().ToString("N") + ".aimodel");
        try
        {
            result.SaveModel(path);
            // Earlier releases described the network itself where its type is named now.
            var file = JObject.Parse(System.Text.Encoding.UTF8.GetString(CompressionHelper.DecompressIfNeeded(File.ReadAllBytes(path))));
            var best = Assert.IsType<JObject>(file.SelectToken("OptimizationResult.BestSolution"));
            Assert.Contains("SavedNetworkReference", best["$type"]?.ToString() ?? string.Empty, StringComparison.Ordinal);
            best.Replace(new JObject { ["$type"] = $"{type.FullName}, {type.Assembly.GetName().Name}", ["SupportsTraining"] = true });
            File.WriteAllText(path, file.ToString());

            using var loaded = AiModelResult<double, Tensor<double>, Tensor<double>>.LoadModel(
                path, _ => new FeedForwardNeuralNetwork<double>(Architecture()));
            var expected = result.Predict(x);
            var actual = loaded.Predict(x);
            for (int i = 0; i < expected.Length; i++) Assert.Equal(expected.GetFlat(i), actual.GetFlat(i), 10);
        }
        finally
        {
            File.Delete(path);
        }
    }

    private sealed class WeightedLoss : LossFunctionBase<double>
    {
        private readonly Func<int, double> _weight;

        public WeightedLoss(Func<int, double> weight) => _weight = weight;

        public override double CalculateLoss(Vector<double> predicted, Vector<double> actual)
        {
            double sum = 0;
            for (int i = 0; i < predicted.Length; i++) sum += _weight(i) * Math.Abs(predicted[i] - actual[i]);
            return sum;
        }

        public override Tensor<double> ComputeTapeLoss(Tensor<double> predicted, Tensor<double> target) => predicted;
    }

    // Loading must not depend on the published files, which may have moved since: the saved state has every weight.
    [Theory(Timeout = 120000)]
    [InlineData("clip_quick")]
    [InlineData("t5_v11")]
    public async Task AnEncoderWithPublishedWeights_LoadsWithoutThem(string name)
    {
        await Task.Yield();
        using var reference = new TextEncoderReference(name);
        var source = reference.Checkpoint();
        TextConditioningBase<double> Create() => name == "clip_quick"
            ? new CLIPTextConditioner<double>(options: new CLIPTextConditionerOptions { Pretrained = source })
            : new T5TextConditioner<double>(options: new T5TextConditionerOptions { Pretrained = source });
        // The tokenizer is not in the saved file, so it stays in the directory.
        string[] special = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"];
        string[] words = [.. special, "a", "cat", "dog", "on", "the", "mat", "sun", "sea", "red", "blue", "sky"];
        File.WriteAllText(Path.Combine(source.Locator, "tokenizer.json"), new JObject
        {
            ["added_tokens"] = new JArray(special.Select((word, id) => new JObject { ["id"] = id, ["content"] = word, ["special"] = true })),
            ["model"] = new JObject
            {
                ["type"] = "WordPiece",
                ["unk_token"] = "[UNK]",
                ["continuing_subword_prefix"] = "##",
                ["vocab"] = new JObject(words.Select((word, id) => new JProperty(word, id))),
            },
        }.ToString());
        File.WriteAllText(Path.Combine(source.Locator, "tokenizer_config.json"), "{}");
        using var network = Create();
        var bytes = network.Serialize();
        File.Delete(Path.Combine(source.Locator, "model.safetensors"));
        File.Delete(Path.Combine(source.Locator, "config.json"));
        Assert.ThrowsAny<IOException>(() => Create());

        using var file = new MemoryStream(bytes, writable: false);
        using var rebuilt = Assert.IsAssignableFrom<TextConditioningBase<double>>(ModelTypeRegistry.CreateInstance<double>(network.GetType(), file));
        rebuilt.Deserialize(bytes);
        var encoded = rebuilt.EncodeText(reference.Ids);
        TextEncoderReference.Same(TextEncoderReference.Values(reference.Case, "output"), encoded, "encoding");
        if (network.ProducesPooledOutput)
            Assert.Equal(network.GetPooledEmbedding(network.EncodeText(reference.Ids)).ToArray(), rebuilt.GetPooledEmbedding(encoded).ToArray());
        Assert.False(CloneEngine.IsRebuildingModel);
    }

    private static byte[] Record(Action<BinaryWriter> value)
    {
        using var buffer = new MemoryStream();
        using var writer = new BinaryWriter(buffer);
        writer.Write((byte)1);
        writer.Write(1);
        writer.Write("loss");
        writer.Write("_loss");
        value(writer);
        return buffer.ToArray();
    }

    private static object? Read(byte[] record)
    {
        using var reader = new BinaryReader(new MemoryStream(record, writable: false));
        return CloneEngine.ReadConstruction(reader, typeof(PartOwner));
    }

    [Fact]
    public void ARecordThatNestsTooDeeply_IsRefused()
    {
        const byte sequence = 6, nothing = 0;
        Assert.Throws<InvalidDataException>(() => Read(Record(writer =>
        {
            for (int i = 0; i < 100000; i++)
            {
                writer.Write(sequence);
                writer.Write(1);
            }
            writer.Write(nothing);
        })));
    }

    [Fact]
    public void APartThatCannotBeRestored_LeavesNoInstanceUndisposed()
    {
        const byte component = 9;
        PartOwner.Open = 0;
        var error = Assert.Throws<InvalidOperationException>(() => Read(Record(writer =>
        {
            writer.Write(component);
            writer.Write(typeof(WeightedLoss).AssemblyQualifiedName ?? string.Empty);
            writer.Write(0);
        })));
        Assert.Contains("which a file cannot hold", error.Message, StringComparison.Ordinal);
        Assert.Equal(0, PartOwner.Open);
        Assert.True(PartOwner.Created > 0);
    }

    [Fact]
    public void ASparseLossFromAnOlderFile_LeavesOutWhatItOnlyRemembered()
    {
        const byte integer = 3, component = 9;
        var remembered = new[] { ("_lastValidatedClasses", 3L), ("_indexTargetPredictedRank", -1L), ("_indexTargetClasses", 0L) };
        using var owner = Assert.IsType<PartOwner>(Read(Record(writer =>
        {
            writer.Write(component);
            writer.Write(typeof(SparseCategoricalCrossEntropyLoss<double>).AssemblyQualifiedName ?? string.Empty);
            writer.Write(remembered.Length);
            foreach (var (name, value) in remembered)
            {
                writer.Write(name);
                writer.Write(integer);
                writer.Write(value);
            }
        })));

        var restored = Assert.IsType<SparseCategoricalCrossEntropyLoss<double>>(owner.Loss);
        var scores = new Tensor<double>(new[] { 2, 3 }, new Vector<double>(new[] { 0.2, 0.5, 0.3, 0.6, 0.1, 0.3 }));
        var labels = new Tensor<double>(new[] { 2 }, new Vector<double>(new[] { 1.0, 0.0 }));
        Assert.Equal(new SparseCategoricalCrossEntropyLoss<double>().ComputeTapeLoss(scores, labels)[0], restored.ComputeTapeLoss(scores, labels)[0], 12);
    }

    private sealed class PartOwner : IDisposable
    {
        [ThreadStatic] public static int Open;
        [ThreadStatic] public static int Created;
        private readonly ILossFunction<double> _loss;

        public PartOwner(ILossFunction<double>? loss = null)
        {
            _loss = loss ?? new MeanSquaredErrorLoss<double>();
            Open++;
            Created++;
        }

        public ILossFunction<double> Loss => _loss;

        public void Dispose() => Open--;
    }
}
