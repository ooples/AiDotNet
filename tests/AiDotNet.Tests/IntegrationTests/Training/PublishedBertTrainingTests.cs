using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using System.Threading.Tasks;
using AiDotNet;
using AiDotNet.Data.Loaders;
using AiDotNet.Enums;
using AiDotNet.ModelLoading.Pretrained;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Builder = AiDotNet.AiModelBuilder<float, AiDotNet.Tensors.LinearAlgebra.Tensor<float>, AiDotNet.Tensors.LinearAlgebra.Tensor<float>>;

namespace AiDotNetTests.IntegrationTests.Training;

/// <summary>The text models that are a plain BERT start from a BERT checkpoint, train their last layer and are saved without the rest.</summary>
public sealed class PublishedBertTrainingTests : IDisposable
{
    private const int Vocabulary = 20;
    private const int Hidden = 8;
    private const int Heads = 2;
    private const int Blocks = 2;
    private const int Intermediate = 16;
    private const int Positions = 12;
    private const int Published = 5;
    private const int Classes = 3;
    private const int Rows = 12;
    private const int Tokens = 6;

    private readonly string _directory = Path.Combine(Path.GetTempPath(), "adn_published_bert_" + Guid.NewGuid().ToString("N"));
    private readonly Dictionary<string, (int[] Shape, float[] Values)> _tensors = Tensors();

    public PublishedBertTrainingTests() => WriteCheckpoint();

    public void Dispose() => Directory.Delete(_directory, recursive: true);

    // The same weights through the BERT that is tested against the reference implementation.
    [Fact]
    public void TheEncoder_GivesTheReferenceBertsHiddenStates()
    {
        var network = Load("BERTNER", null);
        var layers = new List<LayerBase<float>>();
        var reference = new BertNetwork<float>(AiDotNetEngine.Current, layers, new BertConfiguration
        {
            VocabSize = Vocabulary, Hidden = Hidden, Layers = Blocks, Heads = Heads, Intermediate = Intermediate,
            MaxPositions = Positions, Dropout = 0,
        });
        reference.LoadTorchWeights((name, _) => _tensors[name].Values.Select(value => (double)value).ToArray(), "bert.");
        var ids = Ids();
        var idTable = new int[Rows, Tokens];
        for (int r = 0; r < Rows; r++)
            for (int t = 0; t < Tokens; t++) idTable[r, t] = (int)ids[r, t];

        network.SetTrainingMode(false);
        var hidden = ids;
        foreach (var layer in network.Layers.Take(1 + Blocks)) hidden = layer.Forward(hidden);

        AssertClose(reference.Encode(idTable).ToArray(), hidden.ToArray());
    }

    // Without WithOutputClasses the published classifier and its label names are used.
    [Fact]
    public void ThePublishedClassifier_IsUsedUnlessAnotherSizeIsChosen()
    {
        var published = Assert.IsAssignableFrom<AiDotNet.NER.SequenceLabeling.SequenceLabelingNERBase<float>>(Load("BERTNER", null));
        var renewed = Load("BERTNER", Classes);

        var weights = Assert.IsType<DenseLayer<float>>(published.LastLayer).GetWeights();
        Assert.Equal(new[] { Hidden, Published }, weights.Shape.ToArray());
        Assert.Equal(_tensors["classifier.weight"].Values[1], weights[1, 0]);
        Assert.Equal(new[] { "O", "B-LAW", "I-LAW", "B-COURT", "I-COURT" }, published.LabelNames);
        Assert.Equal(Classes, Assert.IsType<DenseLayer<float>>(renewed.LastLayer).GetWeights().Shape[1]);
    }

    [Theory(Timeout = 180000)]
    [InlineData("BERTNER")]
    [InlineData("BLINKNER")]
    [InlineData("ClinicalBERTNER")]
    [InlineData("LegalBERTNER")]
    [InlineData("PubMedBERTNER")]
    [InlineData("SECBertNER")]
    [InlineData("SciBERTNER")]
    [InlineData("TinyBERTNER")]
    [InlineData("SECBERT")]
    public async Task LastLayer_IsTrainedAndSavedWithoutTheEncoder(string architecture)
    {
        bool tagger = architecture != "SECBERT";
        var x = Ids();
        var y = new Tensor<float>(tagger ? new[] { Rows, Tokens } : new[] { Rows, Classes });
        for (int r = 0; r < Rows; r++)
        {
            if (!tagger) y[r, r % Classes] = 1f;
            for (int t = 0; tagger && t < Tokens; t++) y[r, t] = (int)x[r, t] % Classes;
        }

        var before = Load(architecture, Classes);
        var result = await new Builder()
            .ConfigureModel(Source(architecture, Classes))
            .ConfigureOptimizer(new AdamOptimizer<float, Tensor<float>, Tensor<float>>(null,
                new AdamOptimizerOptions<float, Tensor<float>, Tensor<float>>
                {
                    MaxIterations = 2, BatchSize = 4, InitialLearningRate = 0.02, TrainedLayers = TrainedLayerScope.LastLayer,
                }))
            .ConfigureDataLoader(DataLoaders.FromTensors(x, y))
            .BuildAsync();
        var trained = Assert.IsAssignableFrom<NeuralNetworkBase<float>>(result.Model);
        var opened = new Builder().DeserializeModel(result.Serialize());
        var reopened = Assert.IsAssignableFrom<NeuralNetworkBase<float>>(opened.Model);

        Assert.StartsWith(architecture, trained.GetType().Name);
        for (int i = 0; i < trained.Layers.Count; i++)
        {
            var values = trained.Layers[i].GetParameters().ToArray();
            if (!ReferenceEquals(trained.Layers[i], trained.LastLayer)) Assert.Equal(before.Layers[i].GetParameters().ToArray(), values);
            Assert.Equal(values, reopened.Layers[i].GetParameters().ToArray());
        }

        var reference = Assert.IsType<PublishedReference>(result.PublishedWeights);
        Assert.Contains(reference.Layers, layer => layer.Index == 0);
        Assert.Equal(tagger ? new[] { Rows, Tokens } : new[] { Rows, Classes }, result.Predict(x).Shape.ToArray());
        Assert.Equal(result.Predict(x).ToArray(), opened.Predict(x).ToArray());
    }

    private PretrainedSource Source(string architecture, int? classes)
    {
        var source = PretrainedSource.Safetensors(_directory).WithArchitecture(architecture);
        return classes is { } count ? source.WithOutputClasses(count) : source;
    }

    private NeuralNetworkBase<float> Load(string architecture, int? classes)
        => Assert.IsAssignableFrom<NeuralNetworkBase<float>>(PretrainedLoader<float>.Load(Source(architecture, classes)));

    private static void AssertClose(float[] expected, float[] actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++) Assert.InRange(Math.Abs(expected[i] - actual[i]), 0f, 1e-4f);
    }

    private static Tensor<float> Ids()
    {
        var ids = new Tensor<float>(new[] { Rows, Tokens });
        for (int r = 0; r < Rows; r++)
            for (int t = 0; t < Tokens; t++) ids[r, t] = 1 + (r * 5 + t * 3) % (Vocabulary - 1);
        return ids;
    }

    private static Dictionary<string, (int[] Shape, float[] Values)> Tensors()
    {
        var random = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(5);
        var tensors = new Dictionary<string, (int[] Shape, float[] Values)>(StringComparer.Ordinal);
        void Add(string name, params int[] shape)
            => tensors[name] = (shape, Enumerable.Range(0, shape.Aggregate(1, (a, b) => a * b))
                .Select(_ => (float)(random.NextDouble() * 0.6 - 0.3)).ToArray());
        void Linear(string name, int inputs, int outputs)
        {
            Add(name + ".weight", outputs, inputs);
            Add(name + ".bias", outputs);
        }
        void Norm(string name)
        {
            Add(name + ".weight", Hidden);
            Add(name + ".bias", Hidden);
        }

        Add("bert.embeddings.word_embeddings.weight", Vocabulary, Hidden);
        Add("bert.embeddings.position_embeddings.weight", Positions, Hidden);
        Add("bert.embeddings.token_type_embeddings.weight", 2, Hidden);
        Norm("bert.embeddings.LayerNorm");
        for (int i = 0; i < Blocks; i++)
        {
            string n = $"bert.encoder.layer.{i}";
            Linear($"{n}.attention.self.query", Hidden, Hidden);
            Linear($"{n}.attention.self.key", Hidden, Hidden);
            Linear($"{n}.attention.self.value", Hidden, Hidden);
            Linear($"{n}.attention.output.dense", Hidden, Hidden);
            Norm($"{n}.attention.output.LayerNorm");
            Linear($"{n}.intermediate.dense", Hidden, Intermediate);
            Linear($"{n}.output.dense", Intermediate, Hidden);
            Norm($"{n}.output.LayerNorm");
        }

        Linear("bert.pooler.dense", Hidden, Hidden);
        Linear("classifier", Hidden, Published);
        return tensors;
    }

    private void WriteCheckpoint()
    {
        Directory.CreateDirectory(_directory);
        File.WriteAllText(Path.Combine(_directory, "config.json"),
            "{\"architectures\":[\"BertForMaskedLM\"],\"model_type\":\"bert\",\"hidden_act\":\"gelu\",\"layer_norm_eps\":1e-12,"
            + $"\"hidden_size\":{Hidden},\"num_attention_heads\":{Heads},\"intermediate_size\":{Intermediate},"
            + $"\"num_hidden_layers\":{Blocks},\"vocab_size\":{Vocabulary},\"max_position_embeddings\":{Positions},"
            + "\"id2label\":{\"0\":\"O\",\"1\":\"B-LAW\",\"2\":\"I-LAW\",\"3\":\"B-COURT\",\"4\":\"I-COURT\"}}");
        int offset = 0;
        var entries = new List<string>();
        foreach (var tensor in _tensors)
        {
            int end = offset + tensor.Value.Values.Length * sizeof(float);
            entries.Add($"\"{tensor.Key}\":{{\"dtype\":\"F32\",\"shape\":[{string.Join(",", tensor.Value.Shape)}],\"data_offsets\":[{offset},{end}]}}");
            offset = end;
        }

        byte[] header = Encoding.UTF8.GetBytes("{" + string.Join(",", entries) + "}");
        using var writer = new BinaryWriter(File.Create(Path.Combine(_directory, "model.safetensors")));
        writer.Write((long)header.Length);
        writer.Write(header);
        foreach (var tensor in _tensors)
            foreach (float value in tensor.Value.Values) writer.Write(value);
    }
}
