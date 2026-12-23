using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Optimizers;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks.Embeddings;

/// <summary>
/// The sentence embedding models against the official code: the embeddings of a loaded checkpoint, the training loss, and the
/// embeddings after one step of plain gradient descent (tools/reference-data/sentence_embedding_reference.py).
/// </summary>
public class SentenceEmbeddingReferenceTests
{
    private const double Tolerance = 1e-7;
    private const int Vocabulary = 24, Width = 8, Length = 7;

    [Theory]
    [InlineData("sbert-classification", EmbeddingTrainingObjective.Classification)]
    [InlineData("sbert-cosine", EmbeddingTrainingObjective.CosineRegression)]
    [InlineData("sbert-triplet", EmbeddingTrainingObjective.Triplet)]
    public void SentenceBert(string name, EmbeddingTrainingObjective objective)
        => Check(name, Small(new TransformerEmbeddingOptions { TrainingObjective = objective }), (o, sgd) => new TransformerEmbeddingNetwork<double>(Architecture(Width), o, null, sgd));

    [Theory]
    [InlineData("simcse-supervised", SimCSEType.Supervised)]
    [InlineData("simcse-unsupervised", SimCSEType.Unsupervised)]
    public void SimCse(string name, SimCSEType type)
    {
        var options = Small(new SimCSEOptions { Type = type, HardNegativeWeight = 0.7 });
        // Unsupervised SimCSE refuses to train without dropout, and its step depends on the masks drawn; its loss is compared
        // in evaluation mode.
        if (type == SimCSEType.Unsupervised) options.DropoutRate = 0.1;
        Check(name, options, (o, sgd) => new SimCSE<double>(Architecture(Width), o, null, sgd), trains: type == SimCSEType.Supervised);
    }

    [Fact]
    public void Bge() => Check("bge", Small(new BGEOptions()), (o, sgd) => new BGE<double>(Architecture(Width), o, null, sgd));

    [Fact]
    public void Matryoshka()
        => Check("matryoshka", Small(new MatryoshkaEmbeddingOptions { NestedDimensions = [2, 4, 8] }),
            (o, sgd) => new MatryoshkaEmbedding<double>(Architecture(Width), o, null, sgd));

    [Fact]
    public void ColBert()
        => Check("colbert", Small(new ColBERTOptions { OutputDimension = 4, MaxQueryLength = Length, MaxDocumentLength = Length, MaskTokenId = 4, MaskPunctuation = false }, normalize: true),
            (o, sgd) => new ColBERT<double>(Architecture(4), o, null, sgd));

    [Theory]
    [InlineData("splade-sum", SpladePooling.Sum)]
    [InlineData("splade-max", SpladePooling.Max)]
    public void Splade(string name, SpladePooling pooling)
        => Check(name, Small(new SPLADEOptions { Pooling = pooling, QuerySparsityWeight = 0.01, DocumentSparsityWeight = 0.02, SparsityWarmupSteps = 0 }),
            (o, sgd) => new SPLADE<double>(Architecture(Vocabulary), o, null, sgd));

    [Fact]
    public void Sgpt()
        => Check("sgpt", Small(new SGPTOptions { LocalAttentionWindow = 3, PadTokenId = 0 }), (o, sgd) => new SGPT<double>(Architecture(Width), o, null, sgd));

    private static TOptions Small<TOptions>(TOptions options, bool normalize = false) where TOptions : TransformerEmbeddingOptions
    {
        options.VocabSize = Vocabulary;
        options.EmbeddingDimension = Width;
        options.NumLayers = 2;
        options.NumHeads = 2;
        options.FeedForwardDim = 12;
        options.MaxPositionEmbeddings = 10;
        options.MaxSequenceLength = 10;
        options.DropoutRate = 0;
        options.NormalizeEmbeddings = normalize;
        // The reference takes the plain gradient step.
        options.MaxGradNorm = 1e9;
        return options;
    }

    private static NeuralNetworkArchitecture<double> Architecture(int width)
        => new(inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.Regression, inputSize: Width, outputSize: width);

    private static void Check<TOptions>(string name, TOptions options,
        Func<TOptions, IGradientBasedOptimizer<double, Tensor<double>, Tensor<double>>, TransformerEmbeddingNetwork<double>> create, bool trains = true)
        where TOptions : TransformerEmbeddingOptions
    {
        var data = JObject.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "UnitTests", "NeuralNetworks", "Embeddings", "ReferenceData", name + ".json")));
        string folder = Path.Combine(Path.GetTempPath(), "aidotnet-embedding-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(folder);
        try
        {
            WriteSafeTensors(Path.Combine(folder, "model.safetensors"), (JObject)Need(data["weights"]));
            options.PretrainedModelPath = folder;
            var sgd = new StochasticGradientDescentOptimizer<double, Tensor<double>, Tensor<double>>(null,
                new StochasticGradientDescentOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = Need(data["rate"]).Value<double>() });
            var model = create(options, sgd);
            if (data["head"] is JArray head) SetClassifier(model, head.Values<double>().ToArray());

            int[] shape = Need(data["shape"]).Values<int>().ToArray();
            var ids = new Tensor<double>(Need(data["ids"]).Values<double>().ToArray(), shape);
            var rows = new Tensor<double>(ids.ToArray(), new[] { ids.Length / Length, Length });
            var target = data["target"] is JArray values
                ? new Tensor<double>(values.Values<double>().ToArray(), new[] { shape[0], 1 })
                : new Tensor<double>(new[] { shape[0], 1 });

            AssertClose(data, "embeddings", model.Predict(rows));
            double loss = ((ITrainingObjectiveProvider<double>)model).EvaluateTrainingObjective(ids, target);
            Assert.True(Math.Abs(Need(data["loss"]).Value<double>() - loss) < Tolerance, $"loss {loss}, reference {data["loss"]}");
            if (!trains) return;

            model.Train(ids, target);
            AssertClose(data, "after", model.Predict(rows));
        }
        finally
        {
            Directory.Delete(folder, recursive: true);
        }
    }

    private static JToken Need(JToken? token) => token ?? throw new InvalidDataException("The fixture lacks a value.");

    private static void AssertClose(JObject data, string key, Tensor<double> actual)
    {
        var expected = Need(data[key]).Values<double>().ToArray();
        var values = actual.ToArray();
        Assert.Equal(expected.Length, values.Length);
        double worst = expected.Zip(values, (e, v) => Math.Abs(e - v)).Max();
        Assert.True(worst < Tolerance, $"{key}: largest difference {worst:E2}");
    }

    /// <summary>The checkpoint has no classifier; torch stores it [classes, features], the layer [features, classes].</summary>
    private static void SetClassifier(TransformerEmbeddingNetwork<double> model, double[] weight)
    {
        var layer = Assert.IsType<DenseLayer<double>>(model.Layers[model.Layers.Count - 1]);
        const int classes = 3, features = 3 * Width;
        var turned = new double[weight.Length];
        for (int c = 0; c < classes; c++)
        {
            for (int f = 0; f < features; f++) turned[f * classes + c] = weight[c * features + f];
        }

        layer.SetParameters(new Vector<double>(turned));
    }

    private static void WriteSafeTensors(string path, JObject weights)
    {
        var header = new JObject();
        var bytes = new List<byte>();
        foreach (var pair in weights)
        {
            var entry = Need(pair.Value);
            int start = bytes.Count;
            foreach (float value in Need(entry["values"]).Values<float>()) bytes.AddRange(BitConverter.GetBytes(value));
            header[pair.Key] = new JObject
            {
                ["dtype"] = "F32",
                ["shape"] = Need(entry["shape"]).DeepClone(),
                ["data_offsets"] = new JArray(start, bytes.Count),
            };
        }

        byte[] text = Encoding.UTF8.GetBytes(header.ToString(Newtonsoft.Json.Formatting.None));
        using var file = File.Create(path);
        file.Write(BitConverter.GetBytes((long)text.Length), 0, 8);
        file.Write(text, 0, text.Length);
        file.Write(bytes.ToArray(), 0, bytes.Count);
    }
}
