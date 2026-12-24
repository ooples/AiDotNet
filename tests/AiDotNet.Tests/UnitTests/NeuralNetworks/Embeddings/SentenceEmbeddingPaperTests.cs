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
using static AiDotNet.Tests.UnitTests.NeuralNetworks.Embeddings.SentenceEmbeddingReference;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks.Embeddings;

/// <summary>
/// The sentence embedding models against the official code: the embeddings of a loaded checkpoint, the training loss, and the
/// embeddings after one step of plain gradient descent (tools/reference-data/sentence_embedding_reference.py).
/// </summary>
internal static class SentenceEmbeddingReference
{
    private const double Tolerance = 1e-7;
    internal const int Vocabulary = 24, Width = 8, Length = 7;

    private static readonly Lazy<JObject> Cases = new(() => JObject.Parse(File.ReadAllText(Path.Combine(
        AppContext.BaseDirectory, "UnitTests", "NeuralNetworks", "Embeddings", "ReferenceData", "sentence-embeddings.json"))));

    internal static TOptions Small<TOptions>(TOptions options, bool normalize = false) where TOptions : TransformerEmbeddingOptions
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

    internal static NeuralNetworkArchitecture<double> Architecture(int width)
        => new(inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.Regression, inputSize: Width, outputSize: width);

    internal static void Check<TOptions>(string name, TOptions options,
        Func<TOptions, IGradientBasedOptimizer<double, Tensor<double>, Tensor<double>>, TransformerEmbeddingNetwork<double>> create, bool trains = true)
        where TOptions : TransformerEmbeddingOptions
    {
        var cases = (JObject)Need(Cases.Value["cases"]);
        var data = (JObject)Need(cases[name]);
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

        byte[] text = System.Text.Encoding.UTF8.GetBytes(header.ToString(Newtonsoft.Json.Formatting.None));
        using var file = File.Create(path);
        file.Write(BitConverter.GetBytes((long)text.Length), 0, 8);
        file.Write(text, 0, text.Length);
        file.Write(bytes.ToArray(), 0, bytes.Count);
    }
}

/// <summary>TransformerEmbeddingNetwork against the official code (Reimers and Gurevych 2019).</summary>
public class TransformerEmbeddingNetworkPaperTests
{
    [Theory]
    [InlineData("sbert-classification", EmbeddingTrainingObjective.Classification)]
    [InlineData("sbert-cosine", EmbeddingTrainingObjective.CosineRegression)]
    [InlineData("sbert-triplet", EmbeddingTrainingObjective.Triplet)]
    public void MatchesTheOfficialCode(string name, EmbeddingTrainingObjective objective)
        => Check(name, Small(new TransformerEmbeddingOptions { TrainingObjective = objective }), (o, sgd) => new TransformerEmbeddingNetwork<double>(Architecture(Width), o, null, sgd));
}

/// <summary>SimCSE against the official code (Gao et al. 2021).</summary>
public class SimCSEPaperTests
{
    [Theory]
    [InlineData("simcse-supervised", SimCSEType.Supervised)]
    [InlineData("simcse-unsupervised", SimCSEType.Unsupervised)]
    public void MatchesTheOfficialCode(string name, SimCSEType type)
    {
        var options = Small(new SimCSEOptions { Type = type, HardNegativeWeight = 0.7 });
        // Unsupervised SimCSE refuses to train without dropout, and its step depends on the masks drawn; its loss is compared
        // in evaluation mode.
        if (type == SimCSEType.Unsupervised) options.DropoutRate = 0.1;
        Check(name, options, (o, sgd) => new SimCSE<double>(Architecture(Width), o, null, sgd), trains: type == SimCSEType.Supervised);
    }
}

/// <summary>BGE against the official code (Xiao et al. 2024).</summary>
public class BGEPaperTests
{
    [Fact]
    public void MatchesTheOfficialCode() => Check("bge", Small(new BGEOptions()), (o, sgd) => new BGE<double>(Architecture(Width), o, null, sgd));
}

/// <summary>MatryoshkaEmbedding against the official code (Kusupati et al. 2022).</summary>
public class MatryoshkaEmbeddingPaperTests
{
    [Fact]
    public void MatchesTheOfficialCode()
        => Check("matryoshka", Small(new MatryoshkaEmbeddingOptions { NestedDimensions = [2, 4, 8] }),
            (o, sgd) => new MatryoshkaEmbedding<double>(Architecture(Width), o, null, sgd));
}

/// <summary>ColBERT against the official code (Khattab and Zaharia 2020).</summary>
public class ColBERTPaperTests
{
    [Fact]
    public void MatchesTheOfficialCode()
        => Check("colbert", Small(new ColBERTOptions { OutputDimension = 4, MaxQueryLength = Length, MaxDocumentLength = Length, MaskTokenId = 4, MaskPunctuation = false }, normalize: true),
            (o, sgd) => new ColBERT<double>(Architecture(4), o, null, sgd));
}

/// <summary>SPLADE against the official code (Formal et al. 2021).</summary>
public class SPLADEPaperTests
{
    [Theory]
    [InlineData("splade-sum", SpladePooling.Sum)]
    [InlineData("splade-max", SpladePooling.Max)]
    public void MatchesTheOfficialCode(string name, SpladePooling pooling)
        => Check(name, Small(new SPLADEOptions { Pooling = pooling, QuerySparsityWeight = 0.01, DocumentSparsityWeight = 0.02, SparsityWarmupSteps = 0 }),
            (o, sgd) => new SPLADE<double>(Architecture(Vocabulary), o, null, sgd));
}

/// <summary>SGPT against the official code (Muennighoff 2022).</summary>
public class SGPTPaperTests
{
    [Fact]
    public void MatchesTheOfficialCode()
        => Check("sgpt", Small(new SGPTOptions { LocalAttentionWindow = 3, PadTokenId = 0 }), (o, sgd) => new SGPT<double>(Architecture(Width), o, null, sgd));
}

/// <summary>InstructorEmbedding against its training objective (Su et al. 2023, Sec. 2.2).</summary>
public class InstructorEmbeddingPaperTests
{
    [Fact]
    public void PublishedWeights_AreRefusedUntilTheEncoderIsT5()
    {
        // Any readable checkpoint will do: the refusal must not depend on what is in it.
        var error = Assert.Throws<NotSupportedException>(() => Check("bge", new InstructorEmbeddingOptions(),
            (options, optimizer) => new InstructorEmbedding<double>(Architecture(Width), options, optimizer: optimizer)));
        Assert.Contains("T5", error.Message);
    }

    [Fact]
    public void Loss_IsTheTwoWayInBatchLossOverCosineSimilarities()
    {
        var options = Small(new InstructorEmbeddingOptions(), normalize: true);
        var model = new InstructorEmbedding<double>(Architecture(Width), options);
        var ids = new Tensor<double>(Enumerable.Range(0, 2 * 3 * 4).Select(i => (double)(1 + 5 * i % 23)).ToArray(), new[] { 2, 3, 4 });
        var vectors = model.Predict(ids);
        double Similarity(int a, int i, int b, int j) => Enumerable.Range(0, Width).Sum(c => vectors[a, i, c] * vectors[b, j, c]) / options.Temperature;
        double Loss(double own, params double[] others) => Math.Log(1 + others.Sum(other => Math.Exp(other - own)));

        // A query against its match and every hard negative; a match against every query.
        double expected = 0;
        for (int a = 0; a < 2; a++)
        {
            expected += Loss(Similarity(a, 0, a, 1), Similarity(a, 0, 0, 2), Similarity(a, 0, 1, 2)) / 2;
            expected += Loss(Similarity(a, 0, a, 1), Similarity(1 - a, 0, a, 1)) / 2;
        }

        double loss = ((ITrainingObjectiveProvider<double>)model).EvaluateTrainingObjective(ids, new Tensor<double>(new[] { 2, 1 }));
        Assert.Equal(expected, loss, 7);
    }
}
