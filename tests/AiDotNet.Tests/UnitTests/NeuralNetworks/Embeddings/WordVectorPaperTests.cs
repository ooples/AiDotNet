using System;
using System.IO;
using System.Linq;
using AiDotNet.NeuralNetworks.WordVectors;
using Newtonsoft.Json.Linq;
using Xunit;
using static AiDotNet.Tests.UnitTests.NeuralNetworks.Embeddings.WordVectorReference;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks.Embeddings;

/// <summary>
/// The shared word vector trainers against word2vec.c, fastText, and GloVe's cooccur.c and glove.c
/// (tools/reference-data/word_vector_reference.py).
/// </summary>
internal static class WordVectorReference
{
    private const double Tolerance = 1e-7;

    internal static JObject Fixture(string name)
        => (JObject)Need(JObject.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "UnitTests", "NeuralNetworks", "Embeddings",
            "ReferenceData", "word-vectors.json"))).SelectToken("cases." + name));

    internal static JToken Need(JToken? token) => token ?? throw new InvalidDataException("The fixture lacks a value.");

    internal static double[] Doubles(JObject data, string key) => Need(data[key]).Values<double>().ToArray();

    internal static int[] Ints(JToken? token) => Need(token).Values<int>().ToArray();

    internal static void AssertClose(double[] expected, double[] actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        double worst = expected.Zip(actual, (e, a) => Math.Abs(e - a)).Max();
        Assert.True(worst < Tolerance, $"Largest difference {worst:E2}.");
    }
}

/// <summary>Word2Vec against word2vec.c (Mikolov et al. 2013).</summary>
public class Word2VecPaperTests
{
    [Theory]
    [InlineData("skipgram", false)]
    [InlineData("cbow", true)]
    public void HierarchicalSoftmax_MatchesTheOriginalProgram(string name, bool cbow)
    {
        var data = Fixture(name);
        var vectors = Doubles(data, "start");
        var settings = new WordVectorSettings
        {
            Objective = cbow ? WordVectorObjective.ContinuousBagOfWords : WordVectorObjective.SkipGram,
            Dimension = Need(data["dimension"]).Value<int>(),
            Window = 1,
            NegativeSamples = 0,
            HierarchicalSoftmax = true,
            SubsamplingThreshold = 0,
            Epochs = 1,
            LearningRate = Need(data["rate"]).Value<double>(),
        };

        new WordVectorTrainer(settings, Doubles(data, "counts"), null, vectors).Train(new[] { Ints(data["sentence"]) });

        AssertClose(Doubles(data, "vectors"), vectors);
    }

    [Fact]
    public void NegativeSampling_FollowsTheGradientOfItsLoss()
    {
        // Two words, so the only negative example of a word is the other one, whatever the random draws are.
        var settings = new WordVectorSettings
        {
            Objective = WordVectorObjective.SkipGram, Dimension = 2, Window = 1, NegativeSamples = 1, SubsamplingThreshold = 0,
            Epochs = 1, LearningRate = 0.1,
        };
        var input = new[] { 0.3, -0.2, 0.1, 0.4 };
        var output = new[] { 0.5, 0.1, -0.3, 0.2 };
        var trainer = new WordVectorTrainer(settings, new[] { 1.0, 1.0 }, null, input, output);
        double before = WordVectorTrainer.Evaluate(settings, new[] { 1.0, 1.0 }, null, input, output, new double[0], new[] { new[] { 0, 1 } });
        for (int i = 0; i < 20; i++) trainer.Train(new[] { new[] { 0, 1 } });
        double after = WordVectorTrainer.Evaluate(settings, new[] { 1.0, 1.0 }, null, input, output, new double[0], new[] { new[] { 0, 1 } });
        Assert.True(after < before, $"{before} -> {after}");
    }
}

/// <summary>FastText against the official program (Bojanowski et al. 2017).</summary>
public class FastTextPaperTests
{
    [Fact]
    public void WithCharacterNgrams_MatchesTheOriginalProgram()
    {
        var data = Fixture("fasttext");
        var words = Need(data["words"]).Values<string>().Select(word => word ?? string.Empty).ToArray();
        int buckets = Need(data["buckets"]).Value<int>();
        // The end-of-line word has no n-grams.
        var features = words.Select((word, id) => word == "</s>"
            ? new[] { id }
            : new[] { id }.Concat(WordSubwords.Buckets(word, 3, 6, buckets).Select(bucket => words.Length + bucket)).ToArray()).ToArray();
        var vectors = Doubles(data, "start");
        var settings = new WordVectorSettings
        {
            Objective = WordVectorObjective.SkipGram, Dimension = Need(data["dimension"]).Value<int>(), Window = 1, NegativeSamples = 0,
            HierarchicalSoftmax = true, SubsamplingThreshold = 0, Epochs = 1, LearningRate = Need(data["rate"]).Value<double>(),
            FastTextConvention = true,
        };

        new WordVectorTrainer(settings, Doubles(data, "counts"), features, vectors).Train(new[] { Ints(data["sentence"]) });

        AssertClose(Doubles(data, "vectors"), vectors);
    }
}

/// <summary>GloVe against the official programs (Pennington et al. 2014).</summary>
public class GloVePaperTests
{
    [Fact]
    public void Counts_MatchTheOriginalProgram()
    {
        var data = Fixture("glove");
        int words = Need(data["words"]).Value<int>();

        var counts = GloVeTrainer.Count(new[] { Ints(data["sentence"]) }, words, window: 2, symmetric: true);

        var expected = Need(data["counts"]).ToDictionary(c => Need(c[0]).Value<long>() * words + Need(c[1]).Value<int>(), c => Need(c[2]).Value<double>());
        Assert.Equal(expected.Keys.OrderBy(key => key), counts.Keys);
        AssertClose(counts.Keys.Select(key => expected[key]).ToArray(), counts.Values.ToArray());
    }

    [Fact]
    public void OnePass_MatchesTheOriginalProgram()
    {
        var data = Fixture("glove");
        var weights = Doubles(data, "start");
        var trainer = new GloVeTrainer(new GloVeSettings { Dimension = Need(data["dimension"]).Value<int>(), XMax = 2 },
            Need(data["words"]).Value<int>(), weights);

        // The program visits the counts in the file's order; Train shuffles them, as the separate shuffle program does.
        foreach (var count in Need(data["counts"]))
            trainer.Step(Need(count[0]).Value<int>(), Need(count[1]).Value<int>(), Need(count[2]).Value<double>());

        AssertClose(Doubles(data, "vectors"), weights);
    }
}
