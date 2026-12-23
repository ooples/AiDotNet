using System;
using System.IO;
using System.Linq;
using AiDotNet.NeuralNetworks.WordVectors;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks.Embeddings;

/// <summary>
/// The shared word vector trainers against word2vec.c and GloVe's cooccur.c and glove.c
/// (tools/reference-data/word_vector_reference.py).
/// </summary>
public class WordVectorReferenceTests
{
    private const double Tolerance = 1e-7;

    [Theory]
    [InlineData("word2vec-skipgram", false)]
    [InlineData("word2vec-cbow", true)]
    public void Word2Vec_HierarchicalSoftmax_MatchesTheOriginalProgram(string name, bool cbow)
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
    public void Word2Vec_NegativeSampling_FollowsTheGradientOfItsLoss()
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

    [Fact]
    public void GloVe_Counts_MatchTheOriginalProgram()
    {
        var data = Fixture("glove");
        int words = Need(data["words"]).Value<int>();

        var counts = GloVeTrainer.Count(new[] { Ints(data["sentence"]) }, words, window: 2, symmetric: true);

        var expected = Need(data["counts"]).ToDictionary(c => Need(c[0]).Value<long>() * words + Need(c[1]).Value<int>(), c => Need(c[2]).Value<double>());
        Assert.Equal(expected.Keys.OrderBy(key => key), counts.Keys);
        AssertClose(counts.Keys.Select(key => expected[key]).ToArray(), counts.Values.ToArray());
    }

    [Fact]
    public void GloVe_OnePass_MatchesTheOriginalProgram()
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

    private static JObject Fixture(string name)
        => JObject.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "UnitTests", "NeuralNetworks", "Embeddings", "ReferenceData", name + ".json")));

    private static JToken Need(JToken? token) => token ?? throw new InvalidDataException("The fixture lacks a value.");

    private static double[] Doubles(JObject data, string key) => Need(data[key]).Values<double>().ToArray();

    private static int[] Ints(JToken? token) => Need(token).Values<int>().ToArray();

    private static void AssertClose(double[] expected, double[] actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        double worst = expected.Zip(actual, (e, a) => Math.Abs(e - a)).Max();
        Assert.True(worst < Tolerance, $"Largest difference {worst:E2}.");
    }
}
