using System;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet;
using AiDotNet.Data.Loaders;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Inputs;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

/// <summary>
/// Word2Vec, FastText and GloVe train their published objectives (#2982 item 16). The updates themselves are compared with the
/// original programs in <see cref="Embeddings.WordVectorReferenceTests"/>.
/// </summary>
public class WordEmbeddingObjectiveTests
{
    private const int Vocabulary = 8, Dimension = 4, Sentences = 40, Length = 6;

    private static NeuralNetworkArchitecture<double> Architecture() => new(
        InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: Length, outputSize: Dimension);

    /// <summary>Words come in fixed pairs (0,1), (2,3), ...: a strongly structured corpus.</summary>
    private static Tensor<double> PairedCorpus(int seed = 2982)
    {
        var random = new Random(seed);
        var ids = new double[Sentences * Length];
        for (int i = 0; i < ids.Length; i += 2)
        {
            int pair = random.Next(Vocabulary / 2);
            ids[i] = 2 * pair;
            ids[i + 1] = 2 * pair + 1;
        }

        return new Tensor<double>(ids, new[] { Sentences, Length });
    }

    private static Word2Vec<double> Word2Vec(Word2VecType type, Action<Word2VecOptions>? change = null)
    {
        var options = new Word2VecOptions
        {
            VocabSize = Vocabulary, EmbeddingDimension = Dimension, WindowSize = 2, Type = type, Epochs = 30, LearningRate = 0.1,
            SubsamplingThreshold = 0, Seed = 5,
        };
        change?.Invoke(options);
        return new Word2Vec<double>(Architecture(), options);
    }

    private static double Objective(object model, Tensor<double> corpus)
        => ((ITrainingObjectiveProvider<double>)model).EvaluateTrainingObjective(corpus, Unused());

    private static Tensor<double> Unused() => new(new[] { Sentences, Length, Dimension });

    [Theory]
    [InlineData(Word2VecType.SkipGram, false)]
    [InlineData(Word2VecType.SkipGram, true)]
    [InlineData(Word2VecType.CBOW, false)]
    [InlineData(Word2VecType.CBOW, true)]
    public void Word2Vec_Training_LowersItsObjective(Word2VecType type, bool hierarchical)
    {
        var corpus = PairedCorpus();
        var model = Word2Vec(type, options =>
        {
            options.UseHierarchicalSoftmax = hierarchical;
            if (hierarchical) options.NegativeSamples = 0;
        });
        double before = Objective(model, corpus);
        model.Train(corpus, Unused());
        double after = Objective(model, corpus);
        Assert.True(after < 0.9 * before, $"{before} -> {after}");
    }

    [Fact]
    public void Word2Vec_EveryTrainingOptionChangesTheResult()
    {
        Vector<double> Trained(Word2VecType type, Action<Word2VecOptions>? change = null)
        {
            var model = Word2Vec(type, change);
            model.SetParameters(new Vector<double>(Enumerable.Range(0, checked((int)model.ParameterCount)).Select(k => 0.5 * Math.Sin(0.37 * k + 0.11)).ToArray()));
            model.Train(PairedCorpus(), Unused());
            return model.Predict(new Tensor<double>(new double[] { 0, 1, 2, 3 }, new[] { 4 })).ToVector();
        }

        var usual = Trained(Word2VecType.SkipGram);
        Assert.Equal(0.0, MaxAbsDiff(usual, Trained(Word2VecType.SkipGram)));
        Assert.True(MaxAbsDiff(usual, Trained(Word2VecType.CBOW)) > 1e-6, "Type");
        Assert.True(MaxAbsDiff(usual, Trained(Word2VecType.SkipGram, o => o.WindowSize = 4)) > 1e-6, "WindowSize");
        Assert.True(MaxAbsDiff(usual, Trained(Word2VecType.SkipGram, o => o.UseDynamicWindow = false)) > 1e-6, "UseDynamicWindow");
        Assert.True(MaxAbsDiff(usual, Trained(Word2VecType.SkipGram, o => o.NegativeSamples = 2)) > 1e-6, "NegativeSamples");
        Assert.True(MaxAbsDiff(usual, Trained(Word2VecType.SkipGram, o => o.SubsamplingThreshold = 1e-3)) > 1e-6, "SubsamplingThreshold");
        Assert.True(MaxAbsDiff(usual, Trained(Word2VecType.SkipGram, o => o.LearningRate = 0.05)) > 1e-6, "LearningRate");
        Assert.True(MaxAbsDiff(usual, Trained(Word2VecType.SkipGram, o => o.Epochs = 3)) > 1e-6, "Epochs");
        Assert.True(MaxAbsDiff(usual, Trained(Word2VecType.SkipGram, o => o.Seed = 6)) > 1e-6, "Seed");
    }

    [Fact(Timeout = 180000)]
    public async Task GloVe_TrainedThroughTheFacade_FitsItsObjective()
    {
        var corpus = PairedCorpus();
        var glove = new GloVe<double>(Architecture(),
            new GloVeOptions { VocabSize = Vocabulary, EmbeddingDimension = Dimension, WindowSize = 2, XMax = 10.0, Epochs = 60, Seed = 5 });
        double before = Objective(glove, corpus);

        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(glove)
            .ConfigureDataLoader(new InMemoryDataLoader<double, Tensor<double>, Tensor<double>>(corpus, Unused()))
            .BuildAsync();

        double after = Objective(Assert.IsAssignableFrom<ITrainingObjectiveProvider<double>>(result.Model), corpus);
        Assert.True(after < 0.5 * before, $"The GloVe objective went from {before} to {after} through BuildAsync.");
    }

    [Fact]
    public void Optimizer_ScoresAContrastiveModelByItsOwnObjectiveOnTheValidationSet()
    {
        // The contrastive objective doesn't read the targets, so the optimizer's fitness must be that objective, and on the
        // validation split: scoring Predict against placeholder targets would rank epochs by something never trained.
        Tensor<double> Groups(int seed)
        {
            var random = new Random(seed);
            return new Tensor<double>(Enumerable.Range(0, 4 * 2 * 5).Select(_ => (double)random.Next(1, 20)).ToArray(), new[] { 4, 2, 5 });
        }

        var training = Groups(1);
        var validation = Groups(2);
        var unused = new Tensor<double>(new[] { 4, 1 });
        var model = new TransformerEmbeddingNetwork<double>(
            new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 8, outputSize: 8),
            new TransformerEmbeddingOptions
            {
                VocabSize = 20, EmbeddingDimension = 8, NumLayers = 1, NumHeads = 2, FeedForwardDim = 8, MaxSequenceLength = 8,
                TrainingObjective = EmbeddingTrainingObjective.InBatchContrastive,
            });
        var adam = new AdamOptimizer<double, Tensor<double>, Tensor<double>>(model,
            new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>>
            {
                InitialLearningRate = 0.01, MaxIterations = 3, UseEarlyStopping = false, Tolerance = 0,
            });

        var result = adam.Optimize(new OptimizationInputData<double, Tensor<double>, Tensor<double>>
        {
            XTrain = training, YTrain = unused, XValidation = validation, YValidation = unused, XTest = training, YTest = unused,
        });

        var best = Assert.IsAssignableFrom<ITrainingObjectiveProvider<double>>(result.BestSolution);
        double onValidation = best.EvaluateTrainingObjective(validation, unused);
        Assert.NotEqual(best.EvaluateTrainingObjective(training, unused), onValidation, 6);
        Assert.Equal(onValidation, Math.Abs(result.BestFitnessScore), 9);
    }

    [Theory]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    [InlineData(double.NegativeInfinity)]
    public void Corpus_RejectsNonFiniteTokenIds(double bad)
    {
        var corpus = new Tensor<double>(new[] { 0.0, bad, 1.0 }, new[] { 3 });
        Assert.Throws<ArgumentOutOfRangeException>(() => WordEmbeddingCorpus.ReadSentences(corpus, 5, "input"));
    }

    [Fact]
    public void AModelWithItsOwnObjective_RejectsAnotherLoss()
    {
        var glove = new GloVe<double>(Architecture(), new GloVeOptions { VocabSize = Vocabulary, EmbeddingDimension = Dimension });
        Assert.Throws<ArgumentException>(() => glove.SetLossFunction(new AiDotNet.LossFunctions.HuberLoss<double>()));
        Assert.Throws<ArgumentException>(() => Word2Vec(Word2VecType.CBOW).SetLossFunction(new AiDotNet.LossFunctions.HuberLoss<double>()));
    }

    private static double MaxAbsDiff(Vector<double> a, Vector<double> b)
        => Enumerable.Range(0, a.Length).Max(i => Math.Abs(a[i] - b[i]));
}
