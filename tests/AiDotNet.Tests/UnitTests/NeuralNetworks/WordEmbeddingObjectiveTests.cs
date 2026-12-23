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
/// original programs in <see cref="Embeddings.Word2VecPaperTests"/>.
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

    private static IGradientBasedOptimizer<double, Tensor<double>, Tensor<double>> Optimizer(string name) => name switch
    {
        "sgd" => new StochasticGradientDescentOptimizer<double, Tensor<double>, Tensor<double>>(null,
            new StochasticGradientDescentOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 0.5, BatchSize = 32 }),
        "adam" => new AdamOptimizer<double, Tensor<double>, Tensor<double>>(null,
            new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 0.02, BatchSize = 32 }),
        _ => new AdagradOptimizer<double, Tensor<double>, Tensor<double>>(null,
            new AdagradOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 0.1 }),
    };

    [Theory]
    [InlineData("sgd", Word2VecType.SkipGram, 5, false)]
    [InlineData("adam", Word2VecType.SkipGram, 5, true)]
    [InlineData("adagrad", Word2VecType.SkipGram, 0, true)]
    [InlineData("adam", Word2VecType.CBOW, 5, false)]
    [InlineData("sgd", Word2VecType.CBOW, 0, true)]
    public void Word2Vec_TrainsItsObjectiveWithTheCallersOptimizer(string optimizer, Word2VecType type, int negatives, bool hierarchical)
    {
        var corpus = PairedCorpus();
        var options = new Word2VecOptions
        {
            VocabSize = Vocabulary, EmbeddingDimension = Dimension, WindowSize = 2, Type = type, Epochs = 30, SubsamplingThreshold = 0,
            Seed = 5, NegativeSamples = negatives, UseHierarchicalSoftmax = hierarchical,
        };
        var model = new Word2Vec<double>(Architecture(), options, optimizer: Optimizer(optimizer));
        double before = Objective(model, corpus);
        model.Train(corpus, Unused());
        double after = Objective(model, corpus);
        Assert.True(after < 0.9 * before, $"{before} -> {after}");
    }

    [Fact]
    public void FastText_TrainsItsObjectiveWithTheCallersOptimizer()
    {
        var corpus = PairedCorpus();
        var model = new FastText<double>(Architecture(), new FastTextOptions
        {
            VocabSize = Vocabulary, EmbeddingDimension = Dimension, WindowSize = 2, Epochs = 30, SubsamplingThreshold = 0, Seed = 5,
            MaxNgramLength = 0,
        }, optimizer: Optimizer("adam"));
        double before = Objective(model, corpus);
        model.Train(corpus, Unused());
        double after = Objective(model, corpus);
        Assert.True(after < 0.9 * before, $"{before} -> {after}");
    }

    [Fact]
    public void Word2Vec_TrainsTheCallersLoss()
    {
        var corpus = PairedCorpus();
        var model = Word2Vec(Word2VecType.SkipGram);
        model.SetLossFunction(new AiDotNet.LossFunctions.HuberLoss<double>());
        double before = Objective(model, corpus);
        model.Train(corpus, Unused());
        double after = Objective(model, corpus);
        // The Huber loss of a probability never exceeds 1/2, and an untrained one of 1/2 costs 1/8.
        Assert.Equal(0.125, before, 6);
        Assert.True(after < 0.9 * before, $"{before} -> {after}");
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void GloVe_WithTheCallersOptimizerAndLoss_TakesTheGradientStep(bool huber)
    {
        // One epoch in one batch of plain gradient descent moves each weight by the slope of the objective, which finite
        // differences of the reported objective measure without the training code.
        const double rate = 0.1, step = 1e-5;
        var corpus = PairedCorpus();
        GloVe<double> Create(Vector<double>? weights)
        {
            var glove = new GloVe<double>(Architecture(),
                new GloVeOptions
                {
                    VocabSize = Vocabulary, EmbeddingDimension = Dimension, WindowSize = 2, XMax = 10, Epochs = 1, Seed = 5, MaxGradNorm = 1e9,
                },
                optimizer: new StochasticGradientDescentOptimizer<double, Tensor<double>, Tensor<double>>(null,
                    new StochasticGradientDescentOptimizerOptions<double, Tensor<double>, Tensor<double>>
                    {
                        InitialLearningRate = rate, BatchSize = 1000,
                    }),
                lossFunction: huber ? new AiDotNet.LossFunctions.HuberLoss<double>() : new AiDotNet.LossFunctions.MeanSquaredErrorLoss<double>());
            if (weights is not null) glove.SetParameters(weights);
            return glove;
        }

        int count = checked((int)Create(null).ParameterCount);
        var start = new Vector<double>(Enumerable.Range(0, count).Select(k => 0.5 * Math.Sin(0.37 * k + 0.11)).ToArray());
        double At(int index, double change)
        {
            var moved = start.ToArray();
            moved[index] += change;
            return Objective(Create(new Vector<double>(moved)), corpus);
        }

        var trained = Create(start);
        trained.Train(corpus, Unused());
        var after = trained.GetParameters();
        for (int i = 0; i < count; i++)
        {
            double slope = (At(i, step) - At(i, -step)) / (2 * step);
            Assert.Equal(start[i] - rate * slope, after[i], 7);
        }
    }

    [Fact(Timeout = 180000)]
    public async Task ConfigureOptimizer_StepsAWordVectorModel()
    {
        var corpus = PairedCorpus();
        var adam = new AdamOptimizer<double, Tensor<double>, Tensor<double>>(null,
            new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 0.02, BatchSize = 32 });
        var model = Word2Vec(Word2VecType.SkipGram);
        double before = Objective(model, corpus);
        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(model)
            .ConfigureOptimizer(adam)
            .ConfigureDataLoader(new InMemoryDataLoader<double, Tensor<double>, Tensor<double>>(corpus, Unused()))
            .BuildAsync();

        Assert.True(adam.CurrentStep > 0, "The configured optimizer never stepped.");
        double after = Objective(Assert.IsAssignableFrom<ITrainingObjectiveProvider<double>>(result.Model), corpus);
        Assert.True(after < 0.9 * before, $"{before} -> {after}");
    }

    [Fact]
    public void ACopy_KeepsTheCallersOptimizer()
    {
        var corpus = PairedCorpus();
        var adam = new AdamOptimizer<double, Tensor<double>, Tensor<double>>(null,
            new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 0.02, BatchSize = 32 });
        var model = Word2Vec(Word2VecType.SkipGram);
        model.SetBaseTrainOptimizer(adam);
        Assert.IsType<Word2Vec<double>>(model.DeepCopy()).Train(corpus, Unused());
        Assert.True(adam.CurrentStep > 0);
    }

    private static double MaxAbsDiff(Vector<double> a, Vector<double> b)
        => Enumerable.Range(0, a.Length).Max(i => Math.Abs(a[i] - b[i]));
}
