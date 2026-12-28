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
/// Word2Vec and GloVe train their published objectives (#2982 item 16).
/// </summary>
/// <remarks>
/// Reference values come from a torch float64 reimplementation of each objective with the same weights
/// (<c>p_k = 0.5 sin(0.37 k + 0.11)</c> in the model's flat parameter order): the full-softmax skip-gram and CBOW
/// cross-entropy of Mikolov et al. 2013 over every (center, context) pair within the window, and Eq. 8 of Pennington
/// et al. 2014 over the co-occurrence counts the Stanford <c>cooccur</c> tool builds (symmetric window, 1/d
/// weighting). The second loss is measured after one plain SGD step, so it checks the gradient as well.
/// </remarks>
public class WordEmbeddingObjectiveTests
{
    private const double Tolerance = 1e-10;

    private static Tensor<double> Ids(params int[] ids)
    {
        var values = new double[ids.Length];
        for (int i = 0; i < ids.Length; i++) values[i] = ids[i];
        return new Tensor<double>(values, new[] { ids.Length });
    }

    private static Vector<double> ReferenceParameters(long count)
    {
        var values = new double[checked((int)count)];
        for (int k = 0; k < count; k++) values[k] = 0.5 * Math.Sin(0.37 * k + 0.11);
        return new Vector<double>(values);
    }

    private static StochasticGradientDescentOptimizer<double, Tensor<double>, Tensor<double>> Sgd(double learningRate) =>
        new(null, new StochasticGradientDescentOptimizerOptions<double, Tensor<double>, Tensor<double>>
        {
            InitialLearningRate = learningRate,
            UseAdaptiveLearningRate = false,
            EnableGradientClipping = false,
        });

    // torch reference (scratch script ref_w2v_glove.py, float64): V = 7, E = 3, window 2,
    // corpus [0 1 2 3 4 5 6 1 2], SGD lr 0.1. Loss before and after one step.
    [Theory]
    [InlineData(Word2VecType.SkipGram, 1.9684836653419164, 1.9659781260247684)]
    [InlineData(Word2VecType.CBOW, 1.9312411613027263, 1.9288641314169104)]
    public void Word2Vec_TrainsTheWindowedSoftmaxObjective_MatchingTorch(Word2VecType type, double expectedLoss, double expectedLossAfterStep)
    {
        const int vocab = 7, dim = 3;
        var corpus = Ids(0, 1, 2, 3, 4, 5, 6, 1, 2);
        var architecture = new NeuralNetworkArchitecture<double>(
            InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: corpus.Length, outputSize: vocab);
        var model = new Word2Vec<double>(architecture,
            new Word2VecOptions { VocabSize = vocab, EmbeddingDimension = dim, WindowSize = 2, Type = type, MaxGradNorm = 1e9 },
            optimizer: Sgd(0.1));

        var output = model.Predict(corpus); // resolves the lazily sized output projection
        Assert.Equal(vocab * dim + dim * vocab + vocab, model.ParameterCount);
        model.SetParameters(ReferenceParameters(checked((int)model.ParameterCount)));

        var unusedTarget = new Tensor<double>(output.Shape.ToArray());
        model.Train(corpus, unusedTarget);
        Assert.Equal(expectedLoss, model.GetLastLoss(), Tolerance);
        model.Train(corpus, unusedTarget);
        Assert.Equal(expectedLossAfterStep, model.GetLastLoss(), Tolerance);
    }

    // torch reference (scratch script pr3017-w2v_ref.py, float64): the skip-gram setup above with label smoothing 0.2
    // applied to each (center, context) one-hot pair, mean over pairs. Loss before and after one SGD step.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Word2Vec_LabelSmoothedLoss_WeighsEveryPairEqually(bool setThroughFacadeSetter)
    {
        const int vocab = 7, dim = 3;
        var corpus = Ids(0, 1, 2, 3, 4, 5, 6, 1, 2);
        var architecture = new NeuralNetworkArchitecture<double>(
            InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: corpus.Length, outputSize: vocab);
        var smoothed = new AiDotNet.LossFunctions.CategoricalCrossEntropyLoss<double>(0.2);
        var model = new Word2Vec<double>(architecture,
            new Word2VecOptions { VocabSize = vocab, EmbeddingDimension = dim, WindowSize = 2, Type = Word2VecType.SkipGram, MaxGradNorm = 1e9 },
            optimizer: Sgd(0.1), lossFunction: setThroughFacadeSetter ? null : smoothed);
        // ConfigureLossFunction installs the loss through SetLossFunction; training must use it.
        if (setThroughFacadeSetter) model.SetLossFunction(smoothed);

        var output = model.Predict(corpus);
        model.SetParameters(ReferenceParameters(checked((int)model.ParameterCount)));
        var unusedTarget = new Tensor<double>(output.Shape.ToArray());
        model.Train(corpus, unusedTarget);
        Assert.Equal(1.9678912535162445, model.GetLastLoss(), Tolerance);
        model.Train(corpus, unusedTarget);
        Assert.Equal(1.9660124539062833, model.GetLastLoss(), Tolerance);
    }

    [Fact]
    public void Word2Vec_SkipGramAndCbowTrainDifferentObjectives()
    {
        Vector<double> Trained(Word2VecType type, int window)
        {
            var corpus = Ids(0, 1, 2, 3, 4, 5, 6, 1, 2);
            var architecture = new NeuralNetworkArchitecture<double>(
                InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: corpus.Length, outputSize: 7);
            var model = new Word2Vec<double>(architecture,
                new Word2VecOptions { VocabSize = 7, EmbeddingDimension = 3, WindowSize = window, Type = type, MaxGradNorm = 1e9 },
                optimizer: Sgd(0.1));
            var output = model.Predict(corpus);
            model.SetParameters(ReferenceParameters(checked((int)model.ParameterCount)));
            var target = new Tensor<double>(output.Shape.ToArray());
            for (int step = 0; step < 3; step++) model.Train(corpus, target);
            return model.GetParameters();
        }

        var skipGram = Trained(Word2VecType.SkipGram, 2);
        var cbow = Trained(Word2VecType.CBOW, 2);
        var wideSkipGram = Trained(Word2VecType.SkipGram, 4);
        Assert.True(MaxAbsDiff(skipGram, cbow) > 1e-6, "SkipGram and CBOW trained to identical parameters.");
        Assert.True(MaxAbsDiff(skipGram, wideSkipGram) > 1e-6, "WindowSize 2 and 4 trained to identical parameters.");
    }

    // torch reference (scratch script ref_w2v_glove.py, float64): V = 6, E = 3, window 2, x_max = 2, alpha = 0.75,
    // corpus [0 1 2 3 1 2 4 5 0 1] (24 nonzero X_ij), SGD lr 0.01. J before and after one step.
    [Fact]
    public void GloVe_TrainsEquation8OverCooccurrenceCounts_MatchingTorch()
    {
        const int vocab = 6, dim = 3;
        var corpus = Ids(0, 1, 2, 3, 1, 2, 4, 5, 0, 1);
        var architecture = new NeuralNetworkArchitecture<double>(
            InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: corpus.Length, outputSize: dim);
        var model = new GloVe<double>(architecture,
            new GloVeOptions { VocabSize = vocab, EmbeddingDimension = dim, WindowSize = 2, XMax = 2.0, Alpha = 0.75, MaxGradNorm = 1e9 },
            optimizer: Sgd(0.01));

        var output = model.Predict(corpus);
        Assert.Equal(2 * vocab * dim + 2 * vocab, model.ParameterCount);
        model.SetParameters(ReferenceParameters(checked((int)model.ParameterCount)));

        var unusedTarget = new Tensor<double>(output.Shape.ToArray());
        model.Train(corpus, unusedTarget);
        Assert.Equal(3.687354734554013, model.GetLastLoss(), Tolerance);
        model.Train(corpus, unusedTarget);
        Assert.Equal(3.4101457005156597, model.GetLastLoss(), Tolerance);
    }

    [Fact(Timeout = 180000)]
    public async Task GloVe_TrainedThroughTheFacade_FitsItsObjective()
    {
        const int vocab = 8, dim = 4, sentences = 12, length = 6;
        var rng = new Random(2982);
        var x = new double[sentences * length];
        for (int s = 0; s < sentences; s++)
        {
            for (int t = 0; t < length; t += 2)
            {
                // Words come in fixed pairs (0,1), (2,3), ...: a strongly structured co-occurrence matrix.
                int pair = rng.Next(vocab / 2);
                x[s * length + t] = 2 * pair;
                x[s * length + t + 1] = 2 * pair + 1;
            }
        }

        var trainX = new Tensor<double>(x, new[] { sentences, length });
        var trainY = new Tensor<double>(new[] { sentences, length, dim });
        var architecture = new NeuralNetworkArchitecture<double>(
            InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: length, outputSize: dim);
        var glove = new GloVe<double>(architecture,
            new GloVeOptions { VocabSize = vocab, EmbeddingDimension = dim, WindowSize = 2, XMax = 10.0 });
        double before = ((ITrainingObjectiveProvider<double>)glove).EvaluateTrainingObjective(trainX, trainY);

        var adam = new AdamOptimizer<double, Tensor<double>, Tensor<double>>(null,
            new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 0.05, MaxIterations = 60 });
        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(glove)
            .ConfigureOptimizer(adam)
            .ConfigureDataLoader(new InMemoryDataLoader<double, Tensor<double>, Tensor<double>>(trainX, trainY))
            .BuildAsync();

        var trained = Assert.IsAssignableFrom<ITrainingObjectiveProvider<double>>(result.Model);
        double after = trained.EvaluateTrainingObjective(trainX, trainY);
        Assert.True(after < 0.5 * before, $"The GloVe objective went from {before} to {after} through BuildAsync.");
    }

    [Fact]
    public void Optimizer_ScoresASelfSupervisedModelByItsOwnObjective()
    {
        // GloVe ignores the supplied targets, so the optimizer's fitness must be its Eq. 8 objective: scoring Predict
        // against the placeholder targets ranks epochs by how small the embeddings are, not by how well they fit.
        const int vocab = 8, dim = 4, sentences = 12, length = 6;
        var x = new double[sentences * length];
        for (int i = 0; i < x.Length; i++) x[i] = (i / 2 * 2 + i % 2) % vocab;
        var trainX = new Tensor<double>(x, new[] { sentences, length });
        var trainY = new Tensor<double>(new[] { sentences, length, dim });
        var architecture = new NeuralNetworkArchitecture<double>(
            InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: length, outputSize: dim);
        var glove = new GloVe<double>(architecture,
            new GloVeOptions { VocabSize = vocab, EmbeddingDimension = dim, WindowSize = 2, XMax = 10.0 });
        var adam = new AdamOptimizer<double, Tensor<double>, Tensor<double>>(glove,
            new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>>
            {
                InitialLearningRate = 0.05, MaxIterations = 5, UseEarlyStopping = false, Tolerance = 0,
            });

        var result = adam.Optimize(new OptimizationInputData<double, Tensor<double>, Tensor<double>>
        {
            XTrain = trainX, YTrain = trainY, XValidation = trainX, YValidation = trainY, XTest = trainX, YTest = trainY,
        });

        var best = Assert.IsAssignableFrom<ITrainingObjectiveProvider<double>>(result.BestSolution);
        double objective = best.EvaluateTrainingObjective(trainX, best.ResolveTrainingTarget(trainX, trainY));
        double fitness = result.BestFitnessScore;
        // The objective is a weighted sum of squares (>= 0); a higher-is-better calculator receives it negated.
        Assert.Equal(objective, Math.Abs(fitness), 9);
    }

    [Fact]
    public void Optimizer_ScoresASelfSupervisedObjectiveOnTheFitnessCalculatorsDataset()
    {
        // The default fitness calculator scores the validation split, so the objective-based fitness must be the
        // objective on the validation corpus, not on the training corpus; otherwise held-out model selection would
        // silently follow the training loss.
        const int vocab = 8, dim = 4, sentences = 12, length = 6;
        var x = new double[sentences * length];
        var xv = new double[sentences * length];
        for (int i = 0; i < x.Length; i++)
        {
            x[i] = (i / 2 * 2 + i % 2) % vocab;
            xv[i] = (3 * i + 1) % vocab;
        }

        var trainX = new Tensor<double>(x, new[] { sentences, length });
        var validX = new Tensor<double>(xv, new[] { sentences, length });
        var y = new Tensor<double>(new[] { sentences, length, dim });
        var architecture = new NeuralNetworkArchitecture<double>(
            InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: length, outputSize: dim);
        var glove = new GloVe<double>(architecture,
            new GloVeOptions { VocabSize = vocab, EmbeddingDimension = dim, WindowSize = 2, XMax = 10.0 });
        var adam = new AdamOptimizer<double, Tensor<double>, Tensor<double>>(glove,
            new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>>
            {
                InitialLearningRate = 0.05, MaxIterations = 5, UseEarlyStopping = false, Tolerance = 0,
            });

        var result = adam.Optimize(new OptimizationInputData<double, Tensor<double>, Tensor<double>>
        {
            XTrain = trainX, YTrain = y, XValidation = validX, YValidation = y, XTest = trainX, YTest = y,
        });

        var best = Assert.IsAssignableFrom<ITrainingObjectiveProvider<double>>(result.BestSolution);
        double validationObjective = best.EvaluateTrainingObjective(validX, best.ResolveTrainingTarget(validX, y));
        double trainingObjective = best.EvaluateTrainingObjective(trainX, best.ResolveTrainingTarget(trainX, y));
        Assert.NotEqual(trainingObjective, validationObjective, 6);
        Assert.Equal(validationObjective, Math.Abs(result.BestFitnessScore), 9);
    }

    [Fact]
    public void GloVe_BatchOfACorpus_RegressesOnTheCorpusCounts()
    {
        // Eq. 8 regresses on the corpus's X_ij. A batch holding one of two identical sentences sees X_ij = 1 where
        // the corpus has 2; within a fit the batch's pairs are fitted with the corpus counts, so the step equals the
        // one taken on a batch that does carry both copies.
        const int vocab = 5, dim = 3;
        var sentence = new double[] { 0, 1, 2, 3, 4 };
        var corpus = new Tensor<double>(sentence.Concat(sentence).ToArray(), new[] { 2, 5 });
        var oneCopy = new Tensor<double>(sentence, new[] { 1, 5 });

        GloVe<double> Model()
        {
            var architecture = new NeuralNetworkArchitecture<double>(
                InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 5, outputSize: dim);
            var model = new GloVe<double>(architecture,
                new GloVeOptions { VocabSize = vocab, EmbeddingDimension = dim, WindowSize = 2, XMax = 10.0, MaxGradNorm = 1e9 },
                optimizer: Sgd(0.01));
            model.Predict(oneCopy);
            model.SetParameters(ReferenceParameters(checked((int)model.ParameterCount)));
            return model;
        }

        var whole = Model();
        whole.Train(corpus, new Tensor<double>(new[] { 2, 5, dim }));

        var batched = Model();
        using (NeuralNetworkBase<double>.ScopeTrainingSetExamples(2, new object(), corpus))
            batched.Train(oneCopy, new Tensor<double>(new[] { 1, 5, dim }));

        Assert.Equal(whole.GetLastLoss(), batched.GetLastLoss(), Tolerance);
        Assert.True(MaxAbsDiff(whole.GetParameters(), batched.GetParameters()) < Tolerance);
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
    public void GloVe_RejectsALossItsObjectiveWouldIgnore()
    {
        var architecture = new NeuralNetworkArchitecture<double>(
            InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 4, outputSize: 3);
        Assert.Throws<ArgumentException>(() => new GloVe<double>(architecture,
            new GloVeOptions { VocabSize = 5, EmbeddingDimension = 3 },
            lossFunction: new AiDotNet.LossFunctions.CrossEntropyLoss<double>()));

        var model = new GloVe<double>(architecture, new GloVeOptions { VocabSize = 5, EmbeddingDimension = 3 });
        Assert.Throws<ArgumentException>(() => model.SetLossFunction(new AiDotNet.LossFunctions.HuberLoss<double>()));
    }

    [Fact]
    public void GloVe_ForwardForTraining_DependsOnContextWord()
    {
        var architecture = new NeuralNetworkArchitecture<double>(
            InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 1, outputSize: 4);
        var model = new GloVe<double>(architecture,
            new GloVeOptions { VocabSize = 20, EmbeddingDimension = 4, Seed = 5 });

        Tensor<double> Score(double context)
        {
            var t = new Tensor<double>(new[] { 2 });
            t[0] = 1;
            t[1] = context;
            return model.ForwardForTraining(t);
        }

        var a = Score(2);
        var b = Score(3);
        Assert.Equal(2, a.Shape[0]);
        Assert.Equal(2, b.Shape[0]);
        int width = a.Length / a.Shape[0];
        double diff = Enumerable.Range(0, width).Max(k => Math.Abs(a.GetFlat(k) - b.GetFlat(k)));
        Assert.True(diff > 1e-9, $"GloVe training score for token 1 must depend on context word (diff={diff:E2}).");
    }

    private static double MaxAbsDiff(Vector<double> a, Vector<double> b)
    {
        double max = 0;
        for (int i = 0; i < a.Length; i++) max = Math.Max(max, Math.Abs(a[i] - b[i]));
        return max;
    }
}
