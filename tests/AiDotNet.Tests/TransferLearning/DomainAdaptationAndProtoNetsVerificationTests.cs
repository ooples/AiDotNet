using System;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using AiDotNet.Data.Loaders;
using AiDotNet.Data.Structures;
using AiDotNet.Helpers;
using AiDotNet.LinearAlgebra;
using AiDotNet.MetaLearning.Algorithms;
using AiDotNet.MetaLearning.Models;
using AiDotNet.MetaLearning.Options;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.Tests.UnitTests.MetaLearning;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TransferLearning.DomainAdaptation;
using Xunit;

namespace AiDotNet.Tests.TransferLearning;

/// <summary>
/// End-to-end verification of the four few-shot and domain-adaptation models (#548):
/// DeepAdaptationNetwork, DeepCoralClassifier, DomainAdversarialNeuralNetwork, and ProtoNetsAlgorithm.
/// Covers learning/accuracy, save/load/clone, option sensitivity, AiModelBuilder, cancellation, and bad inputs.
/// </summary>
public class DomainAdaptationAndProtoNetsVerificationTests
{
    private static (Matrix<double> X, Vector<double> Y, Matrix<double> Target) Blobs()
    {
        var x = new Matrix<double>(60, 2);
        var y = new Vector<double>(60);
        var target = new Matrix<double>(60, 2);
        for (int i = 0; i < 60; i++)
        {
            int label = i % 3;
            y[i] = label;
            x[i, 0] = (label == 1 ? 3.0 : 0.0) + 0.35 * Math.Sin(1.7 * i);
            x[i, 1] = (label == 2 ? 3.0 : 0.0) + 0.35 * Math.Cos(2.3 * i);
            target[i, 0] = x[i, 0] + 0.4;
            target[i, 1] = x[i, 1] - 0.3;
        }

        return (x, y, target);
    }

    private static DomainAdaptationClassifierBase<double> CreateDomainAdapter(string kind, int? seed = 7, int? hiddenUnits = null, double? adaptationWeight = null)
    {
        return kind switch
        {
            "DAN" => new DeepAdaptationNetwork<double>(new DeepAdaptationNetworkOptions<double>
            {
                Seed = seed,
                HiddenUnits = hiddenUnits ?? 12,
                Epochs = 25,
                BatchSize = 16,
                LearningRate = 0.05,
                AdaptationWeight = adaptationWeight ?? 0.5,
            }),
            "CORAL" => new DeepCoralClassifier<double>(new DeepCoralClassifierOptions<double>
            {
                Seed = seed,
                HiddenUnits = hiddenUnits ?? 12,
                Epochs = 25,
                BatchSize = 16,
                LearningRate = 0.05,
                AdaptationWeight = adaptationWeight ?? 0.5,
            }),
            "DANN" => new DomainAdversarialNeuralNetwork<double>(new DomainAdversarialNeuralNetworkOptions<double>
            {
                Seed = seed,
                HiddenUnits = hiddenUnits ?? 12,
                Epochs = 25,
                BatchSize = 16,
                LearningRate = 0.05,
                AdaptationWeight = adaptationWeight ?? 0.5,
            }),
            _ => throw new ArgumentOutOfRangeException(nameof(kind)),
        };
    }

    private static DomainAdaptationClassifierBase<double> CreateDefaultDomainAdapter(string kind) => kind switch
    {
        "DAN" => new DeepAdaptationNetwork<double>(),
        "CORAL" => new DeepCoralClassifier<double>(),
        "DANN" => new DomainAdversarialNeuralNetwork<double>(),
        _ => throw new ArgumentOutOfRangeException(nameof(kind)),
    };

    [Theory]
    [InlineData("DAN")]
    [InlineData("CORAL")]
    [InlineData("DANN")]
    public async Task DomainAdapter_AiModelBuilder_DefaultSettings_LearnsSavesLoadsAndClones(string kind)
    {
        var (x, y, _) = Blobs();
        var model = CreateDefaultDomainAdapter(kind);

        var result = await new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureDataLoader(DataLoaders.FromMatrixVector(x, y))
            .ConfigureModel(model)
            .BuildAsync();

        var predictions = result.Predict(x);
        int correct = Enumerable.Range(0, y.Length).Count(i => predictions[i] == y[i]);
        Assert.True(correct >= 0.85 * y.Length, $"{kind} only classified {correct}/{y.Length} rows correctly with default settings.");

        string path = Path.Combine(Path.GetTempPath(), $"da-{kind}-{Guid.NewGuid():N}.model");
        AiModelResult<double, Matrix<double>, Vector<double>> loaded;
        try
        {
            using (ModelPersistenceGuard.InternalOperation())
            {
                result.SaveModel(path);
                loaded = AiModelResult<double, Matrix<double>, Vector<double>>.LoadModel(path, _ => CreateDefaultDomainAdapter(kind));
            }
        }
        finally
        {
            if (File.Exists(path)) File.Delete(path);
        }

        var loadedPreds = loaded.Predict(x);
        var clone = Assert.IsType<AiModelResult<double, Matrix<double>, Vector<double>>>(result.Clone());
        var clonePreds = clone.Predict(x);

        for (int i = 0; i < y.Length; i++)
        {
            Assert.Equal(predictions[i], loadedPreds[i]);
            Assert.Equal(predictions[i], clonePreds[i]);
        }
    }

    [Theory]
    [InlineData("DAN")]
    [InlineData("CORAL")]
    [InlineData("DANN")]
    public void DomainAdapter_OptionsHaveEffect(string kind)
    {
        var (x, y, target) = Blobs();
        var a = CreateDomainAdapter(kind, seed: 11, hiddenUnits: 8, adaptationWeight: 0.0);
        var b = CreateDomainAdapter(kind, seed: 11, hiddenUnits: 8, adaptationWeight: 1.0);

        a.TrainWithTargetDomain(x, y, target);
        b.TrainWithTargetDomain(x, y, target);

        var probsA = a.PredictProbabilities(target);
        var probsB = b.PredictProbabilities(target);

        bool differs = false;
        for (int r = 0; r < probsA.Rows && !differs; r++)
        {
            for (int c = 0; c < probsA.Columns; c++)
            {
                if (Math.Abs(probsA[r, c] - probsB[r, c]) > 1e-6)
                {
                    differs = true;
                    break;
                }
            }
        }

        Assert.True(differs, $"{kind}: changing AdaptationWeight from 0 to 1 had no effect on target probabilities.");
    }

    [Theory]
    [InlineData("DAN")]
    [InlineData("CORAL")]
    [InlineData("DANN")]
    public async Task DomainAdapter_StopsPromptlyOnCancellation(string kind)
    {
        var (x, y, _) = Blobs();
        using var cts = new CancellationTokenSource();
        cts.Cancel();

        await Assert.ThrowsAnyAsync<OperationCanceledException>(() =>
            new AiModelBuilder<double, Matrix<double>, Vector<double>>()
                .ConfigureDataLoader(DataLoaders.FromMatrixVector(x, y))
                .ConfigureModel(CreateDomainAdapter(kind))
                .BuildAsync(cts.Token));
    }

    [Theory]
    [InlineData("DAN")]
    [InlineData("CORAL")]
    [InlineData("DANN")]
    public void DomainAdapter_BadInputs_ThrowClearExceptions(string kind)
    {
        var (x, y, _) = Blobs();
        var model = CreateDomainAdapter(kind);

        Assert.Throws<ArgumentNullException>(() => model.Train(null!, y));
        Assert.Throws<ArgumentNullException>(() => model.Train(x, null!));
        Assert.Throws<ArgumentException>(() => model.Train(new Matrix<double>(0, 2), new Vector<double>(0)));
        Assert.Throws<ArgumentException>(() => model.Train(x, new Vector<double>(y.Length - 1)));
        Assert.Throws<InvalidOperationException>(() => model.Predict(x));
    }

    private static MetaLearningTask<double, Matrix<double>, Tensor<double>> CreateProtoTask(int seed)
    {
        var rng = RandomHelper.CreateSeededRandom(seed);
        const int classes = 2;
        const int features = 3;
        var centres = new[]
        {
            new[] { -1.5, 0.0, 0.5 },
            new[] { 1.5, 0.5, -0.5 },
        };

        (Matrix<double> X, Tensor<double> Y) MakeRows(int perClass)
        {
            int rows = perClass * classes;
            var x = new Matrix<double>(rows, features);
            var y = new Tensor<double>(new[] { rows });
            for (int r = 0; r < rows; r++)
            {
                int label = r % classes;
                for (int f = 0; f < features; f++)
                {
                    x[r, f] = centres[label][f] + 0.2 * (rng.NextDouble() - 0.5);
                }
                y[r] = label;
            }
            return (x, y);
        }

        var support = MakeRows(3);
        var query = MakeRows(4);
        return new MetaLearningTask<double, Matrix<double>, Tensor<double>>
        {
            SupportSetX = support.X,
            SupportSetY = support.Y,
            QuerySetX = query.X,
            QuerySetY = query.Y,
            NumWays = classes,
            NumShots = 3,
            NumQueryPerClass = 4,
            Name = $"verify-{seed}",
        };
    }

    [Fact]
    public void ProtoNets_LearnsClonesSerializesOptionsCancelAndRejectsBadInput()
    {
        var body = new LinearEmbeddingModel(3, 3);
        var options = new ProtoNetsOptions<double, Matrix<double>, Tensor<double>>(body)
        {
            OuterLearningRate = 0.05,
        };
        var learner = new ProtoNetsAlgorithm<double, Matrix<double>, Tensor<double>>(options);
        var task = CreateProtoTask(42);
        var batch = new TaskBatch<double, Matrix<double>, Tensor<double>>(new[] { task, CreateProtoTask(43) });

        // 1. Learning & accuracy
        double loss0 = learner.MetaTrain(batch);
        double lossLast = loss0;
        for (int i = 0; i < 15; i++) lossLast = learner.MetaTrain(batch);
        Assert.True(lossLast < loss0, $"ProtoNets loss did not decrease ({loss0} -> {lossLast}).");

        var adapted = learner.Adapt(task);
        var probs = adapted.Predict(task.QuerySetX);
        int correct = 0;
        int numQueries = task.QuerySetX.Rows;
        for (int q = 0; q < numQueries; q++)
        {
            int predicted = probs[q * 2 + 1] > probs[q * 2] ? 1 : 0;
            if (predicted == (int)task.QuerySetY[q]) correct++;
        }
        Assert.True(correct >= numQueries - 1, $"ProtoNets only classified {correct}/{numQueries} queries correctly.");

        // 2. Clone preserves predictions
        var clone = Assert.IsType<ProtoNetsAlgorithm<double, Matrix<double>, Tensor<double>>>(learner.DeepCopy());
        var cloneProbs = clone.Adapt(task).Predict(task.QuerySetX);
        for (int i = 0; i < probs.Length; i++)
        {
            Assert.Equal(probs[i], cloneProbs[i], 12);
        }

        // 3. Options have effect (Cosine vs Euclidean)
        var cosineLearner = new ProtoNetsAlgorithm<double, Matrix<double>, Tensor<double>>(
            new ProtoNetsOptions<double, Matrix<double>, Tensor<double>>(new LinearEmbeddingModel(3, 3))
            {
                DistanceFunction = ProtoNetsDistanceFunction.Cosine,
            });
        var cosineProbs = cosineLearner.Adapt(task).Predict(task.QuerySetX);
        var euclidProbs = new ProtoNetsAlgorithm<double, Matrix<double>, Tensor<double>>(
            new ProtoNetsOptions<double, Matrix<double>, Tensor<double>>(new LinearEmbeddingModel(3, 3))
            {
                DistanceFunction = ProtoNetsDistanceFunction.Euclidean,
            }).Adapt(task).Predict(task.QuerySetX);
        Assert.Contains(Enumerable.Range(0, cosineProbs.Length), i => Math.Abs(cosineProbs[i] - euclidProbs[i]) > 1e-6);

        // 4. Cancellation stops promptly
        using var cts = new CancellationTokenSource();
        cts.Cancel();
        using (BuildCancellation.Enter(cts.Token))
        {
            Assert.Throws<OperationCanceledException>(() => learner.MetaTrain(batch));
        }

        // 5. Bad inputs throw clear exceptions
        Assert.Throws<ArgumentNullException>(() => new ProtoNetsAlgorithm<double, Matrix<double>, Tensor<double>>(null!));
        Assert.Throws<ArgumentException>(() => learner.MetaTrain(null!));
        Assert.Throws<ArgumentNullException>(() => learner.Adapt(null!));
    }
}
