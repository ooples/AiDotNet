using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Enums;
using AiDotNet.LinearAlgebra;
using AiDotNet.Models.Options;
using AiDotNet.TransferLearning.DomainAdaptation;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.TransferLearning;

/// <summary>
/// Trains each domain-adaptive classifier on a shifted-domain problem -- the inter-twinning moons of the DANN paper
/// with a linearly transformed target domain -- and checks that adapting to the unlabeled target samples beats
/// source-only training of the same network, that the typed target-data paths agree, and that a trained model loads
/// into a freshly constructed instance.
/// </summary>
public class DomainAdaptiveClassifierTests
{
    private const double RotationDegrees = 30.0;

    // Inter-twinning moons; the target domain applies the linear map [[a00, a01], [a10, a11]] to every point.
    private static (Matrix<double> X, Vector<double> Y) Moons(int perClass, double a00, double a01, double a10, double a11, int seed)
    {
        var random = new Random(seed);
        var x = new Matrix<double>(2 * perClass, 2);
        var y = new Vector<double>(2 * perClass);
        for (int i = 0; i < 2 * perClass; i++)
        {
            int label = i < perClass ? 0 : 1;
            double t = Math.PI * random.NextDouble();
            double px = (label == 0 ? Math.Cos(t) : 1.0 - Math.Cos(t)) + 0.1 * Gaussian(random) - 0.5;
            double py = (label == 0 ? Math.Sin(t) : 0.5 - Math.Sin(t)) + 0.1 * Gaussian(random) - 0.25;
            x[i, 0] = a00 * px + a01 * py;
            x[i, 1] = a10 * px + a11 * py;
            y[i] = label;
        }
        return (x, y);
    }

    private static (Matrix<double> X, Vector<double> Y) Moons(int perClass, double rotationDegrees, int seed)
    {
        double angle = rotationDegrees * Math.PI / 180.0;
        return Moons(perClass, Math.Cos(angle), -Math.Sin(angle), Math.Sin(angle), Math.Cos(angle), seed);
    }

    // The shifted target domain each test problem uses: the moons rotated by 30 degrees, or (for DANN) the moons
    // stretched along one axis and squeezed along the other.
    private static (Matrix<double> X, Vector<double> Y) Target(string name, int perClass, int seed)
        => name == "DANN" ? Moons(perClass, 2.5, 0.0, 0.0, 0.4, seed) : Moons(perClass, RotationDegrees, seed);

    private static double Gaussian(Random random)
    {
        double u1 = 1.0 - random.NextDouble();
        double u2 = random.NextDouble();
        return Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2);
    }

    private static double Accuracy(Vector<double> predicted, Vector<double> actual)
    {
        int correct = 0;
        for (int i = 0; i < actual.Length; i++) if (predicted[i] == actual[i]) correct++;
        return (double)correct / actual.Length;
    }

    private static DomainAdaptationClassifierBase<double> Create(string name) => name switch
    {
        "DANN" => new DomainAdversarialNeuralNetwork<double>(new DomainAdversarialNeuralNetworkOptions<double>
        { Seed = 7, HiddenUnits = 15, Epochs = 150, BatchSize = 32, LearningRate = 0.1 }),
        "CORAL" => new DeepCoralClassifier<double>(new DeepCoralClassifierOptions<double>
        { Seed = 7, HiddenUnits = 15, Epochs = 150, BatchSize = 32, LearningRate = 0.1 }),
        "DAN" => new DeepAdaptationNetwork<double>(new DeepAdaptationNetworkOptions<double>
        { Seed = 7, HiddenUnits = 15, Epochs = 150, BatchSize = 32, LearningRate = 0.1 }),
        _ => throw new ArgumentOutOfRangeException(nameof(name))
    };

    private static DomainAdaptationClassifierBase<double> CreateDefault(string name) => name switch
    {
        "DANN" => new DomainAdversarialNeuralNetwork<double>(),
        "CORAL" => new DeepCoralClassifier<double>(),
        "DAN" => new DeepAdaptationNetwork<double>(),
        _ => throw new ArgumentOutOfRangeException(nameof(name))
    };

    [Theory(Timeout = 600000)]
    [InlineData("DANN")]
    [InlineData("CORAL")]
    [InlineData("DAN")]
    public async Task Adapting_ImprovesTargetAccuracyOverSourceOnly(string name)
    {
        await Task.Yield();
        var (sourceX, sourceY) = Moons(150, 0.0, 1);
        var (targetX, targetY) = Target(name, 150, 2);

        var sourceOnly = Create(name);
        sourceOnly.Train(sourceX, sourceY);
        Assert.False(sourceOnly.IsDomainAdapted);

        var adapted = Create(name);
        adapted.TrainWithTargetDomain(sourceX, sourceY, targetX);
        Assert.True(adapted.IsDomainAdapted);

        double sourceOnlyTarget = Accuracy(sourceOnly.Predict(targetX), targetY);
        double adaptedTarget = Accuracy(adapted.Predict(targetX), targetY);
        double adaptedSource = Accuracy(adapted.Predict(sourceX), sourceY);

        Assert.True(adaptedSource >= 0.9, $"{name} should still fit the labeled source domain, got {adaptedSource:F3}.");
        Assert.True(adaptedTarget >= sourceOnlyTarget + 0.03,
            $"{name}: target accuracy {adaptedTarget:F3} after adaptation should beat source-only {sourceOnlyTarget:F3}.");
    }

    [Theory(Timeout = 600000)]
    [InlineData("DANN")]
    [InlineData("CORAL")]
    [InlineData("DAN")]
    public async Task StandardTrain_WithAttachedTargetData_MatchesTrainWithTargetDomain(string name)
    {
        await Task.Yield();
        var (sourceX, sourceY) = Moons(40, 0.0, 3);
        var (targetX, _) = Target(name, 40, 4);

        var explicitCall = Create(name);
        explicitCall.TrainWithTargetDomain(sourceX, sourceY, targetX);

        // The IFullModel path: attach the target samples, then copy the model the way a builder or cross-validator
        // would before calling the standard Train(x, y).
        var attached = Create(name);
        attached.SetTargetDomainData(targetX);
        var copy = (DomainAdaptationClassifierBase<double>)attached.Clone();
        copy.Train(sourceX, sourceY);

        Assert.True(copy.IsDomainAdapted);
        Assert.Equal(explicitCall.PredictProbabilities(targetX).ToArray(), copy.PredictProbabilities(targetX).ToArray());

        attached.ClearTargetDomainData();
        attached.Train(sourceX, sourceY);
        Assert.False(attached.IsDomainAdapted);
    }

    [Theory(Timeout = 600000)]
    [InlineData("DANN")]
    [InlineData("CORAL")]
    [InlineData("DAN")]
    public async Task TrainedModel_LoadsIntoFreshInstance(string name)
    {
        await Task.Yield();
        var (sourceX, sourceY) = Moons(40, 0.0, 5);
        var (targetX, _) = Target(name, 40, 6);
        var trained = Create(name);
        trained.TrainWithTargetDomain(sourceX, sourceY, targetX);
        var bytes = trained.Serialize();

        var fresh = CreateDefault(name);
        fresh.Deserialize(bytes);

        Assert.True(fresh.IsDomainAdapted);
        Assert.Equal(trained.NumFeatures, fresh.NumFeatures);
        Assert.Equal(trained.NumClasses, fresh.NumClasses);
        Assert.Equal(trained.Predict(targetX).ToArray(), fresh.Predict(targetX).ToArray());
        var expected = trained.PredictProbabilities(targetX).ToArray();
        var actual = fresh.PredictProbabilities(targetX).ToArray();
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.Equal(expected[i], actual[i], 12);
        }
        Assert.Equal(trained.ExtractFeatures(targetX).ToArray(), fresh.ExtractFeatures(targetX).ToArray());
    }

    [Fact(Timeout = 60000)]
    public async Task TrainWithTargetDomain_RejectsMismatchedFeatureCounts()
    {
        await Task.Yield();
        var (sourceX, sourceY) = Moons(10, 0.0, 7);
        var model = Create("CORAL");
        Assert.Throws<ArgumentException>(() => model.TrainWithTargetDomain(sourceX, sourceY, new Matrix<double>(5, 3)));
        Assert.Throws<ArgumentException>(() => model.SetTargetDomainData(new Matrix<double>(0, 2)));
    }

    [Theory(Timeout = 120000)]
    [InlineData("DANN")]
    [InlineData("CORAL")]
    [InlineData("DAN")]
    public async Task SourceOnlyTraining_ExposesEveryFittedParameter(string name)
    {
        // A source-only fit must resolve the whole parameter layout. DANN allocated its domain regressor only on
        // adapted runs, so GetParameters threw ParameterLayoutNotReadyException after a plain Train.
        await Task.Yield();
        var (x, y) = Moons(40, 0.0, 5);
        var model = Create(name);
        model.Train(x, y);

        var parameters = model.GetParameters();

        int hidden = 15, features = 2, classes = 2;
        int expected = features * hidden + hidden + hidden * classes + classes + (name == "DANN" ? hidden + 1 : 0);
        Assert.Equal(expected, parameters.Length);
    }

    [Fact(Timeout = 120000)]
    public async Task InvalidOptions_AreRejectedAtConstruction()
    {
        await Task.Yield();
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            new DomainAdversarialNeuralNetwork<double>(new DomainAdversarialNeuralNetworkOptions<double> { Momentum = 1.0 }));
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            new DeepCoralClassifier<double>(new DeepCoralClassifierOptions<double> { LearningRate = -0.1 }));
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            new DeepAdaptationNetwork<double>(new DeepAdaptationNetworkOptions<double> { BandwidthLog2Step = 0.0 }));
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            new DomainAdversarialNeuralNetwork<double>(new DomainAdversarialNeuralNetworkOptions<double> { LearningRateDecayBeta = -1.0 }));
        Assert.Throws<NotSupportedException>(() =>
            new DeepCoralClassifier<double>(new DeepCoralClassifierOptions<double> { TaskType = ClassificationTaskType.MultiLabel }));
    }

    [Fact(Timeout = 120000)]
    public async Task ClassWeights_ForALabelThatDoesNotOccur_AreRejected()
    {
        // The labels are 0 and 1. A weight for class 7 would otherwise be ignored and train an unweighted model.
        await Task.Yield();
        var (x, y) = Moons(20, 0.0, 6);
        var model = new DeepCoralClassifier<double>(new DeepCoralClassifierOptions<double>
        {
            Epochs = 2,
            ClassWeightMode = ClassWeightMode.Custom,
            ClassWeights = new Dictionary<double, double> { [7.0] = 2.0 },
        });

        Assert.Throws<ArgumentException>(() => model.Train(x, y));
    }

    [Fact(Timeout = 120000)]
    public async Task ARefusedRetraining_LeavesTheFittedModelAsItWas()
    {
        await Task.Yield();
        var (x, y) = Moons(20, 0.0, 6);
        var model = new DeepCoralClassifier<double>(new DeepCoralClassifierOptions<double>
        {
            Epochs = 2,
            Seed = 5,
            ClassWeightMode = ClassWeightMode.Custom,
            ClassWeights = new Dictionary<double, double> { [1.0] = 2.0 },
        });
        model.Train(x, y);
        double[] before = Tensor<double>.FromMatrix(model.PredictProbabilities(x)).ToArray();

        // None of these rows has the label that the weight is for.
        var otherLabels = new Vector<double>(Enumerable.Range(0, y.Length).Select(i => 5.0 + (i % 3)).ToArray());
        Assert.Throws<ArgumentException>(() => model.Train(x, otherLabels));

        Assert.Equal(2, model.NumClasses);
        Assert.Equal(before, Tensor<double>.FromMatrix(model.PredictProbabilities(x)).ToArray());
    }
}
