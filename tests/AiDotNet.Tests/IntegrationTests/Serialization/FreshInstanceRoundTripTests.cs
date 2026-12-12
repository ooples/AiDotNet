using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using System.Threading.Tasks;
using AiDotNet.AnomalyDetection;
using AiDotNet.AutoML;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.MetaLearning.Algorithms;
using AiDotNet.MetaLearning.Models;
using AiDotNet.MetaLearning.Options;
using AiDotNet.Tensors.Helpers;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.Serialization;

/// <summary>
/// Saves a trained model and loads it into a freshly constructed instance -- the path a model takes when it is read
/// back from disk in a new process -- and checks that the loaded model predicts exactly as the saved one did.
/// </summary>
public class FreshInstanceRoundTripTests
{
    private static Matrix<double> AnomalyData()
    {
        var random = new Random(11);
        var x = new Matrix<double>(48, 4);
        for (int i = 0; i < x.Rows; i++)
        {
            for (int j = 0; j < x.Columns; j++)
            {
                x[i, j] = random.NextDouble() + (i >= 44 ? 5.0 : 0.0);
            }
        }
        return x;
    }

    private static object Construct(Type type)
    {
        var constructor = type.GetConstructors()
            .Where(c => c.GetParameters().All(p => p.IsOptional))
            .OrderBy(c => c.GetParameters().Length)
            .First();
        return constructor.Invoke(BindingFlags.OptionalParamBinding, null,
            constructor.GetParameters().Select(_ => Type.Missing).ToArray(), null);
    }

    /// <summary>Every neural and ensemble anomaly detector, the two families whose fitted structure is built by Fit.</summary>
    public static IEnumerable<object[]> FitShapedAnomalyDetectors()
        => typeof(AnomalyDetectorBase<>).Assembly.GetTypes()
            .Where(t => t is { IsAbstract: false, IsGenericTypeDefinition: true, Namespace: not null }
                && t.GetGenericArguments().Length == 1
                && (t.Namespace == "AiDotNet.AnomalyDetection.NeuralNetwork" || t.Namespace == "AiDotNet.AnomalyDetection.Ensemble")
                && t.GetInterfaces().Any(i => i.IsGenericType && i.GetGenericTypeDefinition() == typeof(IAnomalyDetector<>)))
            .OrderBy(t => t.Name)
            .Select(t => new object[] { t.Name });

    [Theory(Timeout = 300000)]
    [MemberData(nameof(FitShapedAnomalyDetectors))]
    public async Task AnomalyDetector_LoadsIntoFreshInstance(string typeName)
    {
        await Task.Yield();
        var open = typeof(AnomalyDetectorBase<>).Assembly.GetTypes()
            .Single(t => t.Name == typeName && t.Namespace is "AiDotNet.AnomalyDetection.NeuralNetwork" or "AiDotNet.AnomalyDetection.Ensemble");
        var type = open.MakeGenericType(typeof(double));
        var x = AnomalyData();

        var trained = (IAnomalyDetector<double>)Construct(type);
        trained.Fit(x);
        var expected = trained.ScoreAnomalies(x);
        var bytes = ((IModelSerializer)trained).Serialize();

        var fresh = (IAnomalyDetector<double>)Construct(type);
        ((IModelSerializer)fresh).Deserialize(bytes);
        var actual = fresh.ScoreAnomalies(x);

        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.Equal(expected[i], actual[i], 9);
        }
        Assert.Equal(trained.Predict(x).ToArray(), fresh.Predict(x).ToArray());
    }

    [Fact(Timeout = 120000)]
    public async Task AutoML_LoadsIntoFreshInstance()
    {
        var trainX = new Matrix<double>(20, 2);
        var trainY = new Vector<double>(20);
        for (int i = 0; i < 20; i++)
        {
            trainX[i, 0] = i;
            trainX[i, 1] = i * i;
            trainY[i] = 2.0 * i + 3.0 * i * i;
        }

        var valX = new Matrix<double>(10, 2);
        var valY = new Vector<double>(10);
        for (int i = 0; i < 10; i++)
        {
            double v = i + 0.25;
            valX[i, 0] = v;
            valX[i, 1] = v * v;
            valY[i] = 2.0 * v + 3.0 * v * v;
        }

        var autoML = new BayesianOptimizationAutoML<double, Matrix<double>, Vector<double>>(random: RandomHelper.CreateSeededRandom(123));
        autoML.TrialLimit = 3;
        autoML.SetCandidateModels(new List<Type> { typeof(AiDotNet.Regression.MultipleRegression<>) });
        await autoML.SearchAsync(trainX, trainY, valX, valY, TimeSpan.FromSeconds(10));
        var expected = autoML.Predict(valX);
        var bytes = autoML.Serialize();

        var fresh = new BayesianOptimizationAutoML<double, Matrix<double>, Vector<double>>();
        fresh.Deserialize(bytes);

        Assert.NotNull(fresh.BestModel);
        Assert.IsType(autoML.BestModel?.GetType() ?? typeof(object), fresh.BestModel);
        Assert.Equal(autoML.BestScore, fresh.BestScore);
        var actual = fresh.Predict(valX);
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.Equal(expected[i], actual[i], 9);
        }
    }

    [Fact(Timeout = 120000)]
    public async Task AutoML_LoadReplacesASelectedModelOfAnotherType()
    {
        var trainX = new Matrix<double>(20, 2);
        var trainY = new Vector<double>(20);
        for (int i = 0; i < 20; i++)
        {
            trainX[i, 0] = i;
            trainX[i, 1] = i * i;
            trainY[i] = 2.0 * i + 3.0 * i * i;
        }

        async Task<BayesianOptimizationAutoML<double, Matrix<double>, Vector<double>>> Search(Type candidate)
        {
            var search = new BayesianOptimizationAutoML<double, Matrix<double>, Vector<double>>(random: RandomHelper.CreateSeededRandom(123));
            search.TrialLimit = 2;
            search.SetCandidateModels(new List<Type> { candidate });
            await search.SearchAsync(trainX, trainY, trainX, trainY, TimeSpan.FromSeconds(10));
            return search;
        }

        var tree = await Search(typeof(AiDotNet.Regression.DecisionTreeRegression<>));
        var expected = tree.Predict(trainX);
        var bytes = tree.Serialize();

        // A destination whose own winner is a different, equally valid candidate: the payload's recorded type wins.
        var destination = await Search(typeof(AiDotNet.Regression.MultipleRegression<>));
        Assert.IsNotType(tree.BestModel?.GetType() ?? typeof(object), destination.BestModel);
        destination.Deserialize(bytes);

        Assert.IsType(tree.BestModel?.GetType() ?? typeof(object), destination.BestModel);
        Assert.Equal(expected.ToArray(), destination.Predict(trainX).ToArray());
    }

    [Fact(Timeout = 120000)]
    public async Task ETPN_LoadsACheckpointWithAnotherTransformDim()
    {
        await Task.Yield();
        ETPNAlgorithm<double, Matrix<double>, Vector<double>> Create(int width, int transformDim)
            => new(new ETPNOptions<double, Matrix<double>, Vector<double>>(new LinearVectorModel(width))
            {
                TransformDim = transformDim,
                RandomSeed = 7
            });

        // Same inner width, different TransformDim: only the restored options can size the projection.
        var saved = Create(width: 3, transformDim: 2);
        var sameWidth = Create(width: 3, transformDim: 4);
        sameWidth.Deserialize(saved.Serialize());
        Assert.Equal(2, ((ETPNOptions<double, Matrix<double>, Vector<double>>)sameWidth.Options).TransformDim);
        Assert.Equal(saved.GetParameters().ToArray(), sameWidth.GetParameters().ToArray());

        // Both differ: the layout rebuild runs before the saved options are installed.
        var otherWidth = Create(width: 5, transformDim: 4);
        otherWidth.Deserialize(saved.Serialize());
        Assert.Equal(saved.GetParameters().ToArray(), otherWidth.GetParameters().ToArray());
    }

    [Fact(Timeout = 120000)]
    public async Task MetaLearner_DirectDeserializeAdoptsTheSavedNeuralArchitecture()
    {
        await Task.Yield();
        static AiDotNet.NeuralNetworks.NeuralNetwork<double> Network(int inputs)
            => new(new AiDotNet.NeuralNetworks.NeuralNetworkArchitecture<double>(
                InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: inputs, outputSize: 1));
        static MAMLAlgorithm<double, Tensor<double>, Tensor<double>> Learner(int inputs)
            => new(new MAMLOptions<double, Tensor<double>, Tensor<double>>(Network(inputs)));

        var saved = Learner(inputs: 2);
        var fresh = Learner(inputs: 4);
        fresh.Deserialize(saved.Serialize());

        var restored = Assert.IsAssignableFrom<AiDotNet.NeuralNetworks.NeuralNetwork<double>>(fresh.GetMetaModel());
        Assert.Equal(2, restored.Architecture.InputSize);
    }

    [Fact(Timeout = 120000)]
    public async Task SEAL_LoadsIntoInstanceWithDifferentAdaptiveSetting()
    {
        await Task.Yield();
        SEALAlgorithm<double, Matrix<double>, Vector<double>> Create(bool adaptive)
            => new(new SEALOptions<double, Matrix<double>, Vector<double>>(new LinearVectorModel(2))
            {
                UseAdaptiveInnerLR = adaptive,
                AdaptiveLearningRateMode = SEALAdaptiveLearningRateMode.RunningMean
            });

        var saved = Create(adaptive: true);
        var bytes = saved.Serialize();

        var fresh = Create(adaptive: false);
        fresh.Deserialize(bytes);

        Assert.Equal(saved.GetParameters().ToArray(), fresh.GetParameters().ToArray());
        // Both instances start from identical LinearVectorModel(2) parameters, so the comparison above would pass
        // even if Deserialize did nothing; the restored adaptive setting is what shows the options came back.
        Assert.True(((SEALOptions<double, Matrix<double>, Vector<double>>)fresh.Options).UseAdaptiveInnerLR);
        Assert.True(((SEALOptions<double, Matrix<double>, Vector<double>>)fresh.GetOptions()).UseAdaptiveInnerLR);
    }

    [Theory(Timeout = 300000)]
    [MemberData(nameof(FitShapedAnomalyDetectors))]
    public async Task AnomalyDetector_FreshLoadContinuesTheSavedRandomSequence(string typeName)
    {
        // Restore-time weight allocation must not consume the restored generator: a fresh load and the saved
        // instance have to draw the same numbers when they are fitted again.
        await Task.Yield();
        var open = typeof(AnomalyDetectorBase<>).Assembly.GetTypes()
            .Single(t => t.Name == typeName && t.Namespace is "AiDotNet.AnomalyDetection.NeuralNetwork" or "AiDotNet.AnomalyDetection.Ensemble");
        var type = open.MakeGenericType(typeof(double));
        var x = AnomalyData();

        var trained = (IAnomalyDetector<double>)Construct(type);
        trained.Fit(x);
        var bytes = ((IModelSerializer)trained).Serialize();
        var fresh = (IAnomalyDetector<double>)Construct(type);
        ((IModelSerializer)fresh).Deserialize(bytes);

        trained.Fit(x);
        fresh.Fit(x);
        Assert.Equal(trained.ScoreAnomalies(x).ToArray(), fresh.ScoreAnomalies(x).ToArray());
    }
}
