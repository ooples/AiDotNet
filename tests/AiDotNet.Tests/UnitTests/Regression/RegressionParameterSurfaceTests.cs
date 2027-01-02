using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Tests.ModelFamilyTests.Base;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Regression;

/// <summary>
/// Verifies <c>ParameterCount</c>, <c>GetParameters</c>, <c>SetParameters</c>, <c>WithParameters</c>,
/// serialization compatibility, and the lifecycle training-change check across regression models that
/// store numeric weights outside the base kernel or single-tree fields, as well as tree models without
/// a flat trainable parameter vector.
/// </summary>
public sealed class RegressionParameterSurfaceTests
{
    private static (Matrix<double> TrainX, Vector<double> TrainY, Matrix<double> ProbeX) MakeLinearData(
        int seed = 17, int trainRows = 36, int probeRows = 6, int features = 3)
    {
        var rng = new Random(seed);
        var trainX = new Matrix<double>(trainRows, features);
        var trainY = new Vector<double>(trainRows);
        for (int i = 0; i < trainRows; i++)
        {
            double x0 = rng.NextDouble() * 4.0 - 2.0;
            double x1 = rng.NextDouble() * 4.0 - 2.0;
            double x2 = rng.NextDouble() * 4.0 - 2.0;
            trainX[i, 0] = x0;
            trainX[i, 1] = x1;
            trainX[i, 2] = x2;
            trainY[i] = 2.0 * x0 - 1.5 * x1 + 0.75 * x2 + 1.25 + (rng.NextDouble() - 0.5) * 0.1;
        }

        var probeX = new Matrix<double>(probeRows, features);
        for (int i = 0; i < probeRows; i++)
        {
            for (int j = 0; j < features; j++)
            {
                probeX[i, j] = rng.NextDouble() * 4.0 - 2.0;
            }
        }

        return (trainX, trainY, probeX);
    }

    private static (Matrix<double> TrainX, Vector<double> TrainY, Matrix<double> ProbeX) MakeProportionData()
    {
        var (trainX, linearY, probeX) = MakeLinearData(seed: 23);
        var trainY = new Vector<double>(linearY.Length);
        for (int i = 0; i < linearY.Length; i++)
        {
            double p = 1.0 / (1.0 + Math.Exp(-0.4 * linearY[i]));
            trainY[i] = Math.Max(0.05, Math.Min(0.95, p));
        }

        return (trainX, trainY, probeX);
    }

    private static (Matrix<double> TrainX, Vector<double> TrainY, Matrix<double> ProbeX) MakePositiveTimeData()
    {
        var (trainX, linearY, probeX) = MakeLinearData(seed: 31);
        var trainY = new Vector<double>(linearY.Length);
        for (int i = 0; i < linearY.Length; i++)
        {
            trainY[i] = Math.Exp(0.25 * linearY[i]) + 1.0;
        }

        return (trainX, trainY, probeX);
    }

    private static (Matrix<double> TrainX, Vector<double> TrainY, Matrix<double> ProbeX) MakeCountData()
    {
        var (trainX, linearY, probeX) = MakeLinearData(seed: 37);
        var trainY = new Vector<double>(linearY.Length);
        for (int i = 0; i < linearY.Length; i++)
        {
            trainY[i] = i % 3 == 0 ? 0.0 : Math.Max(0.0, Math.Round(Math.Abs(linearY[i]) + 1.0));
        }

        return (trainX, trainY, probeX);
    }

    private static (Matrix<double> TrainX, Vector<double> TrainY, Matrix<double> ProbeX) MakeGroupedData()
    {
        var rng = new Random(41);
        const int trainRows = 36;
        const int probeRows = 6;
        var trainX = new Matrix<double>(trainRows, 3);
        var trainY = new Vector<double>(trainRows);
        for (int i = 0; i < trainRows; i++)
        {
            int group = i % 4;
            double x1 = rng.NextDouble() * 3.0 - 1.5;
            double x2 = rng.NextDouble() * 3.0 - 1.5;
            trainX[i, 0] = group;
            trainX[i, 1] = x1;
            trainX[i, 2] = x2;
            trainY[i] = 1.0 + 1.8 * x1 - 0.9 * x2 + (group - 1.5) * 0.6 + (rng.NextDouble() - 0.5) * 0.05;
        }

        var probeX = new Matrix<double>(probeRows, 3);
        for (int i = 0; i < probeRows; i++)
        {
            probeX[i, 0] = i % 4;
            probeX[i, 1] = rng.NextDouble() * 3.0 - 1.5;
            probeX[i, 2] = rng.NextDouble() * 3.0 - 1.5;
        }

        return (trainX, trainY, probeX);
    }

    private static void AssertNumericParameterRoundTrip(
        Func<IFullModel<double, Matrix<double>, Vector<double>>> create,
        Matrix<double> trainX,
        Vector<double> trainY,
        Matrix<double> probeX)
    {
        using var untrained = create();
        using var model = create();
        double[] beforeParams = untrained.GetParameters().ToArray();
        Assert.Equal(untrained.ParameterCount, beforeParams.Length);
        byte[] beforeBytes = untrained.Serialize();

        model.Train(trainX, trainY);

        double[] trainedParams = model.GetParameters().ToArray();
        Assert.True(trainedParams.Length > 0, $"{model.GetType().Name} should expose non-empty numeric parameters after training.");
        Assert.Equal(model.ParameterCount, trainedParams.Length);
        Assert.False(beforeParams.SequenceEqual(trainedParams),
            $"{model.GetType().Name} GetParameters() did not change after training.");
        Assert.Null(ModelLifecycleGate.CheckTrainingChangesModel(model, probeX, beforeParams, null, beforeBytes));

        double[] baselinePredictions = model.Predict(probeX).ToArray();
        Assert.True(baselinePredictions.All(v => !double.IsNaN(v) && !double.IsInfinity(v)));

        // SetParameters with the exact trained vector preserves predictions bit-for-bit.
        model.SetParameters(new Vector<double>(trainedParams));
        Assert.Equal(baselinePredictions, model.Predict(probeX).ToArray());

        // Perturbing parameters updates both GetParameters() and predictions.
        var perturbed = new double[trainedParams.Length];
        for (int i = 0; i < trainedParams.Length; i++)
        {
            perturbed[i] = trainedParams[i] + 0.15;
        }

        // WithParameters returns an independent copy without mutating the original.
        using var copy = model.WithParameters(new Vector<double>(perturbed));
        Assert.Equal(trainedParams, model.GetParameters().ToArray());
        Assert.Equal(baselinePredictions, model.Predict(probeX).ToArray());
        Assert.Equal(perturbed, copy.GetParameters().ToArray());
        double[] copyPredictions = copy.Predict(probeX).ToArray();
        Assert.False(baselinePredictions.SequenceEqual(copyPredictions),
            $"{model.GetType().Name} WithParameters() did not change predictions.");

        // SetParameters mutates in place and reproduces the copy's predictions.
        model.SetParameters(new Vector<double>(perturbed));
        Assert.Equal(perturbed, model.GetParameters().ToArray());
        Assert.Equal(copyPredictions, model.Predict(probeX).ToArray());

        // Restore original parameters and verify exact recovery.
        model.SetParameters(new Vector<double>(trainedParams));
        Assert.Equal(baselinePredictions, model.Predict(probeX).ToArray());

        // Wrong-length vectors are rejected cleanly.
        var wrongLength = new Vector<double>(trainedParams.Length + 1);
        Assert.Throws<ArgumentException>(() => model.SetParameters(wrongLength));
        Assert.Throws<ArgumentException>(() => model.WithParameters(wrongLength));

        // Serialize / Deserialize preserves both predictions and GetParameters() identically.
        byte[] serialized = model.Serialize();
        using var loaded = create();
        loaded.Deserialize(serialized);
        Assert.Equal(trainedParams, loaded.GetParameters().ToArray());
        Assert.Equal(baselinePredictions, loaded.Predict(probeX).ToArray());
    }

    [Fact]
    public void NeuralNetworkRegression_ReportsAndAcceptsWeights()
    {
        var (x, y, probe) = MakeLinearData();
        AssertNumericParameterRoundTrip(
            () => new NeuralNetworkRegression<double>(
                new NeuralNetworkRegressionOptions<double, Matrix<double>, Vector<double>>
                {
                    LayerSizes = new List<int> { 3, 6, 1 },
                    Epochs = 5,
                    BatchSize = 8,
                    LearningRate = 0.01,
                    Seed = 42
                }),
            x, y, probe);
    }

    [Fact]
    public void MultilayerPerceptronRegression_ReportsAndAcceptsWeights()
    {
        var (x, y, probe) = MakeLinearData();
        AssertNumericParameterRoundTrip(
            () => new MultilayerPerceptronRegression<double>(
                new MultilayerPerceptronOptions<double, Matrix<double>, Vector<double>>
                {
                    LayerSizes = new List<int> { 3, 6, 1 },
                    MaxEpochs = 5,
                    BatchSize = 8,
                    LearningRate = 0.01,
                    Seed = 42
                }),
            x, y, probe);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void BetaRegression_ReportsAndAcceptsWeights(bool variablePrecision)
    {
        var (x, y, probe) = MakeProportionData();
        AssertNumericParameterRoundTrip(
            () => new BetaRegression<double>(new BetaRegressionOptions
            {
                MaxIterations = 15,
                ModelVariablePrecision = variablePrecision
            }),
            x, y, probe);
    }

    [Fact]
    public void DeepSurv_ReportsAndAcceptsWeights()
    {
        var (x, y, probe) = MakePositiveTimeData();
        AssertNumericParameterRoundTrip(
            () => new DeepSurv<double>(new DeepSurvOptions<double>
            {
                NumHiddenLayers = 1,
                HiddenLayerSize = 6,
                Epochs = 5,
                BatchSize = 8,
                UseBatchNormalization = true,
                Seed = 42
            }),
            x, y, probe);
    }

    [Fact]
    public void DeepHit_ReportsAndAcceptsWeights()
    {
        var (x, y, probe) = MakePositiveTimeData();
        AssertNumericParameterRoundTrip(
            () => new DeepHit<double>(new DeepHitOptions<double>
            {
                NumSharedLayers = 1,
                NumCauseLayers = 1,
                HiddenLayerSize = 6,
                NumTimeBins = 5,
                Epochs = 5,
                BatchSize = 8,
                UseBatchNormalization = true,
                Seed = 42
            }),
            x, y, probe);
    }

    [Fact]
    public void GAMLSSRegression_ReportsAndAcceptsWeights()
    {
        var (x, y, probe) = MakeLinearData();
        AssertNumericParameterRoundTrip(
            () => new GAMLSSRegression<double>(new GAMLSSOptions
            {
                MaxOuterIterations = 5,
                Seed = 42
            }),
            x, y, probe);
    }

    [Fact]
    public void ZeroInflatedRegression_ReportsAndAcceptsWeights()
    {
        var (x, y, probe) = MakeCountData();
        AssertNumericParameterRoundTrip(
            () => new ZeroInflatedRegression<double>(new ZeroInflatedRegressionOptions
            {
                MaxIterations = 10
            }),
            x, y, probe);
    }

    [Fact]
    public void MixedEffectsModel_ReportsAndAcceptsWeights()
    {
        var (x, y, probe) = MakeGroupedData();
        AssertNumericParameterRoundTrip(
            () => new MixedEffectsModel<double>(new MixedEffectsModelOptions
            {
                MaxIterations = 10,
                GroupColumnIndex = 0,
                Seed = 42
            }),
            x, y, probe);
    }

    [Fact]
    public void SuperLearner_ReportsAndAcceptsMetaWeights()
    {
        var (x, y, probe) = MakeLinearData();
        AssertNumericParameterRoundTrip(
            () => new SuperLearner<double>(
                new IFullModel<double, Matrix<double>, Vector<double>>[]
                {
                    new RidgeRegression<double>(),
                    new MultipleRegression<double>()
                },
                new SuperLearnerOptions
                {
                    NumFolds = 3,
                    Seed = 42
                }),
            x, y, probe);
    }

    [Fact]
    public void ExplainableBoostingMachineRegression_ReportsAndAcceptsShapeWeights()
    {
        var (x, y, probe) = MakeLinearData();
        AssertNumericParameterRoundTrip(
            () => new ExplainableBoostingMachineRegression<double>(new ExplainableBoostingMachineOptions
            {
                OuterBags = 1,
                NumberOfOuterIterations = 5,
                SmoothingRounds = 1,
                Seed = 42
            }),
            x, y, probe);
    }

    [Fact]
    public void AdaBoostR2AndNGBoost_ExposeMemberTreesThroughBaseSurface()
    {
        var (x, y, probe) = MakeLinearData();
        var factories = new Func<AsyncDecisionTreeRegressionBase<double>>[]
        {
            () => new AdaBoostR2Regression<double>(new AdaBoostR2RegressionOptions
            {
                NumberOfEstimators = 5,
                MaxDepth = 3,
                Seed = 42
            }),
            () => new NGBoostRegression<double>(new NGBoostRegressionOptions<double>
            {
                NumberOfIterations = 5,
                MaxDepth = 2,
                Seed = 42
            })
        };

        foreach (var create in factories)
        {
            using var untrained = create();
            Assert.Equal(0, untrained.ParameterCount);
            Assert.Empty(untrained.GetParameters().ToArray());
            untrained.SetParameters(untrained.GetParameters());

            using var model = create();
            byte[] beforeBytes = untrained.Serialize();
            model.Train(x, y);

            Vector<double> parameters = model.GetParameters();
            Assert.True(parameters.Length > 1, $"{model.GetType().Name} should expose its fitted member trees.");
            Assert.Equal(model.ParameterCount, parameters.Length);
            Assert.Null(ModelLifecycleGate.CheckTrainingChangesModel(
                model, probe, Array.Empty<double>(), null, beforeBytes));

            double[] expected = model.Predict(probe).ToArray();
            using var rebuilt = model.WithParameters(parameters);
            Assert.Equal(expected, rebuilt.Predict(probe).ToArray());

            using var loaded = create();
            loaded.Deserialize(model.Serialize());
            Assert.Equal(expected, loaded.Predict(probe).ToArray());
            Assert.Equal(parameters.ToArray(), loaded.GetParameters().ToArray());
        }
    }

    [Fact]
    public void TreeModelsWithoutFlatParameters_ReportEmptyVectorAndPassGateByAnswers()
    {
        var (x, y, probe) = MakeLinearData();
        var factories = new Func<AsyncDecisionTreeRegressionBase<double>>[]
        {
            () => new ConditionalInferenceTreeRegression<double>(new ConditionalInferenceTreeOptions
            {
                MaxDepth = 3,
                SignificanceLevel = 0.5
            }),
            () => new DARTRegression<double>(new DARTOptions
            {
                NumberOfIterations = 5,
                MaxDepth = 2,
                Seed = 42
            })
        };

        foreach (var create in factories)
        {
            using var untrained = create();
            Assert.Equal(0, untrained.ParameterCount);
            Assert.Empty(untrained.GetParameters().ToArray());
            untrained.SetParameters(untrained.GetParameters());
            Assert.Throws<ArgumentException>(() => untrained.SetParameters(new Vector<double>(1)));

            double[]? startAnswers = ModelLifecycleGate.AnswersOrNull<double, Matrix<double>, Vector<double>>(untrained, probe);
            byte[] beforeBytes = untrained.Serialize();

            using var model = create();
            model.Train(x, y);

            Assert.Equal(0, model.ParameterCount);
            Assert.Empty(model.GetParameters().ToArray());
            model.SetParameters(model.GetParameters());
            Assert.Throws<ArgumentException>(() => model.SetParameters(new Vector<double>(1)));

            Assert.Null(ModelLifecycleGate.CheckTrainingChangesModel(
                model, probe, Array.Empty<double>(), startAnswers, beforeBytes));
        }
    }
}
