using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Attributes;
using AiDotNet.Data.Loaders;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;
using AiDotNet.Preprocessing.Scalers;
using AiDotNet.Regression;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.Base;

/// <summary>What the model gates accept and how they describe a value.</summary>
public sealed class ModelGateChecksTests
{
    [Fact]
    public void RuntimeSourceResolvesOnlyTheDocumentedWorkerLimit()
    {
        const string setting = "Options.MaxDegreeOfParallelism";
        const string source = "Environment.ProcessorCount";
        string count = Environment.ProcessorCount.ToString(System.Globalization.CultureInfo.InvariantCulture);
        string other = count == "2" ? "4" : "2";
        Assert.Equal(count, TrainingDefaultsGate.SourceValue(setting, source));
        Assert.NotEqual(other, TrainingDefaultsGate.SourceValue(setting, source));
        Assert.Equal(other, TrainingDefaultsGate.SourceValue(setting, other));
        Assert.Equal(source, TrainingDefaultsGate.SourceValue("Options.BatchSize", source));
    }

    [Fact]
    public void DefaultsReadTheFittedScheduleWithoutReplacingTheCallersSchedule()
    {
        using var network = new NeuralNetwork<double>(new NeuralNetworkArchitecture<double>(
            InputType.OneDimensional, NeuralNetworkTaskType.Regression, NetworkComplexity.Simple, inputSize: 4, outputSize: 1));
        var recipe = new PaperOptimizerAttribute(OptimizerKind.Adam)
        {
            LearningRate = 0.001, Schedule = LearningRateSchedulerType.MultiStep,
            MilestoneFractions = new[] { 0.75, 0.90 }, DecayRate = 0.1
        };
        var optimizer = Assert.IsAssignableFrom<GradientBasedOptimizerBase<double, Tensor<double>, Tensor<double>>>(
            PaperOptimizerFactory.CreateFromRecipe<double, Tensor<double>, Tensor<double>>(network, recipe));
        Assert.IsType<ConstantLRScheduler>(optimizer.LearningRateScheduler);
        TrainingDefaultsGate.PrepareSchedule(optimizer);
        Assert.IsType<MultiStepLRScheduler>(optimizer.LearningRateScheduler);

        var custom = new ConstantLRScheduler(0.002);
        optimizer.SetLearningRateScheduler(custom);
        TrainingDefaultsGate.PrepareSchedule(optimizer);
        Assert.Same(custom, optimizer.LearningRateScheduler);
    }

    [Fact]
    public async Task ResultCloneChecksTheFittedTransformsAndRejectsEvenOneBitOfDrift()
    {
        var x = new Matrix<double>(new double[,] { { 1 }, { 2 }, { 3 }, { 4 }, { 5 }, { 6 }, { 7 }, { 8 }, { 9 }, { 10 } });
        var y = new Vector<double>(new double[] { 6000, 7000, 8000, 9000, 10000, 11000, 12000, 13000, 14000, 15000 });
        using var result = await new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(new MultipleRegression<double>())
            .ConfigureDataLoader(DataLoaders.FromMatrixVector(x, y))
            .ConfigurePreprocessing(new StandardScaler<double>())
            .ConfigureTargetScaling()
            .BuildAsync();

        var probe = new Matrix<double>(new double[,] { { 3.25 }, { 8.75 } });
        var expected = result.Predict(probe).ToArray();
        Assert.True(expected[0] > 5000 && expected[1] > expected[0]);
        Assert.Null(ModelLifecycleGate.CheckResultClone(result, probe, expected));
        Assert.Equal(expected, result.Predict(probe).ToArray());

        var changed = (double[])expected.Clone();
        changed[0] = BitConverter.Int64BitsToDouble(BitConverter.DoubleToInt64Bits(changed[0]) + 1);
        Assert.Contains("the cloned result differs", ModelLifecycleGate.CheckResultClone(result, probe, changed));
        Assert.Equal(expected, result.Predict(probe).ToArray());
    }

    [Theory]
    [InlineData(double.NaN, false)]
    [InlineData(double.NaN, true)]
    [InlineData(double.PositiveInfinity, false)]
    public void EqualAnswersThatAreNotFinite_AreNoAgreement(double answer, bool infinityIsAnAnswer)
        => Assert.Contains("not finite",
            ModelLifecycleGate.Difference<double>(new[] { 1, answer }, new[] { 1, answer }, 0, infinityIsAnAnswer));

    [Fact]
    public void AnInfiniteSurvivalTime_IsAnAnswer()
    {
        double[] times = { 1, double.PositiveInfinity };
        Assert.Null(ModelLifecycleGate.Difference<double>(times, new[] { 1, double.PositiveInfinity }, 0, infinityIsAnAnswer: true));
        // The infinite time is no measure of how much the other one may round.
        string? difference = ModelLifecycleGate.Difference<double>(times, new[] { 2, double.PositiveInfinity }, 0, infinityIsAnAnswer: true);
        Assert.Contains("other answers:", difference);
        Assert.NotNull(ModelLifecycleGate.Difference<double>(times, new double[] { 1, 5 }, 0, infinityIsAnAnswer: true));
    }

    [Theory]
    [InlineData(double.PositiveInfinity, 5)]
    [InlineData(5, double.PositiveInfinity)]
    [InlineData(double.PositiveInfinity, double.NegativeInfinity)]
    public void AnInfiniteTimeThatChanges_IsADifference_WhateverTheTolerance(double before, double after)
    {
        Assert.NotNull(ModelLifecycleGate.Difference<double>(new[] { before }, new[] { after }, 1e-3, infinityIsAnAnswer: true));
        Assert.Null(ModelLifecycleGate.Difference<double>(new[] { before }, new[] { before }, 1e-3, infinityIsAnAnswer: true));
    }

    /// <summary>After a failed program the other compiled plan still answers; after a wrong one nothing compiled does.</summary>
    [Theory]
    [InlineData("InvalidOperationException: no kernel.", false)]
    [InlineData("the compiled program answers differently from the network on a new input. Predictions run uncompiled.", true)]
    public void AFailedProgram_IsNoUncompiledPrediction(string reason, bool uncompiled)
    {
        using var listener = new ModelLifecycleGate.FallbackListener(typeof(ModelGateChecksTests));
        listener.WriteLine($"Program tier disabled for {typeof(ModelGateChecksTests).FullName}: {reason}");
        Assert.Equal(uncompiled, listener.First is not null);
    }

    /// <summary>The name of the array type stayed the same when a value changed, so the list did not see the change.</summary>
    [Fact]
    public void AnArrayOfOwnEnumValues_IsDescribedByItsValues()
        => Assert.Equal("[MaxPool, AvgPool]", TrainingDefaultsGate.Describe(new[] { NHiTSPoolingMode.MaxPool, NHiTSPoolingMode.AvgPool }));

    [Fact]
    public void ParameterFreeModel_WhoseAnswersChange_PassesTrainingChangesCheck()
    {
        var probe = new Matrix<double>(new double[,] { { 1.0, 2.0 }, { 3.0, 4.0 } });
        var target = new Vector<double>(new double[] { 5.0, 11.0 });
        using var untrained = new GateStubRegressor(hasParameters: false, changeAnswersOnTrain: true, refusePredictBeforeTrain: false);
        using var trained = new GateStubRegressor(hasParameters: false, changeAnswersOnTrain: true, refusePredictBeforeTrain: false);
        double[] startWeights = untrained.GetParameters().ToArray();
        double[]? startAnswers = ModelLifecycleGate.AnswersOrNull<double, Matrix<double>, Vector<double>>(untrained, probe);
        byte[] startState = untrained.Serialize();

        trained.Train(probe, target);
        Assert.Null(ModelLifecycleGate.CheckTrainingChangesModel(trained, probe, startWeights, startAnswers, startState));
    }

    [Fact]
    public void ParameterFreeModel_WhoseAnswersDoNotChange_StillFailsTrainingChangesCheck()
    {
        var probe = new Matrix<double>(new double[,] { { 1.0, 2.0 }, { 3.0, 4.0 } });
        var target = new Vector<double>(new double[] { 5.0, 11.0 });
        using var untrained = new GateStubRegressor(hasParameters: false, changeAnswersOnTrain: false, refusePredictBeforeTrain: false);
        using var trained = new GateStubRegressor(hasParameters: false, changeAnswersOnTrain: false, refusePredictBeforeTrain: false);
        double[] startWeights = untrained.GetParameters().ToArray();
        double[]? startAnswers = ModelLifecycleGate.AnswersOrNull<double, Matrix<double>, Vector<double>>(untrained, probe);
        byte[] startState = untrained.Serialize();

        // Even though Train mutates serialized state (e.g. a fit counter), predictions stayed identical.
        trained.Train(probe, target);
        Assert.False(startState.SequenceEqual(trained.Serialize()));
        string? failure = ModelLifecycleGate.CheckTrainingChangesModel(trained, probe, startWeights, startAnswers, startState);
        Assert.Equal("training changed no answer", failure);
    }

    [Fact]
    public void ParameterFreeModel_ThatRefusesUntrainedPredict_PassesOnceTrainedProducesFiniteAnswers()
    {
        var probe = new Matrix<double>(new double[,] { { 1.0, 2.0 }, { 3.0, 4.0 } });
        var target = new Vector<double>(new double[] { 5.0, 11.0 });
        using var untrained = new GateStubRegressor(hasParameters: false, changeAnswersOnTrain: true, refusePredictBeforeTrain: true);
        using var trained = new GateStubRegressor(hasParameters: false, changeAnswersOnTrain: true, refusePredictBeforeTrain: true);
        double[] startWeights = untrained.GetParameters().ToArray();
        double[]? startAnswers = ModelLifecycleGate.AnswersOrNull<double, Matrix<double>, Vector<double>>(untrained, probe);
        Assert.Null(startAnswers);
        byte[] startState = untrained.Serialize();

        trained.Train(probe, target);
        Assert.Null(ModelLifecycleGate.CheckTrainingChangesModel(trained, probe, startWeights, startAnswers, startState));
    }

    [Fact]
    public void ParametricModel_WhoseWeightsDoNotChange_FailsTrainingChangesCheck()
    {
        var probe = new Matrix<double>(new double[,] { { 1.0, 2.0 }, { 3.0, 4.0 } });
        var target = new Vector<double>(new double[] { 5.0, 11.0 });
        using var untrained = new GateStubRegressor(hasParameters: true, changeAnswersOnTrain: true, refusePredictBeforeTrain: false);
        using var trained = new GateStubRegressor(hasParameters: true, changeAnswersOnTrain: true, refusePredictBeforeTrain: false);
        double[] startWeights = untrained.GetParameters().ToArray();
        byte[] startState = untrained.Serialize();

        trained.Train(probe, target);
        string? failure = ModelLifecycleGate.CheckTrainingChangesModel(trained, probe, startWeights, null, startState);
        Assert.Equal("training changed no weight", failure);
    }

    private sealed class GateStubRegressor : NonLinearRegressionBase<double>
    {
        private readonly bool _hasParameters;
        private readonly bool _changeAnswersOnTrain;
        private readonly bool _refusePredictBeforeTrain;
        private int _fitCount;
        private double _offset;

        public GateStubRegressor(bool hasParameters, bool changeAnswersOnTrain, bool refusePredictBeforeTrain)
        {
            _hasParameters = hasParameters;
            _changeAnswersOnTrain = changeAnswersOnTrain;
            _refusePredictBeforeTrain = refusePredictBeforeTrain;
        }

        public override long ParameterCount => _hasParameters ? 2 : 0;

        public override Vector<double> GetParameters()
            => _hasParameters ? new Vector<double>(new[] { 1.0, 2.0 }) : new Vector<double>(0);

        public override void Train(Matrix<double> x, Vector<double> y)
        {
            _fitCount++;
            if (_changeAnswersOnTrain)
            {
                _offset += 3.5;
            }
        }

        protected override void OptimizeModel(Matrix<double> x, Vector<double> y) => Train(x, y);

        public override Vector<double> Predict(Matrix<double> input)
        {
            if (_refusePredictBeforeTrain && _fitCount == 0)
            {
                throw new InvalidOperationException("Model must be trained before making predictions.");
            }

            var output = new double[input.Rows];
            for (int i = 0; i < input.Rows; i++)
            {
                output[i] = input[i, 0] + _offset;
            }

            return new Vector<double>(output);
        }

        public override byte[] Serialize() => BitConverter.GetBytes(_fitCount).Concat(BitConverter.GetBytes(_offset)).ToArray();

        public override void Deserialize(byte[] modelData)
        {
            _fitCount = BitConverter.ToInt32(modelData, 0);
            _offset = BitConverter.ToDouble(modelData, sizeof(int));
        }

        protected override IFullModel<double, Matrix<double>, Vector<double>> CreateInstance()
            => new GateStubRegressor(_hasParameters, _changeAnswersOnTrain, _refusePredictBeforeTrain);
    }
}
