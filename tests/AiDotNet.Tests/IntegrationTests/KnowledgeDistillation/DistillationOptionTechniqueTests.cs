using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.ActivationFunctions;
using AiDotNet.Data.Loaders;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.KnowledgeDistillation;

/// <summary>
/// Distillation options that change what the student learns from, through the builder, in memory and streaming. Each is
/// checked against a run whose teacher or labels were changed by hand to what the option should produce: the two must
/// train alike, epoch by epoch, and differently from a run without the option.
/// </summary>
[Collection("TrainingDiagnosticsSequential")]
public class DistillationOptionTechniqueTests
{
    private const int InDim = 3, Classes = 4, Rows = 20, Epochs = 5;
    private const double Smoothing = 0.2;

    // Every row is the same, so which rows a split keeps does not matter.
    private static readonly double[] Row = { 0.5, -0.25, 1.0 };
    private static readonly double[] FirstLogits = { 3.0, 0.0, -1.0, 0.5 };
    private static readonly double[] SecondLogits = { -2.0, 1.0, 2.0, 0.0 };
    private static readonly double[] OneHot = { 0.0, 1.0, 0.0, 0.0 };

    private sealed class ConstantTeacher : ITeacherModel<Tensor<double>, Tensor<double>>
    {
        private readonly double[] _logits;

        public ConstantTeacher(double[] logits) => _logits = logits;

        public int OutputDimension => _logits.Length;

        public Tensor<double> GetLogits(Tensor<double> input) => Repeat(_logits, input.Rank > 1 ? input.Shape[0] : 1);
    }

    private static Tensor<double> Repeat(double[] row, int rows)
    {
        var values = new double[rows * row.Length];
        for (int i = 0; i < rows; i++) Array.Copy(row, 0, values, i * row.Length, row.Length);
        return new Tensor<double>(values, new[] { rows, row.Length });
    }

    private static KnowledgeDistillationOptions<double, Tensor<double>, Tensor<double>> Options(double alpha) => new()
    {
        Alpha = alpha,
        Temperature = 2.0,
        BatchSize = Rows,
        UseEarlyStopping = false,
    };

    /// <summary>Distills a fresh, identically initialized student for every epoch and returns the loss of each.</summary>
    private static async Task<double[]> EpochLosses(
        bool streaming, KnowledgeDistillationOptions<double, Tensor<double>, Tensor<double>> kd, double[] label)
    {
        var run = await Distill(streaming, kd, label);
        Assert.Equal(Epochs, run.Losses.Count);
        return run.Losses.ToArray();
    }

    private static StreamingDataLoader<double, Tensor<double>, Tensor<double>> Loader(double[] label) => new(
        sampleCount: Rows,
        sampleReader: (_, _) => Task.FromResult((
            new Tensor<double>((double[])Row.Clone(), new[] { InDim }),
            new Tensor<double>((double[])label.Clone(), new[] { label.Length }))),
        batchSize: Rows,
        prefetchCount: 1,
        numWorkers: 1);

    /// <summary>
    /// Distills a fresh, identically initialized student: each epoch is one optimizer step. Returns every epoch's loss
    /// and the weights it ended with, and the weights the build left in the student.
    /// </summary>
    private static async Task<(List<double> Losses, List<double[]> Weights, double[] Final)> Distill(
        bool streaming, KnowledgeDistillationOptions<double, Tensor<double>, Tensor<double>> kd, double[] label,
        bool validate = false)
    {
        var losses = new List<double>();
        var weights = new List<double[]>();
        var student = new NeuralNetwork<double>(new NeuralNetworkArchitecture<double>(
            InputType.OneDimensional, NeuralNetworkTaskType.MultiClassClassification,
            inputSize: InDim, outputSize: Classes,
            layers: new List<ILayer<double>>
            {
                new DenseLayer<double>(6, (IActivationFunction<double>)new ReLUActivation<double>()),
                new DenseLayer<double>(Classes, (IActivationFunction<double>)new IdentityActivation<double>()),
            })
        {
            RandomSeed = 11,
        },
        lossFunction: new CrossEntropyWithLogitsLoss<double>());
        kd.OnEpochComplete = (_, loss) =>
        {
            losses.Add(loss);
            weights.Add(student.GetParameters().ToArray());
        };
        var builder = new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(student)
            .ConfigureOptimizer(new AdamOptimizer<double, Tensor<double>, Tensor<double>>(
                null,
                new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>>
                {
                    InitialLearningRate = 0.02,
                    MaxIterations = Epochs,
                    UseAdaptiveLearningRate = false,
                }))
            .ConfigureKnowledgeDistillation(kd);

        if (streaming)
        {
            await builder
                .ConfigureDataLoader(Loader(label), new StreamingTrainingOptions<double, Tensor<double>, Tensor<double>>
                {
                    ValidationLoader = validate ? Loader(label) : null,
                    ValidateEveryNSteps = validate ? 1 : 0,
                })
                .BuildAsync();
        }
        else
        {
            if (validate)
            {
                kd.ValidationInputs = new[] { Repeat(Row, 2) };
                kd.ValidationLabels = new[] { Repeat(label, 2) };
            }

            await builder.BuildAsync(Repeat(Row, Rows), Repeat(label, Rows));
        }

        return (losses, weights, student.GetParameters().ToArray());
    }

    private static void AssertTrainAlike(double[] expected, double[] actual)
    {
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], actual[i], 9);
    }

    private static Vector<ITeacherModel<Tensor<double>, Tensor<double>>> TwoTeachers()
        => new(new ITeacherModel<Tensor<double>, Tensor<double>>[] { new ConstantTeacher(FirstLogits), new ConstantTeacher(SecondLogits) });

    [Theory(Timeout = 120000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Teachers_TeachTheirWeightedAverage(bool streaming)
    {
        await Task.Yield();

        async Task<double[]> Averaged(double first)
        {
            var kd = Options(alpha: 0.0);
            kd.Teacher = new ConstantTeacher(FirstLogits.Zip(SecondLogits, (a, b) => first * a + (1.0 - first) * b).ToArray());
            return await EpochLosses(streaming, kd, OneHot);
        }

        async Task<double[]> Ensemble(Vector<double>? weights)
        {
            var kd = Options(alpha: 0.0);
            kd.Teachers = TwoTeachers();
            kd.EnsembleWeights = weights;
            return await EpochLosses(streaming, kd, OneHot);
        }

        var weighted = await Ensemble(new Vector<double>(new[] { 0.75, 0.25 }));
        var uniform = await Ensemble(null);
        AssertTrainAlike(await Averaged(0.75), weighted);
        AssertTrainAlike(await Averaged(0.5), uniform);
        Assert.NotEqual(uniform[0], weighted[0], 3);
    }

    public static IEnumerable<object[]> BadWeights() => new[]
    {
        new object[] { new[] { 1.0 } },
        new object[] { new[] { 1.5, -0.5 } },
        new object[] { new[] { 0.5, 0.4 } },
        new object[] { new[] { double.NaN, 0.5 } },
    };

    [Theory(Timeout = 120000)]
    [MemberData(nameof(BadWeights))]
    public async Task EnsembleWeights_MustMatchTheTeachersAndSumToOne(double[] weights)
    {
        await Task.Yield();
        foreach (bool streaming in new[] { false, true })
        {
            var kd = Options(alpha: 0.0);
            kd.Teachers = TwoTeachers();
            kd.EnsembleWeights = new Vector<double>(weights);
            await Assert.ThrowsAnyAsync<ArgumentException>(() => EpochLosses(streaming, kd, OneHot));
        }
    }

    [Fact(Timeout = 120000)]
    public async Task Teachers_CannotBeCombinedWithAnotherTeacher()
    {
        await Task.Yield();
        var kd = Options(alpha: 0.0);
        kd.Teachers = TwoTeachers();
        kd.Teacher = new ConstantTeacher(FirstLogits);
        await Assert.ThrowsAnyAsync<ArgumentException>(() => EpochLosses(streaming: false, kd, OneHot));
    }

    [Theory(Timeout = 120000)]
    [InlineData(false, false)]
    [InlineData(false, true)]
    [InlineData(true, false)]
    [InlineData(true, true)]
    public async Task LabelSmoothing_SmoothsTheHardLabelsOnly(bool streaming, bool classIndexLabels)
    {
        await Task.Yield();
        var smoothedByHand = OneHot.Select(y => (1.0 - Smoothing) * y + Smoothing / Classes).ToArray();
        var label = classIndexLabels ? new[] { (double)Array.IndexOf(OneHot, 1.0) } : OneHot;

        async Task<double[]> Run(double alpha, bool smooth, double[] labels)
        {
            var kd = Options(alpha);
            kd.Teacher = new ConstantTeacher(FirstLogits);
            kd.UseLabelSmoothing = smooth;
            kd.LabelSmoothingFactor = Smoothing;
            return await EpochLosses(streaming, kd, labels);
        }

        var smoothed = await Run(alpha: 0.5, smooth: true, label);
        AssertTrainAlike(await Run(alpha: 0.5, smooth: false, smoothedByHand), smoothed);
        Assert.NotEqual((await Run(alpha: 0.5, smooth: false, label))[0], smoothed[0], 3);

        // With no weight on the hard labels, only the teacher's targets are left, and those are not smoothed.
        AssertTrainAlike(await Run(alpha: 0.0, smooth: false, label), await Run(alpha: 0.0, smooth: true, label));
    }

    [Theory(Timeout = 120000)]
    [InlineData(false, false)]
    [InlineData(false, true)]
    [InlineData(true, false)]
    [InlineData(true, true)]
    public async Task Ema_ReturnsTheAverageOfTheWeights_AndLeavesTrainingAlone(bool streaming, bool validate)
    {
        await Task.Yield();
        const double decay = 0.6;

        async Task<(List<double> Losses, List<double[]> Weights, double[] Final)> Run(bool average)
        {
            var kd = Options(alpha: 0.5);
            kd.Teacher = new ConstantTeacher(FirstLogits);
            kd.UseEMA = average;
            kd.EMADecay = decay;
            return await Distill(streaming, kd, OneHot, validate);
        }

        var plain = await Run(average: false);
        var averaged = await Run(average: true);

        // Neither the averaging nor validating the average changes a single optimizer step.
        Assert.Equal(Epochs, averaged.Losses.Count);
        AssertTrainAlike(plain.Losses.ToArray(), averaged.Losses.ToArray());
        for (int epoch = 0; epoch < Epochs; epoch++) AssertTrainAlike(plain.Weights[epoch], averaged.Weights[epoch]);

        var expected = averaged.Weights[0];
        foreach (var weights in averaged.Weights.Skip(1))
            expected = expected.Zip(weights, (mean, weight) => decay * mean + (1.0 - decay) * weight).ToArray();
        AssertTrainAlike(expected, averaged.Final);
        AssertTrainAlike(plain.Weights[Epochs - 1], plain.Final);
        Assert.True(plain.Final.Zip(averaged.Final, (a, b) => Math.Abs(a - b)).Max() > 1e-3);
    }

    [Theory(Timeout = 120000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Ema_IsWhatValidationJudges(bool streaming)
    {
        await Task.Yield();
        const int patience = 2;

        async Task<int> EpochsRun(double decay)
        {
            var kd = Options(alpha: 1.0);
            kd.Teacher = new ConstantTeacher(FirstLogits);
            kd.UseEMA = true;
            kd.EMADecay = decay;
            kd.UseEarlyStopping = true;
            kd.EarlyStoppingPatience = patience;
            kd.EarlyStoppingMinDelta = 0.0;
            return (await Distill(streaming, kd, OneHot, validate: true)).Losses.Count;
        }

        // A decay of 0 averages nothing: the validation loss follows training down, and every epoch runs. A decay of 1
        // keeps the first step's weights, whose validation loss never improves, though training goes on improving.
        Assert.Equal(Epochs, await EpochsRun(decay: 0.0));
        Assert.Equal(1 + patience, await EpochsRun(decay: 1.0));
    }
}
