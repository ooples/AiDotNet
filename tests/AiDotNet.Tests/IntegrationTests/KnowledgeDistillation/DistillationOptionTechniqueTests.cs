using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.ActivationFunctions;
using AiDotNet.CheckpointManagement;
using AiDotNet.Data.Loaders;
using AiDotNet.Deployment.Optimization.Quantization;
using AiDotNet.DistributedTraining;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.KnowledgeDistillation.Privileged;
using AiDotNet.KnowledgeDistillation.Strategies;
using AiDotNet.KnowledgeDistillation.Teachers;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.LoRA;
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

        public int Calls { get; private set; }

        public Tensor<double> GetLogits(Tensor<double> input)
        {
            Calls++;
            return Repeat(_logits, input.Rank > 1 ? input.Shape[0] : 1);
        }
    }

    private static Tensor<double> Repeat(double[] row, int rows, int[]? shape = null)
    {
        var values = new double[rows * row.Length];
        for (int i = 0; i < rows; i++) Array.Copy(row, 0, values, i * row.Length, row.Length);
        return new Tensor<double>(values, new[] { rows }.Concat(shape ?? new[] { row.Length }).ToArray());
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

    private static StreamingDataLoader<double, Tensor<double>, Tensor<double>> Loader(
        double[] label, double[] row, int[] shape, int rows = Rows) => new(
        sampleCount: rows,
        sampleReader: (_, _) => Task.FromResult((
            new Tensor<double>((double[])row.Clone(), shape),
            new Tensor<double>((double[])label.Clone(), new[] { label.Length }))),
        batchSize: Rows,
        prefetchCount: 1,
        numWorkers: 1);

    private static NeuralNetwork<double> Student(int seed = 11) => new(
        new NeuralNetworkArchitecture<double>(
            InputType.OneDimensional, NeuralNetworkTaskType.MultiClassClassification,
            inputSize: InDim, outputSize: Classes,
            layers: new List<ILayer<double>>
            {
                new DenseLayer<double>(6, (IActivationFunction<double>)new ReLUActivation<double>()),
                new DenseLayer<double>(Classes, (IActivationFunction<double>)new IdentityActivation<double>()),
            })
        {
            RandomSeed = seed,
        },
        lossFunction: new CrossEntropyWithLogitsLoss<double>());

    /// <summary>
    /// Distills a fresh, identically initialized student (or the given one, on the given sample): each epoch is one
    /// optimizer step. Returns every epoch's loss
    /// and the weights it ended with, and the weights the build left in the student.
    /// </summary>
    private static async Task<(List<double> Losses, List<double[]> Weights, double[] Final)> Distill(
        bool streaming, KnowledgeDistillationOptions<double, Tensor<double>, Tensor<double>> kd, double[] label,
        bool validate = false, NeuralNetworkBase<double>? given = null, double[]? sample = null, int[]? sampleShape = null,
        string? checkpoints = null, long? maxSteps = null, bool resume = false, ILoRAConfiguration<double>? lora = null,
        int rows = Rows, ICommunicationBackend<double>? rank = null, DistributedStrategy strategy = DistributedStrategy.DDP,
        QuantizationConfiguration? quantization = null)
    {
        var row = sample ?? Row;
        var shape = sampleShape ?? new[] { row.Length };
        var losses = new List<double>();
        var weights = new List<double[]>();
        var student = given ?? Student();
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

        if (lora is not null) builder.ConfigureLoRA(lora);
        if (quantization is not null)
            builder.ConfigureQuantization(new Int8Quantizer<double, Tensor<double>, Tensor<double>>(quantization));
        if (rank is not null) builder.ConfigureDistributedTraining(rank, strategy);

        if (checkpoints is not null)
        {
            var manager = new CheckpointManager<double, Tensor<double>, Tensor<double>>(checkpoints);
            manager.ConfigureAutoCheckpointing(saveFrequency: 1000, keepLast: 3, saveOnImprovement: false);
            builder.ConfigureCheckpointManager(manager);
        }

        if (streaming)
        {
            await builder
                .ConfigureDataLoader(Loader(label, row, shape, rows), new StreamingTrainingOptions<double, Tensor<double>, Tensor<double>>
                {
                    ValidationLoader = validate ? Loader(label, row, shape) : null,
                    ValidateEveryNSteps = validate ? 1 : 0,
                    Seed = checkpoints is null ? null : 5,
                    MaxSteps = maxSteps,
                    ResumeFromLatestCheckpoint = resume,
                })
                .BuildAsync();
        }
        else
        {
            if (validate)
            {
                kd.ValidationInputs = new[] { Repeat(row, 2, shape) };
                kd.ValidationLabels = new[] { Repeat(label, 2) };
            }

            await builder.BuildAsync(Repeat(row, Rows, shape), Repeat(label, Rows));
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

    private const int Side = 4;
    private static readonly int[] ImageShape = { 1, Side, Side };
    private static readonly double[] Image =
        Enumerable.Range(0, Side * Side).Select(i => Math.Sin(1.7 * i) + 0.3 * i / Side).ToArray();

    private static readonly string ConvolutionName = $"Layer_0_{typeof(ConvolutionalLayer<double>).Name}";

    private static ConvolutionalNeuralNetwork<double> Convolutional(int channels, int seed) => new(
        new NeuralNetworkArchitecture<double>(
            inputType: InputType.ThreeDimensional, taskType: NeuralNetworkTaskType.MultiClassClassification,
            inputHeight: Side, inputWidth: Side, inputDepth: 1, outputSize: Classes,
            layers: new List<ILayer<double>>
            {
                new ConvolutionalLayer<double>(outputDepth: channels, kernelSize: 3, stride: 1, padding: 1,
                    activationFunction: new IdentityActivation<double>()),
                new FlattenLayer<double>(),
                new DenseLayer<double>(Classes, (IActivationFunction<double>)new IdentityActivation<double>()),
            })
        {
            RandomSeed = seed,
        });

    /// <summary>The first sample's attention map of the convolution, computed from the paper: squares summed over the
    /// channels, scaled to unit length.</summary>
    private static double[] AttentionMap(NeuralNetworkBase<double> network)
    {
        var output = network.GetNamedLayerActivations(Repeat(Image, 1, ImageShape))[ConvolutionName];
        int positions = Side * Side, channels = output.Length / positions;
        var values = output.ToArray();
        var map = Enumerable.Range(0, positions)
            .Select(p => Enumerable.Range(0, channels).Sum(c => values[c * positions + p] * values[c * positions + p]))
            .ToArray();
        double norm = Math.Sqrt(map.Sum(q => q * q));
        return map.Select(q => q / norm).ToArray();
    }

    private static double MapDistance(double[] a, double[] b) => a.Zip(b, (x, y) => (x - y) * (x - y)).Sum();

    private static KnowledgeDistillationOptions<double, Tensor<double>, Tensor<double>> AttentionOptions(
        NeuralNetworkBase<double> teacher, string layer, double weight)
    {
        var kd = Options(alpha: 0.0);
        kd.TeacherModel = teacher;
        kd.AttentionLayers = new Vector<string>(new[] { layer });
        kd.AttentionWeight = weight;
        return kd;
    }

    [Theory(Timeout = 120000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task AttentionLayers_PullTheStudentsAttentionMapsTowardTheTeachers(bool streaming)
    {
        await Task.Yield();
        // The two convolutions have different channel counts, which attention maps do not depend on.
        var teacher = Convolutional(channels: 6, seed: 3);
        var student = Convolutional(channels: 4, seed: 8);
        var wanted = AttentionMap(teacher);
        double before = MapDistance(AttentionMap(student), wanted);
        double beta = new KnowledgeDistillationOptions<double, Tensor<double>, Tensor<double>>().AttentionWeight;
        Assert.Equal(1000.0, beta);

        async Task<double> FirstLoss(NeuralNetworkBase<double> network, double weight)
            => (await Distill(streaming, AttentionOptions(teacher, ConvolutionName, weight), OneHot,
                given: network, sample: Image, sampleShape: ImageShape)).Losses[0];

        // The authors' objective: the main loss plus beta times the mean squared difference of the maps.
        double main = await FirstLoss(Convolutional(channels: 4, seed: 8), weight: 0.0);
        Assert.Equal(main + beta * before / (Side * Side), await FirstLoss(student, beta), 6);
        double after = MapDistance(AttentionMap(student), wanted);
        Assert.True(after < 0.9 * before, $"The attention-map distance went from {before} to {after}.");
    }

    [Theory(Timeout = 120000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task AttentionWeightSchedule_SetsTheWeightOfEachEpoch(bool streaming)
    {
        await Task.Yield();
        const double beta = 1000.0, baseRate = 0.5;
        var asked = new List<int>();

        async Task<List<double>> Losses(Func<int, double>? shape, int generations = 1)
        {
            var kd = AttentionOptions(Convolutional(channels: 6, seed: 3), ConvolutionName, beta);
            kd.SelfDistillationGenerations = generations;
            if (shape is not null) kd.AttentionWeightSchedule = new LambdaLRScheduler(baseRate, shape);
            return (await Distill(streaming, kd, OneHot,
                given: Convolutional(channels: 4, seed: 8), sample: Image, sampleShape: ImageShape)).Losses;
        }

        // The runs are identical up to the second epoch, whose loss is the main loss plus the scaled attention loss.
        var constant = await Losses(null);
        var none = await Losses(epoch => epoch == 1 ? 0.0 : 1.0);
        var quarter = await Losses(epoch => epoch == 1 ? 0.25 : 1.0);
        Assert.Equal(constant[0], none[0], 9);
        Assert.Equal(constant[0], quarter[0], 9);
        Assert.True(constant[1] - none[1] > 1e-3);
        Assert.Equal(none[1] + 0.25 * (constant[1] - none[1]), quarter[1], 6);

        // It starts over with each generation, so no epoch past a generation's last one is asked for.
        await Losses(
            epoch =>
            {
                asked.Add(epoch);
                return 1.0;
            },
            generations: 2);
        Assert.Equal(Epochs - 1, asked.Max());
    }

    [Theory(Timeout = 120000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task AttentionWeightSchedule_RefusesASchedulerThatFollowsAMetric(bool streaming)
    {
        await Task.Yield();
        var onPlateau = new ReduceOnPlateauScheduler(1.0);
        foreach (ILearningRateScheduler schedule in new ILearningRateScheduler[]
        {
            onPlateau,
            new AdaptiveFitnessScheduler(1.0),
            new SequentialLRScheduler(new List<ILearningRateScheduler> { new ConstantLRScheduler(1.0), onPlateau }, new[] { 2 }),
        })
        {
            var kd = AttentionOptions(Convolutional(6, 3), ConvolutionName, weight: 1.0);
            kd.AttentionWeightSchedule = schedule;
            var refused = await Assert.ThrowsAsync<ArgumentException>(() => Distill(streaming, kd, OneHot,
                given: Convolutional(4, 8), sample: Image, sampleShape: ImageShape));
            Assert.Contains(nameof(kd.AttentionWeightSchedule), refused.Message);
        }
    }

    [Theory(Timeout = 120000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task AttentionLayers_NeedAKnownLayerWithPositions(bool streaming)
    {
        await Task.Yield();

        Task Run(string layer) => Distill(streaming, AttentionOptions(Convolutional(6, 3), layer, weight: 0.5), OneHot,
            given: Convolutional(4, 8), sample: Image, sampleShape: ImageShape);

        await Assert.ThrowsAnyAsync<NotSupportedException>(() => Run($"Layer_2_{typeof(DenseLayer<double>).Name}"));
        await Assert.ThrowsAnyAsync<InvalidOperationException>(() => Run("no_such_layer"));
    }

    [Fact(Timeout = 120000)]
    public async Task ReinitializedParameters_DependOnlyOnTheSeedAndTheGeneration()
    {
        await Task.Yield();
        var sample = Repeat(Row, 1);

        // The model built last on this thread leaves its seed sequence behind; it must not reach the new weights.
        double[] Drawn(int generation, int unrelatedSeed, bool sized = true)
        {
            var student = Student();
            if (sized) _ = student.Predict(sample);
            _ = Student(unrelatedSeed);
            student.ReinitializeParameters(sample, generation);
            return student.GetParameters().ToArray();
        }

        var first = Drawn(generation: 1, unrelatedSeed: 100);
        Assert.Equal(first, Drawn(generation: 1, unrelatedSeed: 200));
        Assert.Equal(first, Drawn(generation: 1, unrelatedSeed: 100, sized: false));
        Assert.True(first.Zip(Drawn(generation: 2, unrelatedSeed: 100), (a, b) => Math.Abs(a - b)).Max() > 1e-3);
    }

    [Theory(Timeout = 120000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Generations_TeachANewlyInitializedStudentWithThePreviousOne(bool streaming)
    {
        await Task.Yield();

        KnowledgeDistillationOptions<double, Tensor<double>, Tensor<double>> Kd(int generations)
        {
            var kd = Options(alpha: 0.5);
            kd.SelfDistillationGenerations = generations;
            return kd;
        }

        // By hand: train one student, then a newly initialized one with a new optimizer and the first as its teacher.
        var first = Student();
        var firstKd = Kd(generations: 1);
        var firstTeacher = new ConstantTeacher(FirstLogits);
        firstKd.Teacher = firstTeacher;
        var firstRun = await Distill(streaming, firstKd, OneHot, given: first);

        var second = Student();
        var sample = Repeat(Row, 1);
        _ = second.Predict(sample);
        var initial = second.GetParameters().ToArray();
        second.ReinitializeParameters(sample, generation: 1);
        Assert.True(initial.Zip(second.GetParameters().ToArray(), (a, b) => Math.Abs(a - b)).Max() > 1e-3);
        var secondKd = Kd(generations: 1);
        secondKd.TeacherModel = first;
        var secondRun = await Distill(streaming, secondKd, OneHot, given: second);

        var teacher = new ConstantTeacher(FirstLogits);
        var bornAgainKd = Kd(generations: 2);
        bornAgainKd.Teacher = teacher;
        var bornAgain = await Distill(streaming, bornAgainKd, OneHot);

        Assert.Equal(2 * Epochs, bornAgain.Losses.Count);
        AssertTrainAlike(firstRun.Losses.Concat(secondRun.Losses).ToArray(), bornAgain.Losses.ToArray());
        AssertTrainAlike(secondRun.Final, bornAgain.Final);
        // The configured teacher taught the first generation only.
        Assert.Equal(firstTeacher.Calls, teacher.Calls);
    }

    [Theory(Timeout = 120000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Generations_WithoutATeacher_StartFromTheLabels(bool streaming)
    {
        await Task.Yield();
        var labelsOnly = Options(alpha: 1.0);
        labelsOnly.Teacher = new ConstantTeacher(FirstLogits);
        var expected = await EpochLosses(streaming, labelsOnly, OneHot);

        var kd = Options(alpha: 0.5);
        kd.SelfDistillationGenerations = 2;
        var losses = (await Distill(streaming, kd, OneHot)).Losses;

        Assert.Equal(2 * Epochs, losses.Count);
        AssertTrainAlike(expected, losses.Take(Epochs).ToArray());
    }

    [Theory(Timeout = 120000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Generations_StopEarlyOneAtATime(bool streaming)
    {
        await Task.Yield();
        const int patience = 2;
        var kd = Options(alpha: 0.5);
        kd.Teacher = new ConstantTeacher(FirstLogits);
        kd.SelfDistillationGenerations = 2;
        kd.UseEarlyStopping = true;
        kd.EarlyStoppingPatience = patience;
        kd.EarlyStoppingMinDelta = 1e6;

        // No loss improves by that much, so each generation runs its first epoch and then its patience out.
        Assert.Equal(2 * (1 + patience), (await Distill(streaming, kd, OneHot)).Losses.Count);
    }

    [Theory(Timeout = 120000)]
    [InlineData(false, true)]
    [InlineData(true, true)]
    [InlineData(false, false)]
    [InlineData(true, false)]
    public async Task Generations_WithLoRA_RedrawTheAdaptersOnThePretrainedWeights(bool streaming, bool frozen)
    {
        await Task.Yield();
        var student = Student();
        var row = Repeat(Row, 1);
        _ = student.Predict(row);
        var pretrained = student.GetParameters().ToArray();
        // Labels only, so that both generations measure the same loss.
        var kd = Options(alpha: 1.0);
        kd.SelfDistillationGenerations = 2;

        var run = await Distill(streaming, kd, OneHot, given: student,
            lora: new DefaultLoRAConfiguration<double>(rank: 2, freezeBaseLayer: frozen));

        // A new adapter changes nothing until it is trained, so the second generation starts at the pretrained model's loss.
        Assert.Equal(2 * Epochs, run.Losses.Count);
        Assert.True(run.Losses[Epochs - 1] < run.Losses[0]);
        Assert.Equal(run.Losses[0], run.Losses[Epochs], 9);
        // One Adam step moves a weight by at most the learning rate: a larger difference is a new draw.
        Assert.True(run.Weights[0].Zip(run.Weights[Epochs], (a, b) => Math.Abs(a - b)).Max() > 0.1);

        var adapters = student.Layers.Select(layer => Assert.IsAssignableFrom<ILoRAAdapter<double>>(layer)).ToArray();
        var bases = adapters.SelectMany(adapter => adapter.BaseLayer.GetParameters().ToArray()).ToArray();
        double moved = pretrained.Zip(bases, (a, b) => Math.Abs(a - b)).Max();
        if (frozen) Assert.Equal(0.0, moved);
        else Assert.InRange(moved, 1e-3, 0.02 * Epochs * 1.5);
    }

    // Imitation is worth its full weight everywhere, whatever the probe is shown.
    private sealed class NoGapProbe : IImitationGapProbe<double>
    {
        public double Fit(Tensor<double> studentFeatures, Tensor<double> teacherLogits) => 0.0;

        public Tensor<double> EstimateGap(Tensor<double> studentFeatures, Tensor<double> teacherLogits)
            => new(new[] { studentFeatures.Shape[0] });
    }

    [Fact(Timeout = 120000)]
    public async Task Generations_AfterAPrivilegedTeacher_LearnFromThePreviousStudent()
    {
        await Task.Yield();
        var wideRow = Row.Concat(new[] { 0.75 }).ToArray();
        KnowledgeDistillationOptions<double, Tensor<double>, Tensor<double>> Privileged(int generations)
        {
            var kd = Options(alpha: 0.5);
            kd.SelfDistillationGenerations = generations;
            kd.PrivilegedTeacher = new PrivilegedResidualTeacherModel<double>(
                observableInputSize: InDim, privilegedInputSize: 1, outputDimension: Classes, seed: 3);
            kd.PrivilegedFeatureCount = 1;
            kd.PrivilegedDistillation = new PrivilegedDistillationOptions
            {
                TeacherEpochs = 0, ProbeWarmupEpochs = 0, ProbeStepsPerBatch = 1, StudentEpochs = Epochs, BatchSize = Rows, Seed = 5,
            };
            kd.Strategy = new AdvisorDistillationStrategy<double>(probe: new NoGapProbe());
            // Rows with the privileged column, which every generation has to drop.
            kd.ValidationInputs = new[] { Repeat(wideRow, 2) };
            kd.ValidationLabels = new[] { Repeat(OneHot, 2) };
            return kd;
        }

        // By hand: train one student with the privileged teacher, then a newly initialized one with that student.
        var first = Student();
        await Distill(streaming: false, Privileged(generations: 1), OneHot, given: first, sample: wideRow);
        var second = Student();
        var row = Repeat(Row, 1);
        _ = second.Predict(row);
        second.ReinitializeParameters(row, generation: 1);
        var plain = Options(alpha: 0.5);
        plain.TeacherModel = first;
        var expected = await Distill(streaming: false, plain, OneHot, given: second);

        var bornAgain = await Distill(streaming: false, Privileged(generations: 2), OneHot, sample: wideRow);

        AssertTrainAlike(expected.Final, bornAgain.Final);
    }

    /// <summary>
    /// Runs one distillation per rank. Only rank 0 starts from the weights a one-process run starts from, and only it
    /// would draw the next generation's weights as that run does.
    /// </summary>
    private static async Task<(List<double> Losses, List<double[]> Weights, double[] Final)[]> OnTwoRanks(
        Func<int, KnowledgeDistillationOptions<double, Tensor<double>, Tensor<double>>> kd, DistributedStrategy strategy, int rows = Rows,
        string? checkpoints = null, long? maxSteps = null, bool resume = false)
    {
        string session = "kd_generations_" + Guid.NewGuid().ToString("N");
        var backends = Enumerable.Range(0, 2).Select(rank => new InMemoryCommunicationBackend<double>(rank, 2, session)).ToArray();
        try
        {
            return await Task.WhenAll(backends.Select((backend, rank) => Task.Run(() => Distill(
                streaming: true, kd(rank), OneHot, given: Student(seed: 11 + rank), rows: rows, rank: backend, strategy: strategy,
                checkpoints: checkpoints, maxSteps: maxSteps, resume: resume))));
        }
        finally
        {
            foreach (var backend in backends)
            {
                if (backend.IsInitialized) backend.Shutdown();
            }
        }
    }

    // One row leaves the second rank without data in every step.
    [Theory(Timeout = 180000)]
    [InlineData(DistributedStrategy.DDP, Rows)]
    [InlineData(DistributedStrategy.ZeRO1, Rows)]
    [InlineData(DistributedStrategy.ZeRO2, Rows)]
    [InlineData(DistributedStrategy.FSDP, Rows)]
    [InlineData(DistributedStrategy.DDP, 1)]
    [InlineData(DistributedStrategy.ZeRO2, 1)]
    public async Task Generations_OnTwoRanks_TrainWhatOneProcessTrains(DistributedStrategy strategy, int rows)
    {
        await Task.Yield();
        KnowledgeDistillationOptions<double, Tensor<double>, Tensor<double>> Kd(int rank)
        {
            var kd = Options(alpha: 0.5);
            kd.Teacher = new ConstantTeacher(FirstLogits);
            kd.SelfDistillationGenerations = 3;
            return kd;
        }

        // Every row is the same, so how the ranks share them out does not change the gradient.
        var expected = await Distill(streaming: true, Kd(0), OneHot, rows: rows);
        var ranks = await OnTwoRanks(Kd, strategy, rows);

        Assert.Equal(ranks[0].Final, ranks[1].Final);
        AssertTrainAlike(expected.Final, ranks[0].Final);
    }

    [Fact(Timeout = 180000)]
    public async Task ResumedRun_OnTwoRanks_ContinuesTheGenerationOnBoth()
    {
        await Task.Yield();
        string root = Path.Combine(Path.GetTempPath(), "kd-resume-" + Guid.NewGuid().ToString("N"));
        try
        {
            Task<(List<double> Losses, List<double[]> Weights, double[] Final)[]> Run(string folder, long steps, bool resume)
                => OnTwoRanks(
                    _ =>
                    {
                        var kd = Options(alpha: 0.5);
                        kd.Teacher = new ConstantTeacher(FirstLogits);
                        kd.SelfDistillationGenerations = 3;
                        return kd;
                    },
                    DistributedStrategy.ZeRO2, checkpoints: Path.Combine(root, folder), maxSteps: steps, resume: resume);

            var straight = await Run("straight", 3 * Epochs, resume: false);
            await Run("resumed", Epochs + 2, resume: false);
            var resumed = await Run("resumed", 3 * Epochs, resume: true);

            Assert.Equal(resumed[0].Final, resumed[1].Final);
            AssertTrainAlike(straight[0].Final, resumed[0].Final);
        }
        finally
        {
            if (Directory.Exists(root)) Directory.Delete(root, recursive: true);
        }
    }

    private const int WarmupEpochs = 2;

    // Four bits, so that rounding a weight is plainly visible.
    private static QuantizationConfiguration QuantizationAware() => new()
    {
        Mode = QuantizationMode.Int8,
        TargetBitWidth = 4,
        UseQuantizationAwareTraining = true,
        QATWarmupEpochs = WarmupEpochs,
    };

    [Fact(Timeout = 180000)]
    public async Task Generations_WithQuantizationAwareTraining_LearnFromTheQuantizedStudent()
    {
        await Task.Yield();
        string root = Path.Combine(Path.GetTempPath(), "kd-qat-" + Guid.NewGuid().ToString("N"));
        try
        {
            KnowledgeDistillationOptions<double, Tensor<double>, Tensor<double>> Kd(int generations)
            {
                var kd = Options(alpha: 0.5);
                kd.SelfDistillationGenerations = generations;
                return kd;
            }

            // By hand: train one student and quantize a copy of it with the state its training ended in.
            var firstKd = Kd(generations: 1);
            firstKd.Teacher = new ConstantTeacher(FirstLogits);
            var firstRun = await Distill(streaming: true, firstKd, OneHot, checkpoints: root, maxSteps: Epochs, quantization: QuantizationAware());
            var checkpoint = new CheckpointManager<double, Tensor<double>, Tensor<double>>(root).LoadLatestCheckpoint();
            Assert.NotNull(checkpoint);
            var state = checkpoint?.Metadata[AiModelBuilder<double, Tensor<double>, Tensor<double>>.StreamingQatStateKey];
            var session = new AiModelBuilder<double, Tensor<double>, Tensor<double>>.StreamingQatSession(QuantizationAware(), Epochs);
            session.RestoreCheckpointState(Convert.ToString(state) ?? string.Empty, "first generation");
            session.OnEpochStart(Epochs - 1);
            var row = Repeat(Row, 1);
            var teacher = Student();
            _ = teacher.Predict(row);
            var trained = firstRun.Weights[Epochs - 1];
            teacher.SetParameters(new Vector<double>((double[])trained.Clone()));
            session.QuantizeWeights(teacher);
            Assert.True(trained.Zip(teacher.GetParameters().ToArray(), (a, b) => Math.Abs(a - b)).Max() > 1e-3);

            // Then a newly initialized student with that teacher; its quantization starts with the warm-up again.
            var second = Student();
            _ = second.Predict(row);
            second.ReinitializeParameters(row, generation: 1);
            var secondKd = Kd(generations: 1);
            secondKd.TeacherModel = teacher;
            var secondRun = await Distill(streaming: true, secondKd, OneHot, given: second, quantization: QuantizationAware());

            var bornAgainKd = Kd(generations: 2);
            bornAgainKd.Teacher = new ConstantTeacher(FirstLogits);
            var bornAgain = await Distill(streaming: true, bornAgainKd, OneHot, quantization: QuantizationAware());

            AssertTrainAlike(firstRun.Losses.Concat(secondRun.Losses).ToArray(), bornAgain.Losses.ToArray());
            AssertTrainAlike(secondRun.Weights[Epochs - 1], bornAgain.Weights[2 * Epochs - 1]);
        }
        finally
        {
            if (Directory.Exists(root)) Directory.Delete(root, recursive: true);
        }
    }

    public enum StudentKind { Plain, LoRA, QuantizationAware }

    // Stops inside the first generation, at the end of it, and inside the second.
    [Theory(Timeout = 180000)]
    [InlineData(3, StudentKind.Plain)]
    [InlineData(Epochs, StudentKind.Plain)]
    [InlineData(Epochs + 2, StudentKind.Plain)]
    [InlineData(3, StudentKind.LoRA)]
    [InlineData(Epochs + 2, StudentKind.LoRA)]
    [InlineData(Epochs, StudentKind.QuantizationAware)]
    [InlineData(Epochs + WarmupEpochs + 1, StudentKind.QuantizationAware)]
    public async Task ResumedRun_ContinuesTheAverageAndTheGeneration(int stopAt, StudentKind kind)
    {
        await Task.Yield();
        string root = Path.Combine(Path.GetTempPath(), "kd-resume-" + Guid.NewGuid().ToString("N"));
        try
        {
            Task<(List<double> Losses, List<double[]> Weights, double[] Final)> Run(string folder, long steps, bool resume)
            {
                var kd = Options(alpha: 0.5);
                kd.Teacher = new ConstantTeacher(FirstLogits);
                kd.SelfDistillationGenerations = 2;
                kd.UseEMA = true;
                kd.EMADecay = 0.6;
                return Distill(streaming: true, kd, OneHot, checkpoints: Path.Combine(root, folder), maxSteps: steps, resume: resume,
                    lora: kind == StudentKind.LoRA ? new DefaultLoRAConfiguration<double>(rank: 2) : null,
                    quantization: kind == StudentKind.QuantizationAware ? QuantizationAware() : null);
            }

            var straight = await Run("straight", 2 * Epochs, resume: false);
            var stopped = await Run("resumed", stopAt, resume: false);
            Assert.True(stopped.Final.Zip(straight.Final, (a, b) => Math.Abs(a - b)).Max() > 1e-3);
            var resumed = await Run("resumed", 2 * Epochs, resume: true);

            AssertTrainAlike(straight.Losses.Skip(stopAt).ToArray(), resumed.Losses.ToArray());
            AssertTrainAlike(straight.Final, resumed.Final);
        }
        finally
        {
            if (Directory.Exists(root)) Directory.Delete(root, recursive: true);
        }
    }

    [Fact(Timeout = 180000)]
    public async Task ResumedRun_RefusesACheckpointWithoutTheAverage()
    {
        await Task.Yield();
        string root = Path.Combine(Path.GetTempPath(), "kd-resume-" + Guid.NewGuid().ToString("N"));
        try
        {
            Task Run(bool average, long steps, bool resume)
            {
                var kd = Options(alpha: 0.5);
                kd.Teacher = new ConstantTeacher(FirstLogits);
                kd.UseEMA = average;
                return Distill(streaming: true, kd, OneHot, checkpoints: root, maxSteps: steps, resume: resume);
            }

            await Run(average: false, 2, resume: false);
            var refused = await Assert.ThrowsAsync<InvalidOperationException>(() => Run(average: true, 4, resume: true));
            Assert.Contains("UseEMA", refused.Message);
        }
        finally
        {
            if (Directory.Exists(root)) Directory.Delete(root, recursive: true);
        }
    }
}
