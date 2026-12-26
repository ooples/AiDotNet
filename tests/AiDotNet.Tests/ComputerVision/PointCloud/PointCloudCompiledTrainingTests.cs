using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.ComputerVision.Segmentation.PointCloud;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines.Optimization;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.Helpers;
using AiDotNet.Training;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.ComputerVision.PointCloud;

/// <summary>
/// Point Transformer V3, Sonata and Concerto train on compiled plans although every batch has another number of occupied
/// voxels: the geometry is computed before the step and padded to a bucket's capacities. Each test trains the same batches
/// compiled and eager from the same weights. A step that fell back to the eager tape fails the fused-step count, and one that
/// let a padded row into a result fails the loss, the update or the running statistics.
/// </summary>
[Collection("FusedOptimizerGlobalState")]
public class PointCloudCompiledTrainingTests
{
    private const int Points = 64;
    private const int Width = 9;
    private const int Classes = 5;

    // The fused plan takes Adam's beta1, beta2 and epsilon as float (see ClosureObjectiveFusedTrainingTests), so updates
    // agree to that and not to double rounding, and a later step's loss sees the weights of the earlier ones.
    private const double UpdateTolerance = 1e-5;
    private const double FirstLossTolerance = 1e-9;
    private const double LaterLossTolerance = 1e-7;

    // Sonata.Pretrain averages its step losses in single precision: two neighbouring floats are up to 2^-23 apart.
    private const double SinglePrecisionLossTolerance = LaterLossTolerance + 1.0 / (1 << 23);

    private readonly ITestOutputHelper _output;

    public PointCloudCompiledTrainingTests(ITestOutputHelper output) => _output = output;

    private sealed record Run(double[] Losses, double[][] Parameters, double[][] RunningStatistics, long FusedSteps,
        int Compiles, int Plans, bool Dynamic, int Hits, int Misses, int NextDraw, string Miss);

    private static NeuralNetworkArchitecture<double> Architecture()
        => new(InputType.ThreeDimensional, NeuralNetworkTaskType.Regression, NetworkComplexity.Deep, 0, 0, 0, Width, 0);

    private static PointTransformerV3Options Ptv3Options()
    {
        var options = PointCloudTestOptions.SmallPtv3(Classes);
        // The features beside xyz, where the other two count all columns: every model trains on the same clouds.
        options.InputChannels = Width - 3;
        return options;
    }

    private static NeuralNetworkBase<double> Build(string model) => model switch
    {
        "PointTransformerV3" => new PointTransformerV3<double>(Architecture(), options: Ptv3Options()),
        "Sonata" => new Sonata<double>(Architecture(), options: PointCloudTestOptions.SmallSonata(Classes)),
        "Concerto" => new Concerto<double>(Architecture(), options: PointCloudTestOptions.SmallConcerto(Classes)),
        _ => throw new ArgumentOutOfRangeException(nameof(model), model, "No such model.")
    };

    private static PointTransformerV3Encoder<double> EncoderOf(NeuralNetworkBase<double> model)
        => model.Layers[0] as PointTransformerV3Encoder<double> ?? throw new InvalidOperationException("Encoder expected.");

    // Points in a cube of the given side: a small side makes points share the 5 cm voxels and the 10 cm ones above them.
    private static Tensor<double> Cloud(int seed, double side, int points = Points)
    {
        var random = RandomHelper.CreateSeededRandom(seed);
        var data = new double[points * Width];
        for (int i = 0; i < points; i++)
            for (int c = 0; c < Width; c++)
                data[i * Width + c] = c < 3 ? side * random.NextDouble() : random.NextDouble() * 2 - 1;
        return new Tensor<double>(data, new[] { points, Width });
    }

    private static Tensor<double> Labels(int seed, int points = Points)
    {
        var random = RandomHelper.CreateSeededRandom(seed);
        var data = new double[points * Classes];
        for (int i = 0; i < points; i++) data[i * Classes + random.Next(Classes)] = 1.0;
        return new Tensor<double>(data, new[] { points, Classes });
    }

    // One class index per point instead of a row of class probabilities.
    private static Tensor<double> ClassIndices(int seed, int points)
    {
        var random = RandomHelper.CreateSeededRandom(seed);
        return new Tensor<double>(Enumerable.Range(0, points).Select(_ => (double)random.Next(Classes)).ToArray(), new[] { points });
    }

    // Clouds whose point counts spread over 64 +/- 20%, as consecutive real scans do.
    private static Tensor<double>[] VaryingClouds(int count, double side)
    {
        var random = RandomHelper.CreateSeededRandom(77);
        var clouds = Enumerable.Range(0, count).Select(i => Cloud(600 + i, side, random.Next(51, 78))).ToArray();
        Assert.True(clouds.Select(cloud => cloud.Shape[0]).Distinct().Count() > count / 2, "the point counts must vary.");
        return clouds;
    }

    private static int[] Sizes(Tensor<double> cloud)
        => EncoderOf(Build("PointTransformerV3")).StageInput(cloud).Staged.Sizes();

    // Two clouds with different voxel counts that share a bucket, one whose coarse level outgrows it, and the first again.
    private static Tensor<double>[] Batches()
    {
        var first = Cloud(1, 0.25);
        int[] sizes = Sizes(first);
        for (int seed = 2; seed < 100; seed++)
        {
            var second = Cloud(seed, 0.25);
            int[] other = Sizes(second);
            if (other[0] == sizes[0] || other.Where((size, i) => size > PointCloudBuckets.Round(sizes[i])).Any()) continue;
            var third = Cloud(200, 0.9);
            Assert.True(Sizes(third)[2] > PointCloudBuckets.Round(sizes[2]), "the third cloud must need another bucket.");
            return new[] { first, second, third, first };
        }

        throw new InvalidOperationException("No second cloud with another voxel count in the first one's bucket.");
    }

    private static Run Record(bool compile, Func<(NeuralNetworkBase<double> Model, PointCloudBuckets Buckets,
        double[] Losses, double[][] Parameters, double[][] Statistics)> train)
    {
        var original = TensorCodecOptions.Current;
        try
        {
            TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = compile });
            CompiledTapeTrainingStep<double>.Invalidate();
            CompiledTapeTrainingStep<double>.ResetFusedStepCount();
            var (model, buckets, losses, parameters, statistics) = train();
            using (model)
            {
                return new Run(losses, parameters, statistics, CompiledTapeTrainingStep<double>.GetFusedStepCount(),
                    CompiledTapeTrainingStep<double>.LastClosureCompileCount,
                    CompiledTapeTrainingStep<double>.LastClosurePlanCount,
                    CompiledTapeTrainingStep<double>.LastClosureIsDynamic, buckets.Hits, buckets.Misses,
                    EncoderOf(model).Context.Random.Next(),
                    model.LastObjectiveMissReason
                        ?? CompiledTapeTrainingStep<double>.GetLastFallbackException()?.ToString() ?? "none recorded");
            }
        }
        finally
        {
            TensorCodecOptions.SetCurrent(original);
            CompiledTapeTrainingStep<double>.Invalidate();
        }
    }

    // Sizes the lazy head and gives every run the same weights.
    private static void Initialize(NeuralNetworkBase<double> model, ref double[]? initial)
    {
        model.SetTrainingMode(false);
        model.Predict(Cloud(1, 0.25));
        if (initial is null) initial = model.GetParameters().ToArray();
        else model.SetParameters(new Vector<double>(initial));
    }

    private static double[] TrainedWeights(NeuralNetworkBase<double> model)
        => model.GetParameterStateChunks()
            .Where(chunk => chunk.Role == AiDotNet.Models.Parameters.ParameterSlotRole.Trainable)
            .SelectMany(chunk => chunk.Tensor.ToArray()).ToArray();

    private static double[] Statistics(NeuralNetworkBase<double> model)
        => EncoderOf(model).Context.Buffers.SelectMany(buffer => buffer.Tensor.ToArray()).ToArray();

    private static Run Supervised(string name, bool compile, Tensor<double>[] batches, ref double[]? initial, bool indices = false)
    {
        double[]? start = initial;
        var run = Record(compile, () =>
        {
            var model = Build(name);
            Initialize(model, ref start);
            var losses = new double[batches.Length];
            var parameters = new double[batches.Length][];
            var statistics = new double[batches.Length][];
            for (int step = 0; step < batches.Length; step++)
            {
                model.SetTrainingMode(true);
                model.Train(batches[step], indices ? ClassIndices(50 + step, batches[step].Shape[0]) : Labels(50 + step, batches[step].Shape[0]));
                losses[step] = model.GetLastLoss();
                parameters[step] = model.GetParameters().ToArray();
                statistics[step] = Statistics(model);
            }

            return (model, EncoderOf(model).StepBuckets, losses, parameters, statistics);
        });
        initial = start;
        return run;
    }

    private static void AssertSameUpdate(string what, double[] eagerFrom, double[] eagerTo, double[] compiledFrom, double[] compiledTo)
    {
        Assert.Equal(eagerTo.Length, compiledTo.Length);
        double scale = 0, worst = 0;
        for (int i = 0; i < eagerTo.Length; i++)
        {
            double update = eagerTo[i] - eagerFrom[i];
            Assert.False(double.IsNaN(compiledTo[i]) || double.IsInfinity(compiledTo[i]), $"{what}: value {i} is not finite.");
            scale = Math.Max(scale, Math.Abs(update));
            worst = Math.Max(worst, Math.Abs(compiledTo[i] - compiledFrom[i] - update));
        }

        Assert.True(scale > 0, $"{what}: nothing moved.");
        Assert.True(worst <= UpdateTolerance * scale, $"{what}: compiled differs from eager by {worst:G6} (scale {scale:G6}).");
    }

    private static void AssertSameLoss(string what, double eager, double compiled, double tolerance)
        => Assert.True(Math.Abs(compiled - eager) <= tolerance * Math.Max(1.0, Math.Abs(eager)),
            $"{what}: compiled loss {compiled:R}, eager {eager:R}");

    [Theory(Timeout = 120000)]
    [InlineData("PointTransformerV3")]
    [InlineData("Sonata")]
    [InlineData("Concerto")]
    public async Task Training_ReusesOnePlanPerBucketAndMatchesEager(string model)
    {
        await Task.Yield();
        var batches = Batches();
        double[]? initial = null;
        var eager = Supervised(model, compile: false, batches, ref initial);
        var compiled = Supervised(model, compile: true, batches, ref initial);
        double[] start = initial ?? throw new InvalidOperationException("The first run records the initial weights.");

        Assert.Equal(0, eager.FusedSteps);
        Assert.True(compiled.FusedSteps == batches.Length,
            $"{model} ran {compiled.FusedSteps} of {batches.Length} steps on a compiled plan; last miss: {compiled.Miss}");
        // Batches 0, 1 and 3 share a plan although 0 and 1 have different voxel counts; batch 2 needs its own.
        Assert.False(compiled.Dynamic);
        Assert.Equal(2, compiled.Compiles);
        Assert.Equal(2, compiled.Plans);
        Assert.Equal(2, compiled.Misses);
        Assert.Equal(2, compiled.Hits);

        for (int step = 0; step < batches.Length; step++)
        {
            string what = $"{model} step {step}";
            AssertSameLoss(what, eager.Losses[step], compiled.Losses[step], step == 0 ? FirstLossTolerance : LaterLossTolerance);
            AssertSameUpdate(what, step == 0 ? start : eager.Parameters[step - 1], eager.Parameters[step],
                step == 0 ? start : compiled.Parameters[step - 1], compiled.Parameters[step]);
            if (model != "PointTransformerV3") continue;
            // Every value, not only the update: a padded row counted in a mean would show here first.
            Assert.NotEmpty(eager.RunningStatistics[step]);
            for (int i = 0; i < eager.RunningStatistics[step].Length; i++)
                AssertSameLoss($"{what} running statistic {i}", eager.RunningStatistics[step][i],
                    compiled.RunningStatistics[step][i], LaterLossTolerance);
        }

        // Both runs took the same number of draws, so the next one is the same.
        Assert.Equal(eager.NextDraw, compiled.NextDraw);
    }

    [Theory(Timeout = 120000)]
    [InlineData("PointTransformerV3")]
    [InlineData("Sonata")]
    [InlineData("Concerto")]
    public async Task StagedOrders_ChangeEveryStepAndAreTheEagerOnes(string model)
    {
        await Task.Yield();
        var cloud = Cloud(1, 0.25);
        using var stagedModel = Build(model);
        using var eagerModel = Build(model);
        var stagedEncoder = EncoderOf(stagedModel);
        var eagerEncoder = EncoderOf(eagerModel);
        var perStep = new List<string>();
        for (int step = 0; step < 6; step++)
        {
            var staged = stagedEncoder.StageInput(cloud).Staged.Levels;
            var prepared = eagerEncoder.PrepareInput(cloud, training: true);
            var eager = eagerEncoder.Encode(prepared.Level, training: true);
            if (!eagerEncoder.IsEncoderOnly) eagerEncoder.Decode(eager, training: true);
            Assert.Equal(eager.Count, staged.Count);
            for (int s = 0; s < eager.Count; s++)
                for (int k = 0; k < eager[s].Serialization.Orders.Length; k++)
                    Assert.Equal(eager[s].Serialization.Orders[k], staged[s].Serialization.Orders[k]);
            perStep.Add(string.Join("|", staged.SelectMany(level => level.Serialization.Orders)
                .Select(order => string.Join(",", order))));
        }

        Assert.True(perStep.Distinct().Count() > 1, "the serialization orders were not shuffled between steps.");
    }

    private static Run PretrainSonata(bool compile, Tensor<double>[] scenes)
        => Record(compile, () =>
        {
            var options = PointCloudTestOptions.SmallSonata(Classes);
            options.PretrainingEpochs = 1;
            // Fixed crop fractions, so a scene's size fixes its views' sizes.
            options.GlobalViewScaleMin = options.GlobalViewScaleMax = 0.9;
            options.LocalViewScaleMin = options.LocalViewScaleMax = 0.35;
            var model = new Sonata<double>(Architecture(), options: options);
            double loss = model.Pretrain(scenes);
            var teacher = model.Teacher ?? throw new InvalidOperationException("Pretraining creates the teacher.");
            return (model, model.PretrainingBuckets, new[] { loss }, new[] { Flatten(model.StudentParameters()) },
                new[] { Flatten(teacher.GetTrainableParameters()) });
        });

    private static double[] Flatten(IEnumerable<Tensor<double>> tensors) => tensors.SelectMany(tensor => tensor.ToArray()).ToArray();

    [Fact(Timeout = 120000)]
    public async Task SonataPretraining_ReusesOnePlanPerBucketAndMatchesEager()
    {
        await Task.Yield();
        // Sparse scenes, so the pooled levels keep almost every point and the bucket follows the scene's size.
        var scenes = new[] { Cloud(1, 2.0, 64), Cloud(2, 2.0, 60), Cloud(3, 2.0, 256) };
        AssertPretraining("Sonata", count => PretrainSonata(false, scenes.Take(count).ToArray()),
            count => PretrainSonata(true, scenes.Take(count).ToArray()));
    }

    private static ConcertoPretrainingSample<double> Sample(Tensor<double> cloud, int seed)
    {
        const int patches = 4;
        double[] values = cloud.ToArray();
        int points = cloud.Shape[0];
        var coordinates = new double[points * 3];
        for (int i = 0; i < points; i++)
            for (int a = 0; a < 3; a++) coordinates[i * 3 + a] = values[i * Width + a];
        var random = RandomHelper.CreateSeededRandom(seed);
        return new ConcertoPretrainingSample<double>
        {
            Input = cloud,
            PointCoordinates = new Tensor<double>(coordinates, new[] { points, 3 }),
            Views = new[]
            {
                // One metre behind the cloud, looking along z: the points spread over some of the 4 x 4 patches.
                new ConcertoPairedView<double>
                {
                    ImagePatchFeatures = new Tensor<double>(
                        Enumerable.Range(0, patches * patches * 24).Select(_ => random.NextDouble() * 2 - 1).ToArray(),
                        new[] { patches * patches, 24 }),
                    Intrinsics = new Tensor<double>(new[] { 6.0, 0, 0, 0, 6.0, 0, 0, 0, 1 }, new[] { 3, 3 }),
                    Extrinsics = new Tensor<double>(new[] { 1.0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 1 }, new[] { 4, 4 }),
                    DepthMap = new Tensor<double>(Enumerable.Repeat(1.0, 16).ToArray(), new[] { 4, 4 }),
                    PatchGridSize = patches
                }
            }
        };
    }

    private static Run PretrainConcerto(bool compile, ConcertoPretrainingSample<double>[] samples, double[]? start)
        => Record(compile, () =>
        {
            var options = PointCloudTestOptions.SmallConcerto(Classes);
            options.PretrainingEpochs = 1;
            options.ImagesPerPointCloud = 1;
            options.IntraModalUpcastLevel = options.CrossModalUpcastLevel = 1;
            // Wider than the cloud, so only the image bounds decide which points a view sees.
            options.VisibilityDepthToleranceMeters = 10.0;
            var model = new Concerto<double>(Architecture(), options: options);
            Initialize(model, ref start);
            double loss = model.Pretrain(samples);
            return (model, model.PretrainingBuckets, new[] { loss }, new[] { model.GetParameters().ToArray() },
                new[] { Statistics(model) });
        });

    [Fact(Timeout = 120000)]
    public async Task ConcertoPretraining_ReusesOnePlanPerBucketAndMatchesEager()
    {
        await Task.Yield();
        var samples = Batches().Take(3).Select((cloud, i) => Sample(cloud, 300 + i)).ToArray();
        double[] start;
        using (var model = Build("Concerto"))
        {
            double[]? recorded = null;
            Initialize(model, ref recorded);
            start = recorded ?? throw new InvalidOperationException("Initialize records the weights.");
        }

        AssertPretraining("Concerto", count => PretrainConcerto(false, samples.Take(count).ToArray(), start),
            count => PretrainConcerto(true, samples.Take(count).ToArray(), start));
    }

    // Runs of one, two and three samples, each eager and compiled: what a longer run adds to a shorter one must be equal too.
    // (Sonata's schedules follow the run's length, so a longer run does not repeat the shorter one's steps.)
    private static void AssertPretraining(string model, Func<int, Run> eagerRun, Func<int, Run> compiledRun)
    {
        Run? eagerBefore = null, compiledBefore = null;
        for (int count = 1; count <= 3; count++)
        {
            string what = $"{model} pretraining, {count} step(s)";
            var eager = eagerRun(count);
            var compiled = compiledRun(count);
            Assert.Equal(0, eager.FusedSteps);
            Assert.True(compiled.FusedSteps == count,
                $"{what}: {compiled.FusedSteps} ran on a compiled plan; last miss: {compiled.Miss}");
            // The first two samples have different row counts and one bucket; the third needs another.
            int plans = count < 3 ? 1 : 2;
            Assert.False(compiled.Dynamic);
            Assert.Equal(plans, compiled.Compiles);
            Assert.Equal(plans, compiled.Misses);
            Assert.Equal(count - plans, compiled.Hits);
            Assert.Equal(eager.NextDraw, compiled.NextDraw);
            AssertSameLoss(what, eager.Losses[0], compiled.Losses[0],
                model == "Sonata" ? SinglePrecisionLossTolerance : count == 1 ? FirstLossTolerance : LaterLossTolerance);
            if (eagerBefore is not null && compiledBefore is not null)
            {
                AssertSameUpdate(what, eagerBefore.Parameters[0], eager.Parameters[0], compiledBefore.Parameters[0], compiled.Parameters[0]);
                if (eager.RunningStatistics[0].Length > 0)
                    AssertSameUpdate(what + " (teacher)", eagerBefore.RunningStatistics[0], eager.RunningStatistics[0],
                        compiledBefore.RunningStatistics[0], compiled.RunningStatistics[0]);
            }
            else
            {
                double scale = eager.Parameters[0].Max(value => Math.Abs(value));
                for (int i = 0; i < eager.Parameters[0].Length; i++)
                    Assert.True(Math.Abs(eager.Parameters[0][i] - compiled.Parameters[0][i]) <= LaterLossTolerance * scale,
                        $"{what}: weight {i} is {compiled.Parameters[0][i]:R}, eager {eager.Parameters[0][i]:R}");
            }

            eagerBefore = eager;
            compiledBefore = compiled;
        }
    }

    [Fact]
    public void Buckets_StayWithinTheDynamicRuleAndThePlanCache()
    {
        var limit = new[] { 100000 };
        var key = new[] { 1 };
        var buckets = new PointCloudBuckets();
        Assert.Equal(PointCloudBuckets.Round(100), buckets.Select(key, new[] { 100 }, limit)[0]);
        Assert.Equal(PointCloudBuckets.Round(100), buckets.Select(key, new[] { 90 }, limit)[0]);
        Assert.Equal(PointCloudBuckets.Round(1000), buckets.Select(key, new[] { 1000 }, limit)[0]);
        // The third vector is grown, so the sizes that follow it fit.
        int third = buckets.Select(key, new[] { 3000 }, limit)[0];
        Assert.Equal(PointCloudBuckets.Round(3000) * 3 / 2, third);
        Assert.Equal(third, buckets.Select(key, new[] { 5000 }, limit)[0]);
        Assert.Equal(3, buckets.Misses);
        Assert.Equal(2, buckets.Hits);
        // A vector never exceeds the limit, belongs to one key, and at most as many are kept as plans.
        Assert.Equal(64, buckets.Select(new[] { 2 }, new[] { 60 }, new[] { 64 })[0]);
        for (int i = 3; i < 9; i++) buckets.Select(new[] { i }, new[] { 60 }, limit);
        Assert.Equal(PointCloudBuckets.MaxBuckets, buckets.Count);
        for (int need = 1; need < 5000; need++) Assert.True(PointCloudBuckets.Round(need) >= need);
    }

    [Fact]
    public void Buckets_GrowOnlyTheSizesThatGrew()
    {
        var limit = new[] { int.MaxValue, int.MaxValue, int.MaxValue };
        var buckets = new PointCloudBuckets();
        var capacity = Array.Empty<int>();
        foreach (int first in new[] { 100, 1000, 3000, 6000 })
            capacity = buckets.Select(new[] { 1 }, new[] { first, 100, 100 }, limit);

        int grown = PointCloudBuckets.Round(100) * 3 / 2;
        Assert.Equal(new[] { PointCloudBuckets.Round(6000) * 3 / 2, grown, grown }, capacity);
    }

    [Fact]
    public void Staging_IsLeftToHeadsThatScoreEachPointAlone()
    {
        var model = Build("PointTransformerV3");
        var encoder = model.Layers[0];
        var dense = new DenseLayer<double>(Classes);
        Assert.Same(encoder, PointTransformerV3Encoder<double>.StageableIn(new[] { encoder, dense }));
        Assert.Null(PointTransformerV3Encoder<double>.StageableIn(new ILayer<double>[] { encoder, new BatchNormalizationLayer<double>(), dense }));
    }

    [Fact]
    public void Buckets_SettleWhenSizesVaryAndStayWithinTheMemoryBound()
    {
        for (int seed = 0; seed < 50; seed++)
        {
            var random = RandomHelper.CreateSeededRandom(seed);
            var buckets = new PointCloudBuckets();
            var largest = new int[3];
            for (int batch = 0; batch < 200; batch++)
            {
                // Points per cloud, then a level's rows and its largest cloud, each with its own spread.
                int points = random.Next(8000, 12001);
                var need = new[] { points, (int)(points * (0.4 + 0.2 * random.NextDouble())), (int)(points * (0.3 + 0.1 * random.NextDouble())) };
                for (int d = 0; d < need.Length; d++) largest[d] = Math.Max(largest[d], need[d]);
                var capacity = buckets.Select(new[] { 1 }, need, new[] { int.MaxValue, int.MaxValue, int.MaxValue }, new[] { 1, 1, 1 });
                for (int d = 0; d < need.Length; d++)
                {
                    Assert.True(capacity[d] >= need[d]);
                    Assert.True(capacity[d] <= capacity[0], "a level has more rows than the cloud has points.");
                    Assert.True(capacity[d] <= 2.11 * largest[d], $"size {largest[d]} was given {capacity[d]} rows.");
                }
            }

            Assert.True(buckets.Misses <= 3, $"seed {seed}: {buckets.Misses} vectors for sizes within 20% of each other.");
        }
    }

    [Theory(Timeout = 120000)]
    [InlineData("PointTransformerV3", false)]
    [InlineData("PointTransformerV3", true)]
    [InlineData("Sonata", false)]
    [InlineData("Concerto", false)]
    public async Task Training_WithAnotherPointCountEveryBatch_ReusesAFewPlans(string model, bool indices)
    {
        await Task.Yield();
        var batches = VaryingClouds(20, 0.35);
        double[]? initial = null;
        var eager = Supervised(model, false, batches, ref initial, indices);
        double[] start = initial ?? throw new InvalidOperationException("Initialize records the weights.");
        var compiled = Supervised(model, true, batches, ref initial, indices);
        AssertFewPlans(model, batches.Length, compiled);
        for (int step = 0; step < batches.Length; step++)
            AssertSameLoss($"{model} step {step}", eager.Losses[step], compiled.Losses[step],
                step == 0 ? FirstLossTolerance : UpdateTolerance);
        AssertSameUpdate($"{model} after {batches.Length} steps", start, eager.Parameters[^1], start, compiled.Parameters[^1]);
        Assert.Equal(eager.NextDraw, compiled.NextDraw);
    }

    [Theory(Timeout = 120000)]
    [InlineData("Sonata")]
    [InlineData("Concerto")]
    public async Task Pretraining_WithAnotherPointCountEveryBatch_ReusesAFewPlans(string model)
    {
        await Task.Yield();
        var clouds = VaryingClouds(20, model == "Sonata" ? 2.0 : 0.35);
        double[]? start = null;
        if (model == "Concerto")
            using (var network = Build(model)) Initialize(network, ref start);
        var samples = clouds.Select((cloud, i) => Sample(cloud, 300 + i)).ToArray();
        Run Pretrain(bool compile) => model == "Sonata" ? PretrainSonata(compile, clouds) : PretrainConcerto(compile, samples, start);
        var eager = Pretrain(false);
        var compiled = Pretrain(true);
        AssertFewPlans(model + " pretraining", clouds.Length, compiled);
        AssertSameLoss(model, eager.Losses[0], compiled.Losses[0], UpdateTolerance);
        AssertSameValues(model, eager.Parameters[0], compiled.Parameters[0], UpdateTolerance);
    }

    private void AssertFewPlans(string what, int steps, Run compiled)
    {
        _output.WriteLine($"{what}: {steps} batches of 51 to 77 points, {compiled.Compiles} plans compiled, {compiled.Hits} "
            + $"bucket hits ({100.0 * compiled.Hits / steps:F0}%), {compiled.Misses} misses");
        Assert.True(compiled.FusedSteps == steps, $"{what}: {compiled.FusedSteps} of {steps} steps ran on a plan; last miss: {compiled.Miss}");
        Assert.False(compiled.Dynamic);
        Assert.True(compiled.Compiles <= 3, $"{what}: {compiled.Compiles} plans were compiled.");
        Assert.Equal(steps - compiled.Misses, compiled.Hits);
        Assert.True(compiled.Hits >= steps - 3, $"{what}: only {compiled.Hits} of {steps} batches found a bucket.");
    }

    private static void AssertSameValues(string what, double[] eager, double[] compiled, double tolerance)
    {
        Assert.Equal(eager.Length, compiled.Length);
        double scale = eager.Max(value => Math.Abs(value));
        for (int i = 0; i < eager.Length; i++)
            Assert.True(Math.Abs(eager[i] - compiled[i]) <= tolerance * scale,
                $"{what}: weight {i} is {compiled[i]:R}, eager {eager[i]:R}");
    }

    // A scene whose points all lie within a few cells: each cell's mean position depends on which points a view has, so no
    // cell of a local view is within the tiny matching radius of one of the global view. In the sparse scene every cell
    // holds one point, whose position is the same in every view.
    private static (Run Run, int Fused, int Hybrid, StateEntry[] State, long GradientPlanSteps, string? Miss) PretrainSonataWithAnUnmatchedScene(bool compile, bool endsUnmatched, bool momentum, bool adaptiveRate)
    {
        GradientBasedOptimizerBase<double, Tensor<double>, Tensor<double>> optimizer = momentum
            ? new MomentumOptimizer<double, Tensor<double>, Tensor<double>>(null,
                new MomentumOptimizerOptions<double, Tensor<double>, Tensor<double>>
                {
                    // A plan cannot adapt the rate, so it leaves the update to this optimizer. No loss history is given here to adapt it by.
                    InitialLearningRate = 0.01, UseAdaptiveLearningRate = adaptiveRate, UseAdaptiveMomentum = false
                })
            : new AdamWOptimizer<double, Tensor<double>, Tensor<double>>(null,
                new AdamWOptimizerOptions<double, Tensor<double>, Tensor<double>>
                {
                    // Coefficients single precision holds exactly: a plan takes them as float, and 1 - 0.999f alone
                    // would change every second moment by 1e-5 of its value.
                    InitialLearningRate = 1.0 / 256, WeightDecay = 1.0 / 32, Beta1 = 0.875, Beta2 = 1.0 - 1.0 / 1024,
                    Epsilon = 1.0 / (1 << 27), UseAdaptiveLearningRate = false
                });
        var scenes = new List<Tensor<double>> { Cloud(1, 2.0), Cloud(2, 0.02) };
        if (!endsUnmatched) scenes.Add(Cloud(3, 2.0));
        var state = Array.Empty<StateEntry>();
        long gradientPlanSteps = 0;
        string? miss = null;
        var run = Record(compile, () =>
        {
            var options = PointCloudTestOptions.SmallSonata(Classes);
            options.PretrainingEpochs = 1;
            options.GlobalViewScaleMin = options.GlobalViewScaleMax = 0.9;
            options.LocalViewScaleMin = options.LocalViewScaleMax = 0.35;
            options.UpCastLevel = 0;
            options.MaskJitter = 0;
            options.MatchMaxRadius = 1e-7;
            var model = new Sonata<double>(Architecture(), options: options);
            double loss = model.Pretrain(scenes, optimizer);
            if (!momentum) state = OptimizerState(optimizer, model);
            gradientPlanSteps = model.CompiledStagedObjectives;
            miss = model.LastStagedObjectiveMiss;
            var teacher = model.Teacher ?? throw new InvalidOperationException("Pretraining creates the teacher.");
            return (model, model.PretrainingBuckets, new[] { loss }, new[] { Flatten(model.StudentParameters()) },
                new[] { Flatten(teacher.GetTrainableParameters()) });
        });
        var stepper = TapeTrainingStepper<double>.ForOwner(optimizer);
        return (run, stepper.FusedStepCount, stepper.HybridStepCount, state, gradientPlanSteps, miss);
    }

    private sealed record StateEntry(int Parameter, string Name, double[] Values);

    // Every student tensor's saved state, and the steps that updated it. A plan's state is moved to the eager optimizer first.
    private static StateEntry[] OptimizerState(GradientBasedOptimizerBase<double, Tensor<double>, Tensor<double>> optimizer, Sonata<double> model)
    {
        var parameters = model.StudentParameters();
        optimizer.CarryLiveFusedStateToNextPlan();
        optimizer.MaterializePendingFusedOptimizerStateToEager(model.ReachedStudentParameters(), parameters);
        var entries = new List<StateEntry>();
        for (int i = 0; i < parameters.Count; i++)
        {
            entries.Add(new StateEntry(i, "missed", new double[] { optimizer.MissedStepsOf(parameters[i], i) }));
            foreach (string key in optimizer.GetSortedTapeStateKeyNames())
            {
                var values = optimizer.TryExtractShardTapeStateTensor(key, parameters[i], i, parameters[i].Length, out _)?.ToArray();
                if (values is not null) entries.Add(new StateEntry(i, key, values));
            }
        }
        return entries.ToArray();
    }

    [Theory(Timeout = 120000)]
    // Plans have no update with an adaptive rate: the matched scenes compute their gradients on a plan and the eager
    // optimizer applies them. A normal step after the unmatched one also reads the velocity that one must have left alone.
    [InlineData(true, false, true)]
    // At a fixed rate the plan also makes the momentum update, and must leave the same weights.
    [InlineData(true, false, false)]
    // The default optimizer: weight decay and the moments must not reach the head without a loss.
    [InlineData(false, true, false)]
    // And its bias correction afterwards counts the head's own updates, not the optimizer's steps.
    [InlineData(false, false, false)]
    public async Task SonataPretraining_AStepWithoutLocalMatches_LeavesThatHeadAloneAsEagerDoes(bool momentum, bool endsUnmatched, bool adaptiveRate)
    {
        await Task.Yield();
        var eager = PretrainSonataWithAnUnmatchedScene(false, endsUnmatched, momentum, adaptiveRate);
        var compiled = PretrainSonataWithAnUnmatchedScene(true, endsUnmatched, momentum, adaptiveRate);
        Assert.Equal(0, eager.Fused + eager.Hybrid);
        Assert.Equal(adaptiveRate ? 0 : 1, compiled.Hybrid);
        Assert.Equal(adaptiveRate ? 0 : endsUnmatched ? 1 : 2, compiled.Fused);
        Assert.Equal(0, eager.GradientPlanSteps);
        Assert.True(compiled.GradientPlanSteps == (adaptiveRate ? 2 : 0),
            $"{compiled.GradientPlanSteps} steps took their gradients from a plan; last miss: {compiled.Miss}");
        AssertSameLoss("Sonata", eager.Run.Losses[0], compiled.Run.Losses[0], SinglePrecisionLossTolerance);
        AssertSameValues("student", eager.Run.Parameters[0], compiled.Run.Parameters[0], LaterLossTolerance);
        AssertSameValues("teacher", eager.Run.RunningStatistics[0], compiled.Run.RunningStatistics[0], LaterLossTolerance);
        Assert.Equal(eager.Run.NextDraw, compiled.Run.NextDraw);
        if (momentum) return;
        AssertSameState(eager.State, compiled.State);
        Assert.Contains(eager.State, entry => entry.Name == "missed" && entry.Values[0] == 1.0);
    }

    private void AssertSameState(StateEntry[] eager, StateEntry[] compiled)
    {
        Assert.NotEmpty(eager);
        Assert.Equal(eager.Select(entry => (entry.Parameter, entry.Name)), compiled.Select(entry => (entry.Parameter, entry.Name)));
        foreach (var group in eager.Zip(compiled, (Eager, Compiled) => (Eager, Compiled)).GroupBy(pair => pair.Eager.Name))
        {
            double largest = 0.0, largestRelative = 0.0;
            string where = "no element differs";
            foreach (var (expected, actual) in group)
            {
                Assert.Equal(expected.Values.Length, actual.Values.Length);
                double scale = expected.Values.Max(value => Math.Abs(value));
                for (int i = 0; i < expected.Values.Length; i++)
                {
                    double difference = Math.Abs(expected.Values[i] - actual.Values[i]);
                    if (difference <= largest) continue;
                    largest = difference;
                    largestRelative = scale > 0.0 ? difference / scale : double.PositiveInfinity;
                    where = $"parameter {expected.Parameter}, element {i}: eager {expected.Values[i]:R}, compiled {actual.Values[i]:R}";
                }
            }

            _output.WriteLine($"{group.Key}: largest element difference {largest:R} ({largestRelative:R} of its tensor's largest element); {where}");
            foreach (var (expected, actual) in group)
            {
                double allowed = group.Key == "missed" ? 0.0 : UpdateTolerance * expected.Values.Max(value => Math.Abs(value));
                for (int i = 0; i < expected.Values.Length; i++)
                {
                    Assert.True(Math.Abs(expected.Values[i] - actual.Values[i]) <= allowed,
                        $"{group.Key} of parameter {expected.Parameter}, element {i}: eager {expected.Values[i]:R}, compiled {actual.Values[i]:R}");
                }
            }
        }
    }

    // Labels are read from the closure and every row counts, also through a mean over all of them: a padded row would show.
    private static Tensor<double> CustomLoss(Tensor<double> prediction, Tensor<double> labels)
    {
        Assert.Equal(labels.Shape.ToArray(), prediction.Shape.ToArray());
        var engine = AiDotNet.Tensors.Engines.AiDotNetEngine.Current;
        var difference = engine.TensorSubtract(prediction, labels);
        return engine.ReduceMean(engine.TensorMultiply(difference, difference), new[] { 0, 1 }, keepDims: false);
    }

    // One update per batch with a caller's loss, or per three batches accumulated under the model's own loss.
    private static (Run Run, long Compiled, int Compiles, int Plans, string? Miss) TrainStaged(
        string name, bool compile, bool accumulate, Tensor<double>[] batches, ref double[]? initial)
    {
        double[]? start = initial;
        long objectives = 0;
        int compiles = 0, plans = 0;
        string? miss = null;
        var run = Record(compile, () =>
        {
            var model = Build(name);
            Initialize(model, ref start);
            int group = accumulate ? 3 : 1, steps = batches.Length / group;
            var losses = new double[steps];
            var parameters = new double[steps][];
            var statistics = new double[steps][];
            for (int step = 0; step < steps; step++)
            {
                var clouds = Enumerable.Range(step * group, group).ToArray();
                if (accumulate)
                {
                    model.TrainWithTapeAccumulated(clouds.Select(i => (batches[i], Labels(50 + i, batches[i].Shape[0]))).ToList());
                    losses[step] = model.GetLastLoss();
                }
                else
                {
                    var labels = Labels(50 + step, batches[step].Shape[0]);
                    losses[step] = model.TrainWithCustomLoss(batches[step], prediction => CustomLoss(prediction, labels));
                }
                parameters[step] = model.GetParameters().ToArray();
                statistics[step] = Statistics(model);
            }

            objectives = model.CompiledStagedObjectives;
            compiles = model.StagedObjectivePlans?.Compiles ?? 0;
            plans = model.StagedObjectivePlans?.PlanCount ?? 0;
            miss = model.LastStagedObjectiveMiss;
            return (model, EncoderOf(model).StepBuckets, losses, parameters, statistics);
        });
        initial = start;
        return (run, objectives, compiles, plans, miss);
    }

    [Theory(Timeout = 120000)]
    [InlineData("PointTransformerV3", false)]
    [InlineData("PointTransformerV3", true)]
    [InlineData("Sonata", false)]
    [InlineData("Sonata", true)]
    [InlineData("Concerto", false)]
    [InlineData("Concerto", true)]
    public async Task CustomLossAndAccumulation_WithAnotherPointCountEveryBatch_ReuseAFewPlansAndMatchEager(string model, bool accumulate)
    {
        await Task.Yield();
        var batches = VaryingClouds(12, 0.35);
        double[]? initial = null;
        var eager = TrainStaged(model, false, accumulate, batches, ref initial);
        double[] start = initial ?? throw new InvalidOperationException("Initialize records the weights.");
        var compiled = TrainStaged(model, true, accumulate, batches, ref initial);
        _output.WriteLine($"{model} {(accumulate ? "accumulation" : "custom loss")}: {batches.Length} batches of 51 to 77 points, "
            + $"{compiled.Compiles} plans compiled, {compiled.Run.Hits} bucket hits, {compiled.Run.Misses} misses");
        Assert.Equal(0, eager.Compiled);
        Assert.True(compiled.Compiled == batches.Length,
            $"{model}: {compiled.Compiled} of {batches.Length} batches ran on a plan; last miss: {compiled.Miss}");
        Assert.Equal(compiled.Run.Misses, compiled.Compiles);
        Assert.True(compiled.Compiles <= 3, $"{model}: {compiled.Compiles} plans were compiled.");
        Assert.True(compiled.Plans <= PointCloudBuckets.MaxBuckets);
        for (int step = 0; step < eager.Run.Losses.Length; step++)
        {
            string what = $"{model} step {step}";
            AssertSameLoss(what, eager.Run.Losses[step], compiled.Run.Losses[step], step == 0 ? FirstLossTolerance : LaterLossTolerance);
            AssertSameUpdate(what, step == 0 ? start : eager.Run.Parameters[step - 1], eager.Run.Parameters[step],
                step == 0 ? start : compiled.Run.Parameters[step - 1], compiled.Run.Parameters[step]);
            for (int i = 0; i < eager.Run.RunningStatistics[step].Length; i++)
                AssertSameLoss($"{what} running statistic {i}", eager.Run.RunningStatistics[step][i],
                    compiled.Run.RunningStatistics[step][i], LaterLossTolerance);
        }
        Assert.Equal(eager.Run.NextDraw, compiled.Run.NextDraw);
    }

    [Fact(Timeout = 120000)]
    public async Task CustomLoss_ThatReadsWeights_AndThatThrows_BehavesAsEager()
    {
        await Task.Yield();
        double[]? initial = null;
        var results = new List<double[]>();
        foreach (bool compile in new[] { false, true })
        {
            double[]? start = initial;
            var run = Record(compile, () =>
            {
                var model = Build("PointTransformerV3");
                Initialize(model, ref start);
                var cloud = Cloud(1, 0.25);
                var labels = Labels(50);
                var weight = ((ITrainableLayer<double>)model.Layers[1]).GetTrainableParameters()[0];
                var engine = AiDotNet.Tensors.Engines.AiDotNetEngine.Current;
                double loss = model.TrainWithCustomLoss(cloud, prediction => engine.TensorAdd(CustomLoss(prediction, labels),
                    engine.ReduceMean(engine.TensorMultiply(weight, weight), Enumerable.Range(0, weight.Rank).ToArray(), keepDims: false)));
                Assert.Equal(compile ? 1 : 0, model.CompiledStagedObjectives);
                var parameters = model.GetParameters().ToArray();
                var weights = TrainedWeights(model);
                Assert.NotEmpty(weights);
                var failure = Assert.Throws<NotSupportedException>(() => model.TrainWithCustomLoss(cloud,
                    _ => throw new NotSupportedException("from the loss")));
                Assert.Equal("from the loss", failure.Message);
                // The forward pass before the loss may move the running statistics, which GetParameters also holds.
                Assert.Equal(weights, TrainedWeights(model));
                return (model, EncoderOf(model).StepBuckets, new[] { loss }, new[] { parameters }, new[] { Statistics(model) });
            });
            initial = start;
            results.Add(run.Losses);
            results.Add(run.Parameters[0]);
        }

        AssertSameLoss("weight penalty", results[0][0], results[2][0], FirstLossTolerance);
        double[] from = initial ?? throw new InvalidOperationException("Initialize records the weights.");
        AssertSameUpdate("weight penalty", from, results[1], from, results[3]);
    }

    [Theory(Timeout = 120000)]
    [InlineData("PointTransformerV3")]
    [InlineData("Sonata")]
    [InlineData("Concerto")]
    public async Task Measure_StepTimeAndAllocation(string name)
    {
        await Task.Yield();
        const int points = 512, warmup = 2, measured = 6;
        var clouds = Enumerable.Range(0, 4).Select(i => Cloud(400 + i, 0.6, points)).ToArray();
        var labels = Enumerable.Range(0, 4).Select(i => Labels(500 + i, points)).ToArray();
        foreach (bool compile in new[] { false, true })
        {
            var milliseconds = new double[measured];
            long allocated = 0;
            double first = 0;
            var run = Record(compile, () =>
            {
                var model = Build(name);
                double[]? unused = null;
                Initialize(model, ref unused);
                model.SetTrainingMode(true);
                for (int step = 0; step < warmup + measured; step++)
                {
                    long bytes = AllocationMeter.GetAllocatedBytes();
                    long started = Stopwatch.GetTimestamp();
                    model.Train(clouds[step % clouds.Length], labels[step % labels.Length]);
                    double elapsed = (Stopwatch.GetTimestamp() - started) * 1000.0 / Stopwatch.Frequency;
                    if (step == 0) first = elapsed;
                    if (step < warmup) continue;
                    milliseconds[step - warmup] = elapsed;
                    allocated += AllocationMeter.GetAllocatedBytes() - bytes;
                }

                return (model, EncoderOf(model).StepBuckets, new[] { model.GetLastLoss() }, new[] { new double[1] },
                    new[] { new double[1] });
            });
            Array.Sort(milliseconds);
            _output.WriteLine($"{name} {points} points, double, {(compile ? "compiled" : "eager")}: median step "
                + $"{(milliseconds[measured / 2 - 1] + milliseconds[measured / 2]) / 2:F2} ms (min {milliseconds[0]:F2}, max "
                + $"{milliseconds[measured - 1]:F2}), first step {first:F2} ms, {allocated / measured / 1024.0:F0} KB allocated "
                + $"per step ({(AllocationMeter.IsExactPerThread ? "training thread" : "whole process")}), {run.FusedSteps} fused steps, {run.Compiles} plans compiled");
            Assert.False(double.IsNaN(run.Losses[0]) || double.IsInfinity(run.Losses[0]));
            Assert.True(run.FusedSteps == (compile ? warmup + measured : 0),
                $"{name} ran {run.FusedSteps} fused steps; last miss: {run.Miss}");
        }
    }

    /// <summary>A branch that learns its input width from its first input, so nothing can size its head before a forward reaches it.</summary>
    [TensorLayout(TensorAxis.Batch, TensorAxis.Features, BatchOptional = true, Direction = TensorLayoutDirection.Input)]
    [TensorLayout(TensorAxis.Batch, TensorAxis.Features, BatchOptional = true, Direction = TensorLayoutDirection.Output)]
    private sealed class HeadBranch : LayerBase<double>, IShapeContract
    {
        private readonly FullyConnectedLayer<double> _head;

        internal HeadBranch(FullyConnectedLayer<double> head) : base(new[] { -1 }, new[] { 1 })
        {
            _head = head;
            RegisterSubLayer(head);
        }

        public override bool SupportsTraining => true;
        protected override Tensor<double> ForwardTraced(Tensor<double> input) => _head.Forward(input);
        public override void ResetState() => _head.ResetState();

        public IReadOnlyList<OutputAxisContract>? OutputAxesFor(int inputRank)
        {
            var features = new OutputAxisContract(TensorAxis.Features, AxisRelation.Fixed(1));
            return inputRank switch
            {
                1 => new[] { features },
                2 => new[] { new OutputAxisContract(TensorAxis.Batch, AxisRelation.Same(TensorAxis.Batch)), features },
                _ => null,
            };
        }
    }

    /// <summary>A network whose auxiliary head only a custom loss calls, held directly or, when nested, inside a branch.</summary>
    private sealed class LossHeadNetwork : FeedForwardNeuralNetwork<double>
    {
        internal const double LearningRate = 0.01;

        internal FullyConnectedLayer<double> Head { get; } = new(1, (IActivationFunction<double>)new IdentityActivation<double>());
        internal FullyConnectedLayer<double> LastLayer { get; } = new(2, (IActivationFunction<double>)new IdentityActivation<double>());
        internal LayerBase<double> Auxiliary { get; }
        internal int LossCalls { get; private set; }

        internal LossHeadNetwork(bool nested = false, int seed = 42) : base(
            new NeuralNetworkArchitecture<double>(inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.Regression,
                complexity: NetworkComplexity.Simple, inputSize: 6, outputSize: 3) { RandomSeed = seed },
            new AdamOptimizer<double, Tensor<double>, Tensor<double>>(null, new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>>
            {
                InitialLearningRate = LearningRate,
                UseAdaptiveLearningRate = false,
            }),
            new MeanSquaredErrorLoss<double>())
        {
            Layers.Add(LastLayer);
            Auxiliary = nested ? new HeadBranch(Head) : Head;
        }

        protected override IEnumerable<LayerBase<double>?> GetExtraTrainableLayers()
        {
            foreach (var layer in base.GetExtraTrainableLayers()) yield return layer;
            yield return Auxiliary;
        }

        internal double Step(Tensor<double> input, Tensor<double> target, Tensor<double> headTarget)
            => TrainWithCustomLoss(input, prediction =>
            {
                LossCalls++;
                var loss = new MeanSquaredErrorLoss<double>();
                return Engine.TensorAdd(loss.ComputeTapeLoss(prediction, target), loss.ComputeTapeLoss(Auxiliary.Forward(prediction), headTarget));
            });
    }

    private static Tensor<double> Wave(int seed, int rows, int columns)
        => new(Enumerable.Range(0, rows * columns).Select(i => Math.Sin(0.7 * i + 1.3 * seed)).ToArray(), new[] { rows, columns });

    // Trains the network above, with its head and its last layer sized beforehand or left lazy.
    private static (double[] Losses, double[][] Network, double[][] Head, int LossCalls, int FusedSteps, string Miss) TrainLossHead(
        bool compile, bool nested, bool sizeHead, bool sizeNetwork, int steps = 4)
    {
        var original = TensorCodecOptions.Current;
        try
        {
            TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = compile });
            CompiledTapeTrainingStep<double>.Invalidate();
            using var model = new LossHeadNetwork(nested);
            if (sizeNetwork) model.Predict(Wave(0, 4, 6));
            if (sizeHead) model.Auxiliary.Forward(Wave(0, 4, 2));
            Assert.Equal(sizeHead, model.Head.IsShapeResolved);
            Assert.Equal(!(sizeHead && sizeNetwork), model.HasUninitializedParameters);
            var losses = new double[steps];
            var network = new double[steps][];
            var head = new double[steps][];
            for (int step = 0; step < steps; step++)
            {
                losses[step] = model.Step(Wave(step, 4, 6), Wave(100 + step, 4, 2), Wave(200 + step, 4, 1));
                Assert.False(model.HasUninitializedParameters);
                network[step] = model.GetParameters().ToArray();
                head[step] = model.Head.GetParameters().ToArray();
            }

            return (losses, network, head, model.LossCalls, model.CustomFusedStepCount, model.LastObjectiveMissReason ?? "none recorded");
        }
        finally
        {
            TensorCodecOptions.SetCurrent(original);
            CompiledTapeTrainingStep<double>.Invalidate();
        }
    }

    [Theory(Timeout = 120000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task CustomLoss_TrainsALazyHeadOnlyTheLossReaches_FromTheFirstCompiledStep(bool nested)
    {
        await Task.Yield();
        var eager = TrainLossHead(compile: false, nested, sizeHead: false, sizeNetwork: false);
        var compiled = TrainLossHead(compile: true, nested, sizeHead: false, sizeNetwork: false);

        Assert.Equal(0, eager.FusedSteps);
        Assert.True(compiled.FusedSteps == compiled.Losses.Length,
            $"{compiled.FusedSteps} of {compiled.Losses.Length} steps ran on a compiled plan; last miss: {compiled.Miss}");
        for (int step = 0; step < eager.Losses.Length; step++)
            AssertSameLoss($"step {step}", eager.Losses[step], compiled.Losses[step], step == 0 ? FirstLossTolerance : LaterLossTolerance);

        // Both runs draw the same weights, so equal weights after step one mean the plan's first step already trained the head.
        Assert.Equal(eager.Head[0].Length, compiled.Head[0].Length);
        for (int i = 0; i < eager.Head[0].Length; i++)
            Assert.True(Math.Abs(eager.Head[0][i] - compiled.Head[0][i]) <= UpdateTolerance * LossHeadNetwork.LearningRate,
                $"head value {i} after step one: compiled {compiled.Head[0][i]:R}, eager {eager.Head[0][i]:R}");
        for (int step = 1; step < eager.Losses.Length; step++)
        {
            AssertSameUpdate($"head, step {step}", eager.Head[step - 1], eager.Head[step], compiled.Head[step - 1], compiled.Head[step]);
            AssertSameUpdate($"network, step {step}", eager.Network[step - 1], eager.Network[step], compiled.Network[step - 1], compiled.Network[step]);
        }
    }

    [Fact(Timeout = 120000)]
    public async Task CustomLoss_IsCalledOnceMoreOnlyWhenItAloneReachesALazyLayer()
    {
        await Task.Yield();
        int sized = TrainLossHead(compile: true, nested: true, sizeHead: true, sizeNetwork: true).LossCalls;

        // The network's own forward sizes its layers; only a head behind the loss needs the loss to run once for its shape.
        Assert.Equal(sized, TrainLossHead(compile: true, nested: true, sizeHead: true, sizeNetwork: false).LossCalls);
        Assert.Equal(sized + 1, TrainLossHead(compile: true, nested: true, sizeHead: false, sizeNetwork: true).LossCalls);
        Assert.Equal(sized + 1, TrainLossHead(compile: true, nested: true, sizeHead: false, sizeNetwork: false).LossCalls);
    }

    [Fact(Timeout = 120000)]
    public async Task CustomLoss_IsNotCalledForAShape_WhenSetTrainingModeCanSizeTheHead()
    {
        await Task.Yield();
        // A head the network holds directly gets its size from the shape walk SetTrainingMode runs, before any loss.
        using (var model = new LossHeadNetwork())
        {
            Assert.False(model.Head.IsShapeResolved);
            model.SetTrainingMode(true);
            Assert.True(model.Head.IsShapeResolved);
            Assert.Equal(0, model.LossCalls);
        }

        int sized = TrainLossHead(compile: true, nested: false, sizeHead: true, sizeNetwork: true).LossCalls;
        Assert.Equal(sized, TrainLossHead(compile: true, nested: false, sizeHead: false, sizeNetwork: true).LossCalls);
        Assert.Equal(sized, TrainLossHead(compile: true, nested: false, sizeHead: false, sizeNetwork: false).LossCalls);
    }

    [Fact]
    public void LayersBuiltByInitializers_TakeTheirSeedFromTheirOwnModel_NotTheOneBuiltBefore()
    {
        // The model built just before leaves its seed sequence armed on the thread, which is what the initializers used to draw from.
        (int? Seed, double[] Weights) HeadAfter(int previousSeed, int seed)
        {
            using var previous = new LossHeadNetwork(seed: previousSeed);
            using var model = new LossHeadNetwork(seed: seed);
            int? headSeed = model.Head.RandomSeed;
            model.Head.Forward(Wave(0, 4, 2));
            return (headSeed, model.Head.GetParameters().ToArray());
        }

        var first = HeadAfter(previousSeed: 7, seed: 42);
        var second = HeadAfter(previousSeed: 1234, seed: 42);
        Assert.NotNull(first.Seed);
        Assert.Equal(first.Seed, second.Seed);
        Assert.Equal(first.Weights, second.Weights);
        Assert.NotEqual(first.Weights, HeadAfter(previousSeed: 7, seed: 43).Weights);
    }

    [Fact]
    public void LayoutGraph_NodeTypeEmbedding_DependsOnlyOnItsOwnSeed()
    {
        var field = typeof(AiDotNet.Document.GraphBased.LayoutGraph<double>).GetField("_nodeTypeEmbedding",
            System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic)
            ?? throw new InvalidOperationException("LayoutGraph's node-type embedding was not found.");
        (int? Seed, double[] Weights) EmbeddingAfter(int previousSeed, int seed)
        {
            using var previous = new LossHeadNetwork(seed: previousSeed);
            using var model = new AiDotNet.Document.GraphBased.LayoutGraph<double>(new NeuralNetworkArchitecture<double>(
                inputType: InputType.TwoDimensional, taskType: NeuralNetworkTaskType.MultiClassClassification,
                inputHeight: 4, inputWidth: 8, outputSize: 4) { RandomSeed = seed },
                new AiDotNet.Document.Options.LayoutGraphOptions { NodeDim = 8, EdgeDim = 8, GraphLayers = 1, NumClasses = 4, MaxNodes = 8 });
            var embedding = Assert.IsAssignableFrom<LayerBase<double>>(field.GetValue(model));
            return (embedding.RandomSeed, embedding.GetParameters().ToArray());
        }

        var first = EmbeddingAfter(previousSeed: 7, seed: 42);
        var second = EmbeddingAfter(previousSeed: 1234, seed: 42);
        Assert.NotNull(first.Seed);
        Assert.NotEmpty(first.Weights);
        Assert.Equal(first.Seed, second.Seed);
        Assert.Equal(first.Weights, second.Weights);
        Assert.NotEqual(first.Seed, EmbeddingAfter(previousSeed: 7, seed: 43).Seed);
    }
}
