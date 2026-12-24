using AiDotNet.SelfSupervisedLearning;
using AiDotNet.Models.Results;
using System;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Threading.Tasks;
using AiDotNet.ActivationFunctions;
using AiDotNet.Data.Loaders;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Tabular;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using static AiDotNet.Tests.UnitTests.NeuralNetworks.TabularReference;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

/// <summary>
/// TabNetNetwork against the pytorch-tabnet package: outputs, losses and weights over three Adam steps, masks and explanations,
/// and the pre-training loss with gradients. Fixture: tools/reference-data/tabnet_reference.py.
/// </summary>
public class TabNetNetworkPaperTests
{
    private static readonly Lazy<JsonElement> Fixture = Load("tabnet_reference.json");

    private static NeuralNetworkArchitecture<double> Architecture(NeuralNetworkTaskType task, int columns, int outputs)
        => new(InputType.OneDimensional, task, inputSize: columns, outputSize: outputs);

    private static TabNetOptions<double> Small() => new()
    {
        FeatureDimension = 8, OutputDimension = 8, NumDecisionSteps = 2, NumSharedLayers = 1, NumStepSpecificLayers = 1,
        CategoricalColumns = [0, 2], CategoricalCardinalities = [3, 3], Seed = 3, LearningRateDecayRate = 1,
    };

    // Four columns, the first and third of three categories that are always equal; the class is that category.
    private static (Tensor<double> X, Tensor<double> Y) Table(int rows)
    {
        var x = new Tensor<double>([rows, 4]);
        var y = new Tensor<double>([rows, 3]);
        for (int i = 0; i < rows; i++)
        {
            x[i, 0] = x[i, 2] = i % 3;
            x[i, 1] = Math.Sin(i);
            x[i, 3] = Math.Cos(2 * i);
            y[i, i % 3] = 1;
        }
        return (x, y);
    }

    private static TabNetNetwork<double> Classifier(TabNetOptions<double>? options = null)
        => new(Architecture(NeuralNetworkTaskType.MultiClassClassification, 4, 3), options ?? Small());

    private static (TabNetNetwork<double> Network, TabNetOptions<double> Options, JsonElement Case, Tensor<double> X) Build(int index)
    {
        var fixture = Fixture.Value;
        var reference = fixture.GetProperty("cases")[index];
        var groups = Integers(reference.GetProperty("groups"));
        var options = new TabNetOptions<double>
        {
            OutputDimension = reference.GetProperty("decision").GetInt32(),
            FeatureDimension = reference.GetProperty("attention").GetInt32(),
            NumDecisionSteps = reference.GetProperty("steps").GetInt32(),
            NumSharedLayers = reference.GetProperty("shared").GetInt32(),
            NumStepSpecificLayers = reference.GetProperty("independent").GetInt32(),
            VirtualBatchSize = reference.GetProperty("ghost").GetInt32(),
            MaskFunction = reference.GetProperty("mask").GetString() == "entmax" ? TabNetMaskFunction.Entmax15 : TabNetMaskFunction.Sparsemax,
            ColumnGroups = groups.Length > 0 ? groups : null,
            CategoricalColumns = Integers(reference.GetProperty("categoricalColumns")),
            CategoricalCardinalities = Integers(reference.GetProperty("cardinalities")),
            CategoricalEmbeddingDimensions = Integers(reference.GetProperty("embeddingDimensions")),
            RelaxationFactor = fixture.GetProperty("relaxation").GetDouble(),
            SparsityCoefficient = fixture.GetProperty("sparsity").GetDouble(),
            BatchNormalizationMomentum = fixture.GetProperty("momentum").GetDouble(),
            LearningRate = fixture.GetProperty("rate").GetDouble(),
            // The package's settings where they differ from the authors' code.
            Epsilon = 1e-15, LearningRateDecayRate = 1, UseOutputBias = false,
        };
        var task = reference.GetProperty("task").GetString() switch
        {
            "classes" => NeuralNetworkTaskType.MultiClassClassification,
            "binary" => NeuralNetworkTaskType.BinaryClassification,
            _ => NeuralNetworkTaskType.Regression,
        };
        int columns = reference.GetProperty("columns").GetInt32();
        var network = new TabNetNetwork<double>(Architecture(task, columns, reference.GetProperty("outputs").GetInt32()), options);
        var x = new Tensor<double>([Fixture.Value.GetProperty("rows").GetInt32(), columns], new Vector<double>(Values(reference.GetProperty("x"))));
        return (network, options, reference, x);
    }

    [Theory(Timeout = 120000)]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    [InlineData(4)]
    public async Task Network_ReproducesThePackagesOutputLossesUpdatesAndMasks(int index)
    {
        await Task.Yield();
        var (network, options, reference, x) = Build(index);
        SetTrainedWeights(network, Values(reference.GetProperty("weights")));
        var target = new Tensor<double>([x.Shape[0], reference.GetProperty("outputs").GetInt32()], new Vector<double>(Values(reference.GetProperty("target"))));

        AssertClose(Values(reference.GetProperty("output")), network.Predict(x).ToVector().ToArray(), 1e-10, "output");
        foreach (double loss in Values(reference.GetProperty("losses")))
        {
            network.Train(x, target);
            Assert.Equal(loss, network.GetLastLoss(), 8);
        }
        AssertClose(Values(reference.GetProperty("after")), TrainedWeights(network), 1e-7, "weights after three steps");
        // Also depends on the running statistics of every batch norm.
        AssertClose(Values(reference.GetProperty("outputAfter")), network.Predict(x).ToVector().ToArray(), 1e-7, "output after three steps");

        var explanation = network.Explain(x);
        AssertClose(Values(reference.GetProperty("explanation")), explanation.Importance.ToVector().ToArray(), 1e-7, "importance");
        AssertClose(Values(reference.GetProperty("masks")), explanation.StepMasks.SelectMany(mask => mask.ToVector().ToArray()).ToArray(), 1e-7, "masks");
        Assert.Equal(options.NumDecisionSteps, explanation.StepMasks.Count);
    }

    [Theory(Timeout = 120000)]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    [InlineData(4)]
    public async Task PretrainingLoss_IsThePackagesWithItsGradients(int index)
    {
        await Task.Yield();
        var (network, options, reference, x) = Build(index);
        var pretraining = reference.GetProperty("pretraining");
        var encoder = (TabNetAttentiveEncoderLayer<double>)network.Layers[0];
        var weights = Values(pretraining.GetProperty("weights"));
        // The encoder's weights come first; the output layer's own ones play no part here.
        var all = TrainedWeights(network);
        int head = options.OutputDimension * reference.GetProperty("outputs").GetInt32();
        SetTrainedWeights(network, weights.Take(all.Length - head).Concat(all.Skip(all.Length - head)).ToArray());
        var task = new TabNetPretrainingTask<double>(AiDotNetEngine.Current, encoder, options, RandomHelper.CreateSeededRandom(1));
        int position = all.Length - head;
        foreach (var parameter in task.DecoderParameters)
            for (int i = 0; i < parameter.Length; i++) parameter.SetFlat(i, weights[position++]);
        Assert.Equal(weights.Length, position);

        network.SetTrainingMode(true);
        int embeddings = (options.CategoricalCardinalities ?? []).Length;
        // The first step's mask weights follow the vectors and the feature transformers' linear layers.
        int mask = embeddings + options.NumSharedLayers + (options.NumDecisionSteps + 1) * options.NumStepSpecificLayers;
        var watched = task.Parameters.Take(embeddings).Append(task.Parameters[mask]).ToArray();
        using var tape = new GradientTape<double>();
        var loss = task.Loss([x, new Tensor<double>([x.Shape[0], encoder.GroupCount], new Vector<double>(Values(pretraining.GetProperty("hidden"))))]);
        var gradients = tape.ComputeGradients(loss, watched);
        Assert.Equal(pretraining.GetProperty("loss").GetDouble(), loss[0], 9);
        AssertClose(Values(pretraining.GetProperty("maskGradient")), gradients[watched[^1]].ToVector().ToArray(), 1e-9, "mask gradient");
        AssertClose(Values(pretraining.GetProperty("embeddingGradient")),
            watched.Take(embeddings).SelectMany(table => gradients[table].ToVector().ToArray()).ToArray(), 1e-9, "embedding gradient");
    }

    [Fact(Timeout = 60000)]
    public async Task Defaults_AreThePapers()
    {
        await Task.Yield();
        // Arik and Pfister 2021, appendix, "Forest Cover Type", and the authors' experiment_covertype.py. The paper's m_B = 0.7
        // is the weight of the old average, and the code's 6 steps include the one before the first mask.
        var options = new TabNetOptions<double>();
        Assert.Equal((5, 64, 64, 1.5, 1e-4), (options.NumDecisionSteps, options.FeatureDimension, options.OutputDimension, options.RelaxationFactor, options.SparsityCoefficient));
        Assert.Equal((2, 2, 512, 0.3, 1e-5), (options.NumSharedLayers, options.NumStepSpecificLayers, options.VirtualBatchSize, options.BatchNormalizationMomentum, options.Epsilon));
        Assert.Equal((0.02, 0.95, 500, 0.0), (options.LearningRate, options.LearningRateDecayRate, options.LearningRateDecaySteps, options.MaxGradNorm));
        Assert.Equal((TabNetMaskFunction.Sparsemax, 0.0), (options.MaskFunction, options.DropoutRate));
        // The package's defaults, because the authors published no pre-training code.
        Assert.Equal((0.2, 100, 1024, 1, 1), (options.PretrainingMaskingRate, options.PretrainingEpochs, options.PretrainingBatchSize, options.PretrainingNumSharedLayers, options.PretrainingNumStepSpecificLayers));
    }

    [Fact(Timeout = 60000)]
    public async Task Training_UsesTheRateAndDecayOfTheOptions()
    {
        await Task.Yield();
        var options = Small();
        options.LearningRate = 0.005;
        options.LearningRateDecayRate = 0.5;
        options.LearningRateDecaySteps = 2;
        var used = Assert.IsAssignableFrom<GradientBasedOptimizerOptions<double, Tensor<double>, Tensor<double>>>(
            Classifier(options).ResolveTrainingOptimizer().GetOptions());
        Assert.Equal(0.005, used.InitialLearningRate);
        var schedule = Assert.IsType<AiDotNet.LearningRateSchedulers.ExponentialLRScheduler>(used.LearningRateScheduler);
        // Halved over two steps, smoothly: 0.005 * 0.5^(step / 2).
        foreach (double expected in new[] { 0.0035355339059327377, 0.0025, 0.0017677669529663688, 0.00125 })
            Assert.Equal(expected, schedule.Step(), 12);
    }

    [Fact(Timeout = 60000)]
    public async Task LearningRate_FollowsTheAuthorsExponentialDecay()
    {
        await Task.Yield();
        // tf.train.exponential_decay: rate * 0.95 ^ (step / 500).
        var schedule = new TabNetOptions<double>().CreateSchedule();
        for (int step = 0; step <= 1000; step++)
        {
            if (step % 250 == 0) Assert.Equal(0.02 * Math.Pow(0.95, step / 500.0), schedule.CurrentLearningRate, 12);
            schedule.Step();
        }
    }

    [Theory(Timeout = 60000)]
    [InlineData(NeuralNetworkTaskType.Regression, null, true)]
    [InlineData(NeuralNetworkTaskType.MultiClassClassification, null, false)]
    [InlineData(NeuralNetworkTaskType.MultiClassClassification, true, true)]
    [InlineData(NeuralNetworkTaskType.Regression, false, false)]
    public async Task InitialWeights_AreGlorotUniform(NeuralNetworkTaskType task, bool? useBias, bool hasBias)
    {
        await Task.Yield();
        const int columns = 30, width = 64;
        var weights = TrainedWeights(new TabNetNetwork<double>(Architecture(task, columns, 7), new TabNetOptions<double> { Seed = 9, UseOutputBias = useBias }));
        int position = 0;
        double[] Next(int count) => weights.Skip((position += count) - count).Take(count).ToArray();
        void Uniform(int inputs, int outputs)
            => Assert.InRange(Next(inputs * outputs).Max(Math.Abs), 0.97 * Math.Sqrt(6.0 / (inputs + outputs)), Math.Sqrt(6.0 / (inputs + outputs)));
        Uniform(columns, 4 * width);
        for (int layer = 1; layer < 2 + 6 * 2; layer++) Uniform(2 * width, 4 * width);
        for (int step = 0; step < 5; step++) Uniform(width, columns);
        foreach (int count in new[] { columns }.Concat(Enumerable.Repeat(4 * width, 6 * 4)).Concat(Enumerable.Repeat(columns, 5)))
        {
            Assert.All(Next(count), scale => Assert.Equal(1.0, scale));
            Assert.All(Next(count), shift => Assert.Equal(0.0, shift));
        }
        Uniform(width, 7);
        Assert.All(Next(hasBias ? 7 : 0), bias => Assert.Equal(0.0, bias));
        Assert.Equal(weights.Length, position);
    }

    [Fact(Timeout = 60000)]
    public async Task Predict_TreatsEveryRowAloneAndLeavesTheNetworkUnchanged()
    {
        await Task.Yield();
        var network = Classifier();
        var (x, y) = Table(12);
        for (int i = 0; i < 3; i++) network.Train(x, y);
        var before = network.GetParameters().ToArray();
        var together = network.Predict(x);
        for (int row = 0; row < 12; row++)
        {
            var alone = network.Predict(new Tensor<double>([1, 4], new Vector<double>([x[row, 0], x[row, 1], x[row, 2], x[row, 3]])));
            for (int k = 0; k < 3; k++) Assert.Equal(together[row, k], alone[0, k], 12);
        }
        // Includes the running statistics.
        Assert.Equal(before, network.GetParameters().ToArray());
    }

    [Fact(Timeout = 60000)]
    public async Task SparsityLoss_IsFiniteInHalfPrecision_WhereAMaskIsZero()
    {
        await Task.Yield();
        var encoder = new TabNetAttentiveEncoderLayer<Half>(8, decisionDimension: 4, attentionDimension: 8, numSteps: 2);
        encoder.SetTrainingMode(true);
        var rows = new Tensor<Half>([4, 8], new Vector<Half>(Enumerable.Range(0, 32).Select(i => (Half)(3.0 * Math.Sin(1.3 * i + 0.2) * (1 + i % 4))).ToArray()));
        var output = encoder.Forward(rows);
        var sparsity = encoder.TakeSparsityLoss();
        Assert.NotNull(sparsity);
        if (sparsity is null) return;
        Assert.InRange((double)sparsity[0], 0.0, Math.Log(8) + 0.01);
        Assert.All(output.ToVector().ToArray(), value => Assert.InRange((double)value, 0.0, 1e3));
        Assert.Null(encoder.TakeSparsityLoss());
        Assert.Contains(encoder.Explain(rows).Masks.SelectMany(mask => mask.ToVector().ToArray()), value => (double)value == 0.0);
    }

    [Theory(Timeout = 60000)]
    [InlineData(3.0)]
    [InlineData(-1.0)]
    [InlineData(0.5)]
    [InlineData(double.NaN)]
    public async Task InvalidCategory_IsRefusedWithItsRowAndColumn(double code)
    {
        await Task.Yield();
        var network = Classifier();
        var (x, y) = Table(6);
        x[4, 2] = code;
        Assert.Contains("Row 4, column 2", Assert.Throws<ArgumentException>(() => network.Predict(x)).Message);
        Assert.Contains("Row 4, column 2", Assert.Throws<ArgumentException>(() => network.Train(x, y)).Message);
        Assert.Throws<ArgumentException>(() => network.Pretrain(x));
    }

    [Fact(Timeout = 60000)]
    public async Task InvalidOptions_AreRefused()
    {
        await Task.Yield();
        void Refused(Action<TabNetOptions<double>> change)
        {
            var options = Small();
            change(options);
            Assert.ThrowsAny<ArgumentException>(() => Classifier(options));
        }
        Refused(o => o.CategoricalColumns = [0, 4]);
        Refused(o => o.CategoricalEmbeddingDimensions = [2]);
        Refused(o => o.ColumnGroups = [0, 0, 1]);
        Refused(o => o.NumDecisionSteps = 0);
        Refused(o => o.FeatureDimension = 0);
        Refused(o => o.OutputDimension = 0);
        Refused(o => o.RelaxationFactor = 0.9);
        Refused(o => o.SparsityCoefficient = -1);
        Refused(o => o.NumSharedLayers = o.NumStepSpecificLayers = 0);
        Refused(o => o.VirtualBatchSize = 1);
        Refused(o => o.BatchNormalizationMomentum = 0);
        Refused(o => o.Epsilon = 0);
        Refused(o => o.DropoutRate = 1);
        Refused(o => o.LearningRateDecayRate = 1.1);
        Refused(o => o.LearningRateDecaySteps = 0);
        Refused(o => o.PretrainingMaskingRate = 1);
        Refused(o => o.PretrainingNumSharedLayers = o.PretrainingNumStepSpecificLayers = 0);
    }

    private static void AssertPredictsTheCategory(Tensor<double> probabilities)
    {
        for (int i = 0; i < probabilities.Shape[0]; i++)
            Assert.True(probabilities[i, i % 3] > 0.5, $"row {i}: {probabilities[i, i % 3]}");
    }

    [Fact(Timeout = 240000)]
    public async Task Pretraining_LowersItsLossAndTrainsOnlyTheEncoder()
    {
        await Task.Yield();
        var options = Small();
        options.PretrainingEpochs = 100;
        options.PretrainingBatchSize = 24;
        var network = Classifier(options);
        int count = TrainedWeights(network).Length;
        var encoder = network.Layers[0].GetParameters().ToArray();
        var head = network.Layers[1].GetParameters().ToArray();

        var losses = network.Pretrain(Table(48).X);

        Assert.Equal(100, losses.Count);
        Assert.True(losses.Skip(80).Average() < 0.8 * losses.Take(5).Average(), $"The loss went from {losses[0]} to {losses[99]}.");
        Assert.Equal(count, TrainedWeights(network).Length);
        Assert.NotEqual(encoder, network.Layers[0].GetParameters().ToArray());
        Assert.Equal(head, network.Layers[1].GetParameters().ToArray());

        var (x, y) = Table(24);
        for (int i = 0; i < 100; i++) network.Train(x, y);
        AssertPredictsTheCategory(network.Predict(x));
    }

    [Fact(Timeout = 60000)]
    public async Task PretrainingBatches_HideTheAskedShareOfTheGroups()
    {
        await Task.Yield();
        const int rows = 500;
        var options = Small();
        options.PretrainingBatchSize = 200;
        options.PretrainingMaskingRate = 0.3;
        options.ColumnGroups = [0, 1, 0, 2];
        var network = Classifier(options);
        var table = Table(rows).X;
        for (int i = 0; i < rows; i++) table[i, 1] = i; // names the row
        var task = new TabNetPretrainingTask<double>(AiDotNetEngine.Current, (TabNetAttentiveEncoderLayer<double>)network.Layers[0], options, RandomHelper.CreateSeededRandom(4));
        var batches = task.Batches(table, options.PretrainingBatchSize).ToList();

        Assert.Equal(new[] { 200, 200, 100 }, batches.Select(batch => batch[0].Shape[0]));
        Assert.Equal(Enumerable.Range(0, rows), batches.SelectMany(batch => Enumerable.Range(0, batch[0].Shape[0]).Select(i => (int)batch[0][i, 1])).OrderBy(i => i));
        Assert.All(batches, batch => Assert.Equal(3, batch[1].Shape[1]));
        // Binomial(1500, 0.3) has a deviation of 18.
        Assert.InRange(batches.Sum(batch => batch[1].ToVector().ToArray().Sum()), 360, 540);
    }

    [Fact(Timeout = 60000)]
    public async Task Importance_HasAShareForEachColumnInTableOrder()
    {
        await Task.Yield();
        var network = Classifier();
        var (x, y) = Table(12);
        for (int i = 0; i < 10; i++) network.Train(x, y);
        var importance = network.GetAttentionFeatureImportance(x);
        Assert.Equal(new[] { "feature_0", "feature_1", "feature_2", "feature_3" }, importance.Keys);
        Assert.Equal(1.0, importance.Values.Sum(), 9);
        foreach (var mask in network.Explain(x).StepMasks)
            for (int row = 0; row < 12; row++) Assert.Equal(1.0, Enumerable.Range(0, 4).Sum(column => mask[row, column]), 9);
        Assert.Throws<NotSupportedException>(() => network.GetFeatureImportance());
    }

    [Fact(Timeout = 60000)]
    public async Task FileOfTheEarlierVersion_IsRefused()
    {
        await Task.Yield();
        // The layers the network built before every step had batch norms of its own.
        var architecture = new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.MultiClassClassification,
            inputSize: 4, outputSize: 3, layers:
            [
                new TabNetEncoderLayer<double>(4, 8, 8, 2),
                new DenseLayer<double>(3, (IActivationFunction<double>)new SoftmaxActivation<double>()),
            ]);
        var earlier = new TabNetNetwork<double>(architecture, Small());
        earlier.Predict(Table(4).X);
        byte[] file = earlier.Serialize();
        Assert.Contains("earlier version", Assert.Throws<InvalidDataException>(() => Classifier().Deserialize(file)).Message);
    }

    [Fact(Timeout = 120000)]
    public async Task Builder_PretrainsBeforeTraining()
    {
        var (x, y) = Table(48);
        var network = Classifier();
        network.Predict(x);
        var before = network.Layers[0].GetParameters().ToArray();
        // A step of training is far too small here to change a weight visibly.
        Task<AiModelResult<double, Tensor<double>, Tensor<double>>> Build(Action<SelfSupervisedLearningConfig<double>> settings)
            => new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
                .ConfigureModel(network)
                .ConfigureSelfSupervisedLearning(settings)
                .ConfigureOptimizer(new AdamWOptimizer<double, Tensor<double>, Tensor<double>>(network,
                    new AdamWOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 1e-9, MinLearningRate = 0, MaxIterations = 1 }))
                .ConfigureDataLoader(DataLoaders.FromTensors(x, y))
                .BuildAsync();

        var report = (await Build(settings => { settings.PretrainingEpochs = 5; settings.BatchSize = 8; })).SelfSupervisedLearningPretrainingResult;

        Assert.NotNull(report);
        Assert.Equal(5, report?.EpochsRun);
        Assert.Equal(5, report?.EpochLosses.Count);
        Assert.True(report?.StepsRun >= 5);
        Assert.True(report?.RepresentationStdDev > 0);
        var after = network.Layers[0].GetParameters().ToArray();
        Assert.True(before.Zip(after, (a, b) => Math.Abs(a - b)).Max() > 1e-4, "Pre-training left the encoder as it was.");
        // A setting the network doesn't take is refused instead of ignored.
        var refused = await Assert.ThrowsAsync<NotSupportedException>(() => Build(settings => settings.Temperature = 0.5));
        Assert.Contains("Temperature", refused.Message);
    }

    [Fact(Timeout = 120000)]
    public async Task Builder_TrainsPredictsSavesLoadsAndClones()
    {
        var (x, y) = Table(24);
        var network = Classifier();
        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(network)
            .ConfigureOptimizer(new AdamOptimizer<double, Tensor<double>, Tensor<double>>(network,
                new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>> { InitialLearningRate = 0.02, MaxIterations = 80 }))
            .ConfigureDataLoader(DataLoaders.FromTensors(x, y))
            .BuildAsync();
        AssertPredictsTheCategory(result.Predict(x));

        var expected = network.Predict(x).ToVector().ToArray();
        var restored = Classifier(Small());
        restored.Deserialize(network.Serialize());
        AssertClose(expected, restored.Predict(x).ToVector().ToArray(), 1e-12, "restored");
        AssertClose(expected, network.Clone().Predict(x).ToVector().ToArray(), 1e-12, "clone");
    }
}
