using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.Json;
using System.Threading.Tasks;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.SyntheticData;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Optimization;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Training;
using Xunit;
using static AiDotNet.Tests.UnitTests.NeuralNetworks.TabularReference;

namespace AiDotNet.Tests.IntegrationTests.SyntheticData;

/// <summary>
/// TabDDPM against its authors' code, and its flow matching setting against the code of TabbyFlow: the network, the loss, three steps
/// of the optimizer and the way back from noise. Fixture: tools/reference-data/tabddpm_reference.py.
/// </summary>
[Collection("FusedOptimizerGlobalState")]
public class TabDDPMPaperTests
{
    private static readonly Lazy<JsonElement> Fixture = Load("tabddpm_reference.json");

    public static IEnumerable<object[]> Cases() => Fixture.Value.GetProperty("cases").EnumerateArray()
        .SelectMany((entry, i) => new[] { new object[] { i, false }, new object[] { i, true } });

    public static IEnumerable<object[]> DiffusionCases() => Numbered("diffusion");

    public static IEnumerable<object[]> FlowCases() => Numbered("flow");

    private static IEnumerable<object[]> Numbered(string process) => Fixture.Value.GetProperty("cases").EnumerateArray()
        .Select((entry, i) => (entry, i)).Where(pair => pair.entry.GetProperty("process").GetString() == process)
        .Select(pair => new object[] { pair.i });

    private static JsonElement Case(int number) => Fixture.Value.GetProperty("cases")[number];

    private static int Rows => Fixture.Value.GetProperty("rows").GetInt32();

    private static Tensor<double> Table(JsonElement values, int rows)
    {
        var numbers = Values(values);
        return new Tensor<double>(new[] { rows, numbers.Length / rows }, new Vector<double>(numbers));
    }

    private static double[] Even() => Enumerable.Repeat(1.0 / Rows, Rows).ToArray();

    private static NeuralNetworkArchitecture<double> Architecture(int columns, List<AiDotNet.Interfaces.ILayer<double>>? layers = null)
        => new(InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: columns, outputSize: columns, layers: layers);

    // A generator that was fitted to the table of the case, then given the reference's weights.
    private static TabDDPMGenerator<double> Fitted(JsonElement entry)
    {
        int numbers = entry.GetProperty("numbers").GetInt32(), classes = entry.GetProperty("classes").GetInt32();
        var cards = Integers(entry.GetProperty("cards"));
        var labels = Integers(entry.GetProperty("labels"));
        var x = Values(entry.GetProperty("x"));
        var codes = Values(entry.GetProperty("codes"));
        var widths = classes > 0 ? cards.Append(classes).ToArray() : cards;
        var data = new Matrix<double>(Rows, numbers + widths.Length);
        for (int row = 0; row < Rows; row++)
        {
            for (int column = 0; column < numbers; column++) data[row, column] = x[row * numbers + column];
            int offset = row * cards.Sum();
            for (int column = 0; column < cards.Length; column++)
            {
                data[row, numbers + column] = Array.IndexOf(codes, 1.0, offset, cards[column]) - offset;
                offset += cards[column];
            }

            if (classes > 0) data[row, numbers + cards.Length] = labels[row];
        }

        var columns = Enumerable.Range(0, numbers).Select(i => new ColumnMetadata($"number{i}", ColumnDataType.Continuous, columnIndex: i))
            .Concat(widths.Select((width, i) => new ColumnMetadata($"category{i}", ColumnDataType.Categorical,
                Enumerable.Range(0, width).Select(value => value.ToString()).ToArray(), columnIndex: numbers + i))).ToList();
        bool flow = entry.GetProperty("process").GetString() == "flow";
        var generator = new TabDDPMGenerator<double>(Architecture(columns.Count), new TabDDPMOptions<double>
        {
            Process = flow ? TabularGenerationProcess.VariationalFlowMatching : TabularGenerationProcess.Diffusion,
            MLPDimensions = Integers(entry.GetProperty("hidden")),
            TimestepEmbeddingDimension = entry.GetProperty("embedding").GetInt32(),
            NumTimesteps = flow ? 1000 : entry.GetProperty("timesteps").GetInt32(),
            BetaSchedule = !flow && entry.GetProperty("schedule").GetString() == "linear" ? BetaSchedule.Linear : BetaSchedule.SquaredCosine,
            TargetColumn = classes > 0 ? columns.Count - 1 : null,
            LearningRate = Fixture.Value.GetProperty("rate").GetDouble(),
            WeightDecay = Fixture.Value.GetProperty("decay").GetDouble(),
            TrainingSteps = 3,
            Seed = 1,
        });
        generator.Fit(data, columns);
        SetTrainedWeights(generator, Values(entry.GetProperty("weights")));
        generator.StartTraining(3);
        return generator;
    }

    private static Tensor<double>? Classes(JsonElement entry)
    {
        int classes = entry.GetProperty("classes").GetInt32();
        if (classes == 0) return null;
        return AiDotNetEngine.Current.TensorOneHot<double>(new Tensor<int>(Integers(entry.GetProperty("labels")), new[] { Rows }), classes);
    }

    private static TabularNoiseProcess<double>.TrainingBatch Batch(JsonElement entry, TabularNoiseProcess<double> process)
    {
        var numbers = Table(entry.GetProperty("x"), Rows);
        var codes = Table(entry.GetProperty("codes"), Rows);
        var noise = Table(entry.GetProperty("noise"), Rows);
        return process is TabularDiffusion<double> diffusion
            ? diffusion.Batch(numbers, codes, Even(), Integers(entry.GetProperty("times")), noise,
                diffusion.LogCodes(Table(entry.GetProperty("redrawn"), Rows)))
            : ((TabularFlowMatching<double>)process).Batch(numbers, codes, Even(), entry.GetProperty("numberWeight").GetDouble(),
                Values(entry.GetProperty("times")), noise);
    }

    private static Tensor<double> Input(TabularNoiseProcess<double>.TrainingBatch batch, Tensor<double>? classes)
        => AiDotNetEngine.Current.TensorConcatenate(
            classes is null ? new[] { batch.Rows, batch.Times } : new[] { batch.Rows, batch.Times, classes }, axis: 1);

    [Theory(Timeout = 120000)]
    [MemberData(nameof(Cases))]
    public async Task NetworkLossAndOptimizerSteps_MatchTheAuthors(int number, bool compiled)
    {
        await Task.Yield();
        var original = TensorCodecOptions.Current;
        try
        {
            TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableCompilation = compiled });
            CompiledTapeTrainingStep<double>.Invalidate();
            var entry = Case(number);
            var generator = Fitted(entry);
            var classes = Classes(entry);
            var batch = Batch(entry, generator.Process);
            AssertClose(Values(entry.GetProperty("noisy")), batch.Rows.ToArray(), 1e-10, "noisy row");
            AssertClose(Values(entry.GetProperty("output")), generator.Predict(Input(batch, classes)).ToArray(), 1e-10, "output");

            var losses = Values(entry.GetProperty("losses"));
            for (int step = 0; step < losses.Length; step++)
            {
                double loss = generator.Process.Loss(generator.Predict(Input(batch, classes)), batch.Targets)[0];
                AssertClose(new[] { losses[step] }, new[] { loss }, 1e-7, $"loss of step {step}");
                generator.SetTrainingMode(true);
                generator.TrainStep(batch, classes);
                generator.SetTrainingMode(false);
            }

            AssertClose(Values(entry.GetProperty("after")), TrainedWeights(generator), 1e-7, "weight");
        }
        finally
        {
            TensorCodecOptions.SetCurrent(original);
            CompiledTapeTrainingStep<double>.Invalidate();
        }
    }

    [Theory]
    [MemberData(nameof(DiffusionCases))]
    public void UndoingAStep_MatchesTheAuthors(int number)
    {
        var entry = Case(number);
        int numbers = entry.GetProperty("numbers").GetInt32();
        var process = new TabularDiffusion<double>(numbers, Integers(entry.GetProperty("cards")), entry.GetProperty("timesteps").GetInt32(),
            entry.GetProperty("schedule").GetString() == "linear" ? BetaSchedule.Linear : BetaSchedule.SquaredCosine);
        AssertClose(Values(entry.GetProperty("kept")), process.Kept.ToArray(), 1e-12, "kept share");

        var engine = AiDotNetEngine.Current;
        var output = Table(entry.GetProperty("output"), Rows);
        var noisy = Table(entry.GetProperty("noisy"), Rows);
        foreach (var step in entry.GetProperty("back").EnumerateArray())
        {
            int t = step.GetProperty("step").GetInt32();
            if (step.TryGetProperty("numbers", out var expectedNumbers))
            {
                var earlier = process.PreviousNumbers(engine.TensorNarrow(noisy, 1, 0, numbers), engine.TensorNarrow(output, 1, 0, numbers),
                    t, t == 0 ? null : Table(entry.GetProperty("noise"), Rows));
                AssertClose(Values(expectedNumbers), earlier.ToArray(), 1e-9, $"number at step {t}");
            }

            if (!step.TryGetProperty("shares", out var expectedShares)) continue;
            var shares = engine.TensorExp(process.PreviousCategories(process.LogCodes(Table(entry.GetProperty("redrawn"), Rows)),
                engine.TensorNarrow(output, 1, numbers, process.CategoryWidth), t));
            AssertClose(Values(expectedShares), shares.ToArray(), 1e-9, $"share at step {t}");
        }
    }

    // One column of two categories and the noise 0.1, 0.2, 0.3: the kept shares are 0.9, 0.72 and 0.504.
    private static TabularDiffusion<double> TwoCategories() => new(0, new[] { 2 }, 3, BetaSchedule.Linear, 0.1 * 3 / 1000, 0.3 * 3 / 1000);

    private static Tensor<double> Row(params double[] values) => new(values, new[] { 1, values.Length });

    [Fact]
    public void CategoryLoss_IsTheBoundOfThePaper()
    {
        // The row holds the second category, the noisy row the first, and the network calls both equally likely.
        var process = TwoCategories();
        double Loss(int time)
        {
            var batch = process.Batch(new Tensor<double>(new[] { 1, 0 }), Row(0, 1), new[] { 1.0 }, new[] { time },
                new Tensor<double>(new[] { 1, 0 }), process.LogCodes(Row(1, 0)));
            return process.Loss(Row(0, 0), batch.Targets)[0];
        }

        // What is left of the row after the last step, compared with even odds.
        double prior = 0.248 * Math.Log(0.248 / 0.5) + 0.752 * Math.Log(0.752 / 0.5);
        // q(x_0 | x_1, x_0) ~ (0.9, 0.1) * (0.05, 0.95); q(x_0 | x_1, even odds) ~ (0.9, 0.1) * (0.5, 0.5).
        double q0 = 0.045 / 0.14, q1 = 0.095 / 0.14;
        double divergence = q0 * Math.Log(q0 / 0.9) + q1 * Math.Log(q1 / 0.1);
        Assert.Equal(3 * divergence + prior, Loss(1), 10);
        // At the first step the likelihood of the row: q ~ (0.95, 0.05) * (0.5, 0.5).
        Assert.Equal(-3 * Math.Log(0.05) + prior, Loss(0), 10);
    }

    [Fact]
    public void CategorySharesOneStepEarlier_FollowThePaper_EvenWhenTheyAreTiny()
    {
        var engine = AiDotNetEngine.Current;
        var process = TwoCategories();
        AssertClose(new[] { 0.9, 0.1 }, engine.TensorExp(process.PreviousCategories(process.LogCodes(Row(1, 0)), Row(0, 0), 1)).ToArray(),
            1e-10, "share");

        // With a noise of 1e-12 both unscaled shares are below 1e-10: about 1.44e-11 and 5e-13.
        const double noise = 1e-12;
        var faint = new TabularDiffusion<double>(0, new[] { 2 }, 3, BetaSchedule.Linear, noise * 3 / 1000, noise * 3 / 1000);
        double rare = 1 / (1 + Math.Exp(25));
        double first = (1 - noise / 2) * ((1 - noise) * rare + noise / 2), second = noise / 2 * ((1 - noise) * (1 - rare) + noise / 2);
        AssertClose(new[] { first / (first + second), second / (first + second) },
            engine.TensorExp(faint.PreviousCategories(faint.LogCodes(Row(1, 0)), Row(-25, 0), 1)).ToArray(), 1e-6, "tiny share");
    }

    [Fact]
    public void ChosenCategories_ComeAsOftenAsTheirShare()
    {
        const int rows = 20000;
        var odds = new Tensor<double>(new[] { rows, 2 });
        for (int row = 0; row < rows; row++)
        {
            odds[row, 0] = Math.Log(0.9);
            odds[row, 1] = Math.Log(0.1);
        }

        var chosen = TwoCategories().Choose(odds, AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(5));
        // Within five standard errors.
        Assert.InRange(chosen[0].ToArray().Count(category => category == 0) / (double)rows, 0.889, 0.911);
    }

    // The solver's last step ends at the end time, where the authors' solver interpolates; both follow the path within its tolerance.
    [Theory]
    [MemberData(nameof(FlowCases))]
    public void FollowingTheFlow_EndsWhereTheAuthorsEnd(int number)
    {
        var entry = Case(number);
        var generator = Fitted(entry);
        var process = (TabularFlowMatching<double>)generator.Process;
        var classes = Classes(entry);
        var engine = AiDotNetEngine.Current;
        Tensor<double> Network(Tensor<double> rows, Tensor<double> times) => generator.Predict(engine.TensorConcatenate(
            classes is null ? new[] { rows, times } : new[] { rows, times, classes }, axis: 1));

        // The reference followed the flow after its three steps.
        SetTrainedWeights(generator, Values(entry.GetProperty("after")));
        var noise = Table(entry.GetProperty("noise"), Rows);
        double time = entry.GetProperty("velocity").GetProperty("time").GetDouble();
        var times = new Tensor<double>(Enumerable.Repeat(time, Rows).ToArray(), new[] { Rows, 1 });
        AssertClose(Values(entry.GetProperty("velocity").GetProperty("slope")), process.Velocity(noise, Network(noise, times), time).ToArray(),
            1e-9, "slope");
        AssertClose(Values(entry.GetProperty("end")), process.SampleFrom(noise, Network).ToArray(), 1e-3, "end");
    }

    [Fact]
    public void Solver_FollowsAKnownPath()
    {
        // y' = -2 t y has the solution exp(-t^2).
        var engine = AiDotNetEngine.Current;
        var end = DormandPrinceSolver<double>.Solve((time, state) => engine.TensorMultiplyScalar(state, -2 * time),
            new Tensor<double>(new[] { 1.0, -3.0 }, new[] { 2, 1 }), 0.0, 1.5, 1e-9, 1e-9);
        AssertClose(new[] { Math.Exp(-2.25), -3 * Math.Exp(-2.25) }, end.ToArray(), 1e-7, "state");
    }

    [Fact]
    public void Numbers_AreMappedAsTheAuthorsMapThem()
    {
        var reference = Fixture.Value.GetProperty("numbers");
        int columns = reference.GetProperty("columns").GetInt32();
        var table = Values(reference.GetProperty("table"));
        var generator = new TabDDPMGenerator<double>(Architecture(columns), new TabDDPMOptions<double> { Seed = 1 });
        var numbers = Table(reference.GetProperty("table"), table.Length / columns);
        generator.LearnNumbers(numbers.ToMatrix());
        var mapped = generator.MapNumbers(numbers);
        AssertClose(Values(reference.GetProperty("mapped")), mapped.ToArray(), 1e-6, "mapped number");
    }

    [Fact]
    public void UntrainedNetwork_StartsAsPyTorchStartsIt()
    {
        var layer = new TabularDenoiserLayer<double>(40, new[] { 200, 300 }, classCount: 50, embeddingWidth: 100);
        var tensors = layer.GetTrainableParameters();
        int[] inputs = { 40, 100, 100, 100, 200, 300 };
        for (int i = 0; i < inputs.Length; i++)
        {
            double bound = 1 / Math.Sqrt(inputs[i]);
            var weights = tensors[2 * i].ToArray();
            Assert.All(weights.Concat(tensors[2 * i + 1].ToArray()), value => Assert.InRange(value, -bound, bound));
            // Uniform: a third of the squared bound, within five standard errors.
            double variance = weights.Average(value => value * value), exact = bound * bound / 3;
            Assert.InRange(variance, exact * (1 - 5 * Math.Sqrt(0.8 / weights.Length)), exact * (1 + 5 * Math.Sqrt(0.8 / weights.Length)));
        }

        var vectors = tensors[tensors.Count - 1].ToArray();
        Assert.Equal(50 * 100, vectors.Length);
        Assert.InRange(vectors.Average(value => value * value), 1 - 5 * Math.Sqrt(2.0 / 5000), 1 + 5 * Math.Sqrt(2.0 / 5000));
    }

    private static (Matrix<double> Data, List<ColumnMetadata> Columns) TwoGroups()
    {
        // The class decides where the number lies and which color goes with it; the count is one of three whole values.
        var random = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(4);
        var data = new Matrix<double>(240, 4);
        for (int row = 0; row < data.Rows; row++)
        {
            int group = row % 3 == 0 ? 1 : 0;
            data[row, 0] = (group == 1 ? 100 : -100) + random.NextDouble() * 10;
            data[row, 1] = group;
            data[row, 2] = random.Next(3) * 2;
            data[row, 3] = group == 1 ? 2 : random.Next(2);
        }

        return (data, new List<ColumnMetadata>
        {
            new("number", ColumnDataType.Continuous, columnIndex: 0),
            new("group", ColumnDataType.Categorical, new[] { "0", "1" }, columnIndex: 1),
            new("count", ColumnDataType.Discrete, columnIndex: 2),
            new("color", ColumnDataType.Categorical, new[] { "0", "1", "2" }, columnIndex: 3),
        });
    }

    private static TabDDPMOptions<double> Small(TabularGenerationProcess process, int? target) => new()
    {
        Process = process, TargetColumn = target, MLPDimensions = new[] { 64, 64 }, TimestepEmbeddingDimension = 32, NumTimesteps = 50,
        BatchSize = 120, LearningRate = 5e-3, TrainingSteps = 600, Seed = 11,
    };

    [Theory(Timeout = 600000)]
    [InlineData(TabularGenerationProcess.Diffusion, null)]
    [InlineData(TabularGenerationProcess.Diffusion, 1)]
    [InlineData(TabularGenerationProcess.VariationalFlowMatching, null)]
    [InlineData(TabularGenerationProcess.VariationalFlowMatching, 1)]
    public async Task NewRows_KeepWhatBelongsTogether(TabularGenerationProcess process, int? target)
    {
        await Task.Yield();
        var (data, columns) = TwoGroups();
        var generator = new TabDDPMGenerator<double>(Architecture(4), Small(process, target));
        generator.Fit(data, columns);
        var rows = generator.Generate(400);

        int together = Enumerable.Range(0, 400).Count(row =>
            rows[row, 0] > 0 == (rows[row, 1] == 1) && (rows[row, 3] == 2) == (rows[row, 1] == 1));
        Assert.True(together >= 360, $"Only {together} of 400 rows keep the number, group and color together.");
        Assert.InRange(Enumerable.Range(0, 400).Count(row => rows[row, 1] == 1), 80, 190);
        Assert.All(rows.GetColumn(2).ToArray(), value => Assert.Contains(value, new[] { 0.0, 2.0, 4.0 }));
        Assert.All(rows.GetColumn(0).ToArray(), value => Assert.InRange(value, -100, 110));
    }

    [Fact]
    public void AStreamedTable_IsReadInGroupsOfColumnsAndInWholeBatches()
    {
        var (data, _) = TwoGroups();
        int passes = 0;
        IEnumerable<Vector<double>> Read(int? seed)
        {
            passes++;
            var order = Enumerable.Range(0, data.Rows);
            if (seed is { } value)
            {
                var random = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(value);
                order = order.OrderBy(_ => random.Next()).ToArray();
            }

            foreach (int row in order) yield return data.GetRow(row);
        }

        // Room for three of the four columns.
        var table = new StreamedTable<double>(data.Rows, Read, cells: 3 * data.Rows);
        passes = 0;
        var groups = table.ColumnGroups().ToList();
        Assert.Equal(2, passes);
        Assert.Equal(new[] { 0, 3 }, groups.Select(group => group.First));
        Assert.Equal(data.GetColumn(2).ToArray(), groups[0].Cells.GetColumn(2).ToArray());
        Assert.Equal(data.GetColumn(3).ToArray(), groups[1].Cells.GetColumn(0).ToArray());

        var batches = table.Batches(100, seed: 5).ToList();
        Assert.Equal(new[] { 100, 100, 40 }, batches.Select(batch => batch.Rows));
        Assert.Equal(data.GetColumn(0).ToArray().OrderBy(value => value),
            batches.SelectMany(batch => batch.GetColumn(0).ToArray()).OrderBy(value => value));

        var tooShort = new StreamedTable<double>(data.Rows + 1, Read);
        Assert.Contains("every pass", Assert.Throws<InvalidOperationException>(() => tooShort.ColumnGroups().ToList()).Message);
    }

    [Fact]
    public void AStreamedFit_LearnsTheColumnsOfTheWholeTable()
    {
        var (data, columns) = TwoGroups();
        TabDDPMGenerator<double> Create()
        {
            var options = Small(TabularGenerationProcess.Diffusion, 1);
            options.Columns = columns;
            options.TrainingSteps = 3;
            return new TabDDPMGenerator<double>(Architecture(4), options);
        }

        IEnumerable<Vector<double>> Read(int? seed) => Enumerable.Range(0, data.Rows).Select(row => data.GetRow(row));
        var whole = Create();
        whole.Fit(data, columns);
        var streamed = Create();
        // One column at a time.
        ((IFitsTable<double>)streamed).FitStream(new StreamedTable<double>(data.Rows, Read, cells: 1), default);

        var numbers = new Tensor<double>(new[] { 2, 2 }, new Vector<double>(new[] { 103.0, 2.0, -95.0, 4.0 }));
        Assert.Equal(whole.MapNumbers(numbers).ToArray(), streamed.MapNumbers(numbers).ToArray());
        for (int column = 0; column < 4; column++)
        {
            Assert.Equal(whole.Columns[column].Name, streamed.Columns[column].Name);
            Assert.Equal(column, streamed.Columns[column].ColumnIndex);
            Assert.Equal(whole.Columns[column].Mean, streamed.Columns[column].Mean);
            Assert.Equal(whole.Columns[column].Categories, streamed.Columns[column].Categories);
        }
    }

    [Fact(Timeout = 600000)]
    public async Task AStreamingLoader_TrainsThroughTheBuilder()
    {
        var (data, columns) = TwoGroups();
        var options = Small(TabularGenerationProcess.Diffusion, 1);
        options.Columns = columns;
        var loader = new AiDotNet.Data.Loaders.StreamingDataLoader<double, Tensor<double>, Tensor<double>>(data.Rows, (row, _) =>
        {
            var cells = Tensor<double>.FromVector(data.GetRow(row));
            return Task.FromResult((cells, cells));
        }, batchSize: 50);
        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(new TabDDPMGenerator<double>(Architecture(4), options))
            .ConfigureDataLoader(loader)
            .BuildAsync();

        var rows = result.GenerateSamples(200);
        int together = Enumerable.Range(0, 200).Count(row =>
            rows[row, 0] > 0 == (rows[row, 1] == 1) && (rows[row, 3] == 2) == (rows[row, 1] == 1));
        Assert.True(together >= 180, $"Only {together} of 200 rows keep the number, group and color together.");
    }

    [Fact]
    public async Task AStreamingLoaderWithATarget_IsRefused()
    {
        var (data, _) = TwoGroups();
        var loader = new AiDotNet.Data.Loaders.StreamingDataLoader<double, Tensor<double>, Tensor<double>>(data.Rows, (row, _) =>
            Task.FromResult((Tensor<double>.FromVector(data.GetRow(row)), new Tensor<double>(new[] { 1 }))), batchSize: 50);
        var error = await Assert.ThrowsAsync<InvalidOperationException>(() => new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(new TabDDPMGenerator<double>(Architecture(4), Small(TabularGenerationProcess.Diffusion, null)))
            .ConfigureDataLoader(loader)
            .BuildAsync());
        Assert.Contains("no separate target", error.Message);
    }

    [Fact(Timeout = 600000)]
    public async Task ChosenClass_IsWrittenInEveryRow_AlsoAfterLoading()
    {
        await Task.Yield();
        var (data, columns) = TwoGroups();
        var generator = new TabDDPMGenerator<double>(Architecture(4), Small(TabularGenerationProcess.Diffusion, 1));
        generator.Fit(data, columns);
        var restored = new TabDDPMGenerator<double>(Architecture(4), Small(TabularGenerationProcess.Diffusion, 1));
        restored.Deserialize(generator.Serialize());
        // Categorical columns count from 0: the group is the first one.
        var column = new Vector<double>(new double[50]);
        foreach (var model in new[] { generator, restored })
        {
            var rows = model.Generate(50, column, new Vector<double>(Enumerable.Repeat(1.0, 50).ToArray()));
            Assert.All(rows.GetColumn(1).ToArray(), value => Assert.Equal(1.0, value));
            Assert.True(rows.GetColumn(0).ToArray().Count(value => value > 0) >= 45);
            // The color is another column than the target.
            Assert.Throws<NotSupportedException>(() => model.Generate(50, new Vector<double>(Enumerable.Repeat(1.0, 50).ToArray()), column));
        }
    }

    [Fact(Timeout = 120000)]
    public async Task OwnLayers_ReplaceTheHiddenOnes()
    {
        await Task.Yield();
        var (data, columns) = TwoGroups();
        var layers = new List<AiDotNet.Interfaces.ILayer<double>>
        {
            new DenseLayer<double>(24, new AiDotNet.ActivationFunctions.ReLUActivation<double>() as AiDotNet.Interfaces.IActivationFunction<double>),
        };
        var options = Small(TabularGenerationProcess.Diffusion, 1);
        options.TrainingSteps = 5;
        var generator = new TabDDPMGenerator<double>(Architecture(4, layers), options);
        generator.Fit(data, columns);
        Assert.Equal(2, generator.Layers.Count);
        Assert.Equal(4, generator.Generate(6).Columns);
    }

    [Fact]
    public void Options_StartAtTheAuthorsConfiguration()
    {
        var options = new TabDDPMOptions<double>();
        Assert.Equal(TabularGenerationProcess.Diffusion, options.Process);
        Assert.Equal(new[] { 256, 256 }, options.MLPDimensions);
        Assert.Equal(128, options.TimestepEmbeddingDimension);
        Assert.Equal(1000, options.NumTimesteps);
        Assert.Equal(BetaSchedule.SquaredCosine, options.BetaSchedule);
        Assert.Equal(4096, options.BatchSize);
        Assert.Equal(1e-3, options.LearningRate);
        Assert.Equal(1e-5, options.WeightDecay);
        Assert.Equal(1000, options.TrainingSteps);
        Assert.Equal(0.0, options.DropoutRate);
    }

    public static TheoryData<Action<TabDDPMOptions<double>>> BadSettings() => new()
    {
        options => options.MLPDimensions = Array.Empty<int>(),
        options => options.TimestepEmbeddingDimension = 1,
        options => options.DropoutRate = 1,
        options => options.NumTimesteps = 1,
        options => options.BetaSchedule = (BetaSchedule)99,
        options => { options.BetaSchedule = BetaSchedule.Linear; options.NumTimesteps = 20; },
        options => options.TrainingSteps = 0,
        options => options.BatchSize = 0,
        options => options.LearningRate = 0,
        options => options.WeightDecay = -1,
        options => options.TargetColumn = -1,
    };

    [Theory]
    [MemberData(nameof(BadSettings))]
    public void ImpossibleSettings_AreRefused(Action<TabDDPMOptions<double>> spoil)
    {
        var options = new TabDDPMOptions<double>();
        spoil(options);
        Assert.ThrowsAny<ArgumentException>(options.Validate);
        Assert.ThrowsAny<ArgumentException>(() => new TabDDPMGenerator<double>(Architecture(4), options));
    }

    [Fact]
    public void ANumericTargetColumn_IsRefused()
    {
        var (data, columns) = TwoGroups();
        var generator = new TabDDPMGenerator<double>(Architecture(4), Small(TabularGenerationProcess.Diffusion, 0));
        Assert.Contains("numeric", Assert.Throws<ArgumentException>(() => generator.Fit(data, columns)).Message);
    }
}
