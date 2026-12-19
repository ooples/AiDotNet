using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.SyntheticData;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.SyntheticData;

/// <summary>
/// Issues #2982 (items 10-12) and #3003 (item 9): Discrete columns decode to integers inside the training range (as
/// SDV's rdt FloatFormatter does for integer columns: clip to [min, max] with enforce_min_max_values, then round),
/// TimeGAN min-max scales each feature in and out (the TimeGAN reference utils.MinMaxScaler), REaLTabFormer trains by
/// teacher-forced next-token cross entropy and samples column c from the earlier columns, and the AutoDiffTab, GOGGLE
/// and TabTransformerGen generators predict [batch, width] row by row.
/// </summary>
public class SyntheticSchemaAndRowwiseFixTests
{
    private static NeuralNetworkArchitecture<double> Architecture(int width) =>
        new(InputType.OneDimensional, NeuralNetworkTaskType.Generative, inputSize: width, outputSize: width);

    /// <summary>
    /// 300 rows: column 0 ~ N(0, 1), column 1 ~ N(100, 10^2), column 2 uniform integers 0..10 (Discrete),
    /// column 3 categorical {0, 1, 2}.
    /// </summary>
    private static (Matrix<double> Data, List<ColumnMetadata> Columns) MixedTable(int rows = 300)
    {
        var random = RandomHelper.CreateSeededRandom(42);
        var data = new Matrix<double>(rows, 4);
        for (int i = 0; i < rows; i++)
        {
            data[i, 0] = Normal(random);
            data[i, 1] = 100.0 + 10.0 * Normal(random);
            data[i, 2] = random.Next(11);
            data[i, 3] = random.Next(3);
        }

        return (data, new List<ColumnMetadata>
        {
            new("x", ColumnDataType.Continuous, columnIndex: 0),
            new("income", ColumnDataType.Continuous, columnIndex: 1),
            new("count", ColumnDataType.Discrete, columnIndex: 2),
            new("kind", ColumnDataType.Categorical, columnIndex: 3),
        });
    }

    private static double Normal(Random random)
    {
        double u1 = 1.0 - random.NextDouble();
        double u2 = random.NextDouble();
        return Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2);
    }

    private static void AssertDiscreteColumn(Matrix<double> generated, int column, double min, double max)
    {
        for (int i = 0; i < generated.Rows; i++)
        {
            double value = generated[i, column];
            Assert.Equal(Math.Round(value), value);
            Assert.InRange(value, min, max);
        }
    }

    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task TabularDataTransformer_DiscreteColumn_IsClippedToTheTrainingRangeThenRounded()
    {
        await System.Threading.Tasks.Task.Yield();
        var (data, columns) = MixedTable();

        // The same fit with the column declared Continuous gives the raw decoded values; Discrete must return
        // round_half_even(clip(raw, 0, 10)), numpy's np.round(np.clip(raw, 0, 10)) and SDV's integer formatting.
        var discrete = new TabularDataTransformer<double>(5, RandomHelper.CreateSeededRandom(3));
        discrete.Fit(data, columns);
        var continuousColumns = columns.Select(c => c.DataType == ColumnDataType.Discrete
            ? new ColumnMetadata(c.Name, ColumnDataType.Continuous, columnIndex: c.ColumnIndex)
            : c).ToList();
        var continuous = new TabularDataTransformer<double>(5, RandomHelper.CreateSeededRandom(3));
        continuous.Fit(data, continuousColumns);

        // Push the normalized value of column 2 off its mode so the raw decode is fractional and out of range.
        var transformed = discrete.Transform(data);
        int offset = discrete.GetTransformInfo(2).StartOffset;
        for (int i = 0; i < transformed.Rows; i++)
        {
            transformed[i, offset] += (i % 7 - 3) * 0.37;
        }

        var raw = continuous.InverseTransform(transformed);
        var decoded = discrete.InverseTransform(transformed);
        int clipped = 0;
        for (int i = 0; i < transformed.Rows; i++)
        {
            double expected = Math.Round(Math.Min(10.0, Math.Max(0.0, raw[i, 2])), MidpointRounding.ToEven);
            Assert.Equal(expected, decoded[i, 2]);
            if (raw[i, 2] < 0 || raw[i, 2] > 10) clipped++;
            Assert.Equal(raw[i, 1], decoded[i, 1]);
        }

        Assert.True(clipped > 0, "The perturbation should push some raw values outside [0, 10].");

        // Exact training rows round-trip to themselves.
        var roundTrip = discrete.InverseTransform(discrete.Transform(data));
        for (int i = 0; i < data.Rows; i++) Assert.Equal(data[i, 2], roundTrip[i, 2]);

        // The range survives serialization.
        var restored = new TabularDataTransformer<double>();
        restored.Deserialize(discrete.Serialize());
        var restoredDecoded = restored.InverseTransform(transformed);
        for (int i = 0; i < transformed.Rows; i++) Assert.Equal(decoded[i, 2], restoredDecoded[i, 2]);

        // Fit keeps the caller's metadata reference; editing its type afterwards must not change what a save/load
        // cycle restores -- decoding follows the fitted Discrete flag.
        columns[2].DataType = ColumnDataType.Continuous;
        var edited = new TabularDataTransformer<double>();
        edited.Deserialize(discrete.Serialize());
        var editedDecoded = edited.InverseTransform(transformed);
        for (int i = 0; i < transformed.Rows; i++) Assert.Equal(decoded[i, 2], editedDecoded[i, 2]);
    }

    [Fact(Timeout = 300000)]
    public async System.Threading.Tasks.Task CtganAndCopulaGan_DiscreteColumn_IsIntegerInsideTheTrainingRange()
    {
        await System.Threading.Tasks.Task.Yield();
        var (data, columns) = MixedTable();

        var ctgan = new CTGANGenerator<double>(Architecture(4), new CTGANOptions<double>
        {
            Seed = 42, EmbeddingDimension = 16, GeneratorDimensions = [32], DiscriminatorDimensions = [32],
            BatchSize = 50, PacSize = 5, VGMModes = 3,
        });
        ctgan.Fit(data, columns, 3);
        AssertDiscreteColumn(ctgan.Generate(200), 2, 0, 10);

        var copula = new CopulaGANGenerator<double>(Architecture(4), new CopulaGANOptions<double>
        {
            Seed = 42, EmbeddingDimension = 16, GeneratorDimensions = [32], DiscriminatorDimensions = [32],
            BatchSize = 50, PacSize = 5, VGMModes = 3,
        });
        copula.Fit(data, columns, 3);
        AssertDiscreteColumn(copula.Generate(200), 2, 0, 10);
    }

    [Fact(Timeout = 300000)]
    public async System.Threading.Tasks.Task TimeGan_OutputIsInTheColumnScaleWithValidCategoriesAndIntegers()
    {
        await System.Threading.Tasks.Task.Yield();
        var (data, columns) = MixedTable();
        var generator = new TimeGANGenerator<double>(Architecture(4), new TimeGANOptions<double>
        {
            Seed = 42, HiddenDimension = 16, NumLayers = 1, SequenceLength = 5, BatchSize = 32,
        });
        generator.Fit(data, columns, 3);
        var generated = generator.Generate(200);

        double incomeMin = Enumerable.Range(0, data.Rows).Min(i => data[i, 1]);
        double incomeMax = Enumerable.Range(0, data.Rows).Max(i => data[i, 1]);
        double incomeMean = Enumerable.Range(0, generated.Rows).Average(i => generated[i, 1]);

        // The reference inverse x = x_unit * (max - min) + min maps the sigmoid range back onto [min, max]; before the
        // fix the raw sigmoid outputs came back (mean 4.4 for a mean-100 column).
        Assert.InRange(incomeMean, incomeMin, incomeMax);
        for (int i = 0; i < generated.Rows; i++)
        {
            Assert.Contains(generated[i, 3], new[] { 0.0, 1.0, 2.0 });
        }

        AssertDiscreteColumn(generated, 2, 0, 10);
    }

    /// <summary>
    /// 300 rows whose column 1 copies column 0 (categorical, 100 rows of each of 0, 1, 2) and column 2 is Discrete
    /// 0..10: a model that predicts column 1 from the state of the earlier columns reproduces the copy.
    /// </summary>
    private static (Matrix<double> Data, List<ColumnMetadata> Columns) CopyTable()
    {
        var random = RandomHelper.CreateSeededRandom(7);
        var data = new Matrix<double>(300, 3);
        for (int i = 0; i < 300; i++)
        {
            data[i, 0] = i % 3;
            data[i, 1] = i % 3;
            data[i, 2] = random.Next(11);
        }

        return (data, new List<ColumnMetadata>
        {
            new("a", ColumnDataType.Categorical, columnIndex: 0),
            new("b", ColumnDataType.Categorical, columnIndex: 1),
            new("n", ColumnDataType.Discrete, columnIndex: 2),
        });
    }

    private static REaLTabFormerGenerator<double> SmallRealTabFormer() =>
        new(Architecture(3), new REaLTabFormerOptions<double>
        {
            Seed = 42, EmbeddingDimension = 16, NumHeads = 2, NumLayers = 1, FeedForwardDimension = 32,
            BatchSize = 50, NumBins = 20, LearningRate = 1e-2, Temperature = 1.0, DropoutRate = 0.0,
        });

    [Fact(Timeout = 300000)]
    public async System.Threading.Tasks.Task REaLTabFormer_LearnsTheMarginalAndTheDependencyOnEarlierColumns()
    {
        await System.Threading.Tasks.Task.Yield();
        var (data, columns) = CopyTable();
        var generator = SmallRealTabFormer();
        generator.Fit(data, columns, 40);
        var generated = generator.Generate(300);

        // Teacher-forced next-token cross entropy is minimized by the data distribution (REaLTabFormer, sec. 3):
        // column 0 is uniform over {0, 1, 2} and column 1 equals column 0. The untrained network that the empty
        // training loop left behind gave 200/0/0 and an agreement near 1/3.
        int agree = 0;
        var counts = new int[3];
        for (int i = 0; i < generated.Rows; i++)
        {
            int a = (int)generated[i, 0];
            Assert.Contains(generated[i, 0], new[] { 0.0, 1.0, 2.0 });
            counts[a]++;
            if (generated[i, 1] == generated[i, 0]) agree++;
        }

        foreach (int count in counts) Assert.InRange(count / 300.0, 0.2, 0.47);
        Assert.True(agree >= 0.8 * generated.Rows, $"column 1 matched column 0 in only {agree} of {generated.Rows} rows");
        AssertDiscreteColumn(generated, 2, 0, 10);
    }

    [Fact(Timeout = 300000)]
    public async System.Threading.Tasks.Task REaLTabFormer_SameSeed_GivesTheSameRows()
    {
        await System.Threading.Tasks.Task.Yield();
        var (data, columns) = CopyTable();
        var first = SmallRealTabFormer();
        first.Fit(data, columns, 3);
        var second = SmallRealTabFormer();
        second.Fit(data, columns, 3);

        var a = first.Generate(50);
        var b = second.Generate(50);
        for (int i = 0; i < a.Rows; i++)
            for (int j = 0; j < a.Columns; j++)
                Assert.Equal(a[i, j], b[i, j]);
    }

    [Fact(Timeout = 300000)]
    public async System.Threading.Tasks.Task REaLTabFormer_ParameterApi_CoversTheEmbeddingsAndHeads()
    {
        await System.Threading.Tasks.Task.Yield();
        var (data, columns) = CopyTable();
        var generator = SmallRealTabFormer();
        generator.Fit(data, columns, 1);

        // The fitted embeddings, attention projections and heads live outside Layers; the flat parameter vector
        // must still carry them, or exporting and re-applying it cannot restore the trained generator.
        long layerParameters = generator.Layers.Sum(layer => layer.ParameterCount);
        var parameters = generator.GetParameters();
        Assert.Equal(generator.ParameterCount, parameters.Length);
        Assert.True(parameters.Length > layerParameters,
            $"flat parameters ({parameters.Length}) hold only the feed-forward Layers ({layerParameters})");

        generator.SetParameters(new Vector<double>(parameters.Length));
        var tokenEmbedding = (AiDotNet.NeuralNetworks.Layers.EmbeddingLayer<double>)(typeof(REaLTabFormerGenerator<double>)
            .GetField("_tokenEmbedding", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)
            ?.GetValue(generator) ?? throw new InvalidOperationException("token embedding not found"));
        Assert.All(tokenEmbedding.GetParameters().ToArray(), value => Assert.Equal(0.0, value));
    }

    [Fact(Timeout = 300000)]
    public async System.Threading.Tasks.Task REaLTabFormer_Half_SingleColumnCausalMaskHasNoNaN()
    {
        await System.Threading.Tasks.Task.Yield();
        // One column: BOS attends only to itself. The allowed mask entry used to be 0 * (-1e9 -> -inf in Half) = NaN.
        var data = new Matrix<Half>(30, 1);
        for (int i = 0; i < 30; i++) data[i, 0] = (Half)(i % 3);
        var generator = new REaLTabFormerGenerator<Half>(
            new NeuralNetworkArchitecture<Half>(InputType.OneDimensional, NeuralNetworkTaskType.Generative, inputSize: 1, outputSize: 1),
            new REaLTabFormerOptions<Half> { Seed = 3, EmbeddingDimension = 8, NumHeads = 2, NumLayers = 1, FeedForwardDimension = 16, DropoutRate = 0.0 });
        generator.Fit(data, new List<ColumnMetadata> { new("a", ColumnDataType.Categorical, columnIndex: 0) }, 1);

        Assert.False(Half.IsNaN(generator.GetLastLoss()), "the training loss is NaN");
    }

    private static TabLLMGenGenerator<double> SmallTabLLMGen() =>
        new(Architecture(3), new TabLLMGenOptions<double>
        {
            Seed = 42, EmbeddingDimension = 16, NumHeads = 2, NumLayers = 1, FeedForwardDimension = 32,
            BatchSize = 50, NumBins = 20, LearningRate = 1e-2, Temperature = 1.0, DropoutRate = 0.0,
            SchemaTokensPerColumn = 2,
        });

    /// <summary>
    /// TabLLMGen's Fit tokenized the rows and then ran an empty training loop, so Generate sampled from the random
    /// initial network. It now trains the causal transformer on the teacher-forced next-token cross entropy of the
    /// value tokens (GReaT, Borisov et al. 2023), whose minimizer is the data distribution: column 0 uniform over
    /// {0, 1, 2} and column 1 equal to column 0.
    /// </summary>
    [Fact(Timeout = 300000)]
    public async System.Threading.Tasks.Task TabLLMGen_LearnsTheMarginalAndTheDependencyOnEarlierColumns()
    {
        await System.Threading.Tasks.Task.Yield();
        var (data, columns) = CopyTable();
        var generator = SmallTabLLMGen();
        generator.Fit(data, columns, 40);
        var generated = generator.Generate(300);

        int agree = 0;
        var counts = new int[3];
        for (int i = 0; i < generated.Rows; i++)
        {
            Assert.Contains(generated[i, 0], new[] { 0.0, 1.0, 2.0 });
            counts[(int)generated[i, 0]]++;
            if (generated[i, 1] == generated[i, 0]) agree++;
        }

        foreach (int count in counts) Assert.InRange(count / 300.0, 0.2, 0.47);
        Assert.True(agree >= 0.8 * generated.Rows, $"column 1 matched column 0 in only {agree} of {generated.Rows} rows");
        AssertDiscreteColumn(generated, 2, 0, 10);
    }

    /// <summary>
    /// The vocabulary was sized from the caller's column metadata, which for a categorical column given without its
    /// categories holds none, so the column got two value tokens and category 2 was tokenized as category 1: the
    /// generator could never emit it. The vocabulary now comes from the prepared columns, whose categories are the
    /// data's.
    /// </summary>
    [Fact(Timeout = 300000)]
    public async System.Threading.Tasks.Task TabLLMGen_CategoricalColumnWithoutCategories_GeneratesEveryCategory()
    {
        await System.Threading.Tasks.Task.Yield();
        var (data, columns) = CopyTable();
        Assert.All(columns.Take(2), column => Assert.Empty(column.Categories));
        var generator = SmallTabLLMGen();
        generator.Fit(data, columns, 1);
        var generated = generator.Generate(300);

        for (int column = 0; column < 2; column++)
        {
            var seen = new HashSet<double>();
            for (int i = 0; i < generated.Rows; i++) seen.Add(generated[i, column]);
            Assert.Equal(new[] { 0.0, 1.0, 2.0 }, seen.OrderBy(v => v).ToArray());
        }
    }

    [Fact(Timeout = 300000)]
    public async System.Threading.Tasks.Task TabLLMGen_SameSeed_GivesTheSameRows()
    {
        await System.Threading.Tasks.Task.Yield();
        var (data, columns) = CopyTable();
        var first = SmallTabLLMGen();
        first.Fit(data, columns, 3);
        var second = SmallTabLLMGen();
        second.Fit(data, columns, 3);

        var a = first.Generate(50);
        var b = second.Generate(50);
        for (int i = 0; i < a.Rows; i++)
            for (int j = 0; j < a.Columns; j++)
                Assert.Equal(a[i, j], b[i, j]);
    }

    /// <summary>
    /// The NN Predict path feeds the architecture's input into embedding-wide FFN layers. An explicit architecture
    /// whose input is narrower than the embedding (3 columns, EmbeddingDimension 16) reaches them through a projection,
    /// so a 3-wide input predicts the architecture's 16-wide output instead of failing on the FFN's width.
    /// </summary>
    [Fact(Timeout = 300000)]
    public async System.Threading.Tasks.Task TabLLMGen_Predict_AcceptsTheArchitecturesInputWidth()
    {
        await System.Threading.Tasks.Task.Yield();
        var generator = new TabLLMGenGenerator<double>(
            new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression,
                inputSize: 3, outputSize: 16),
            new TabLLMGenOptions<double> { Seed = 7, EmbeddingDimension = 16, NumHeads = 2, NumLayers = 1, FeedForwardDimension = 32, DropoutRate = 0.0 });
        var input = new Tensor<double>(new[] { 2, 3 }, new Vector<double>(new[] { 0.1, -0.4, 0.7, 1.2, 0.0, -0.3 }));

        var output = generator.Predict(input);

        Assert.Equal(new[] { 2, 16 }, output.Shape.ToArray());
        Assert.All(output.ToArray(), v => Assert.False(double.IsNaN(v) || double.IsInfinity(v)));
    }

    public static IEnumerable<object[]> RowwiseGenerators()
    {
        yield return new object[] { "AutoDiffTab" };
        yield return new object[] { "GOGGLE" };
        yield return new object[] { "TabTransformerGen" };
    }

    private static NeuralNetworkBase<double> CreateRowwise(string kind, int width) => kind switch
    {
        "AutoDiffTab" => new AutoDiffTabGenerator<double>(Architecture(width),
            new AutoDiffTabOptions<double> { Seed = 7, MLPDimensions = [32, 32], TimestepEmbeddingDimension = 8 }),
        "GOGGLE" => new GOGGLEGenerator<double>(Architecture(width),
            new GOGGLEOptions<double> { Seed = 7, HiddenDimension = 16, LatentDimension = 4, NumGNNLayers = 2 }),
        _ => new TabTransformerGenGenerator<double>(Architecture(width),
            new TabTransformerGenOptions<double> { Seed = 7, EmbeddingDimension = 8, NumHeads = 2, NumLayers = 1, FeedForwardDimension = 16 }),
    };

    [Theory(Timeout = 120000)]
    [MemberData(nameof(RowwiseGenerators))]
    public async System.Threading.Tasks.Task Predict_IsRowwise_AndSizesFromTheLastAxis(string kind)
    {
        await System.Threading.Tasks.Task.Yield();
        const int width = 16;
        var model = CreateRowwise(kind, width);
        var random = RandomHelper.CreateSeededRandom(11);
        var batch = new Tensor<double>(new[] { 2, width });
        for (int i = 0; i < batch.Length; i++) batch.SetFlat(i, random.NextDouble() * 2 - 1);
        var row0 = new Tensor<double>(new[] { 1, width });
        var row1 = new Tensor<double>(new[] { 1, width });
        for (int j = 0; j < width; j++)
        {
            row0.SetFlat(j, batch.GetFlat(j));
            row1.SetFlat(j, batch.GetFlat(width + j));
        }

        var single0Before = model.Predict(row0);
        var output = model.Predict(batch);

        // [2, 16] in, [2, 16] out (before the fix: one 32-wide row after a rebuild, or one 16-wide mixed row).
        Assert.Equal(new[] { 2, width }, output.Shape.ToArray());
        var single0 = model.Predict(row0);
        var single1 = model.Predict(row1);
        Assert.Equal(new[] { 1, width }, single0.Shape.ToArray());
        for (int j = 0; j < width; j++)
        {
            // A batch never rebuilds the network, and each output row depends only on its own input row.
            Assert.Equal(single0Before.GetFlat(j), single0.GetFlat(j), 12);
            Assert.Equal(single0.GetFlat(j), output.GetFlat(j), 10);
            Assert.Equal(single1.GetFlat(j), output.GetFlat(width + j), 10);
        }
    }
}
