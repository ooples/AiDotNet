using AiDotNet.Data.Loaders;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.SyntheticData;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.SyntheticData;

/// <summary>Every generator, trained on a table through AiModelBuilder: it learns, writes rows, and survives saving and cloning.</summary>
public class GeneratorBuilderTests
{
    private const int Rows = 24;

    // amount: continuous; plan: the codes 3, 5 and 9; churned: 0 or 1.
    private static readonly double[] Plans = { 3, 5, 9 };

    private static Matrix<double> Table()
    {
        var table = new Matrix<double>(Rows, 3);
        for (int row = 0; row < Rows; row++)
        {
            table[row, 0] = (row % 2 == 0 ? 10.0 : 20.0) + Math.Sin(row);
            table[row, 1] = Plans[row % 3];
            table[row, 2] = row % 2;
        }
        return table;
    }

    private static List<ColumnMetadata> Columns() => new()
    {
        new("amount", ColumnDataType.Continuous),
        new("plan", ColumnDataType.Categorical, new[] { "3", "5", "9" }),
        new("churned", ColumnDataType.Categorical, new[] { "0", "1" }),
    };

    // Small settings by name: a generator has some of them.
    private static TOptions Small<TOptions>(TOptions options, double? learningRate = null) where TOptions : SyntheticDataGeneratorOptions<double>
    {
        void Set(string name, object value) => typeof(TOptions).GetProperty(name)?.SetValue(options, value);
        options.Seed = 7;
        options.Columns = Columns();
        foreach (string name in new[] { "GeneratorDimensions", "DiscriminatorDimensions", "HiddenDimensions", "EncoderDimensions",
            "DecoderDimensions", "MLPDimensions", "DiffusionMLPDimensions", "ClassifierDimensions" }) Set(name, new[] { 8, 8 });
        foreach (string name in new[] { "EmbeddingDimension", "LatentDimension", "HiddenDimension", "FeedForwardDimension",
            "TimestepEmbeddingDimension", "TimeEmbeddingDimension", "BatchSize" }) Set(name, 8);
        foreach (string name in new[] { "NumLayers", "NumHeads", "PacSize", "DiscriminatorSteps", "OdeSolverSteps", "SearchTrials",
            "TrialEpochs", "NumGNNLayers" }) Set(name, 1);
        foreach (string name in new[] { "Epochs", "VAEEpochs", "DiffusionEpochs", "VGMModes", "GenerationSteps", "NumTeachers" }) Set(name, 2);
        foreach (string name in new[] { "NumTimesteps", "MaxTimesteps", "DiffusionSteps", "NumCategoricalDiffusionSteps", "NumSteps",
            "NumBins", "SequenceLength" }) Set(name, 6);
        Set("AllowNonPrivateTraining", true);
        if (learningRate is { } rate)
            foreach (string name in new[] { "LearningRate", "VAELearningRate", "DiffusionLearningRate" }) Set(name, rate);
        return options;
    }

    private static IFullModel<double, Tensor<double>, Tensor<double>> Neural(string name, double? learningRate = null)
    {
        var architecture = new NeuralNetworkArchitecture<double>(
            InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 3, outputSize: 3) { RandomSeed = 7 };
        return name switch
        {
            "AutoDiffTab" => new AutoDiffTabGenerator<double>(architecture, Small(new AutoDiffTabOptions<double>(), learningRate)),
            "CTABGANPlus" => new CTABGANPlusGenerator<double>(architecture, Small(new CTABGANPlusOptions<double>(), learningRate)),
            "CTGAN" => new CTGANGenerator<double>(architecture, Small(new CTGANOptions<double>(), learningRate)),
            "CausalGAN" => new CausalGANGenerator<double>(architecture, Small(new CausalGANOptions<double>(), learningRate)),
            "CopulaGAN" => new CopulaGANGenerator<double>(architecture, Small(new CopulaGANOptions<double>(), learningRate)),
            "DPCTGAN" => new DPCTGANGenerator<double>(architecture, Small(new DPCTGANOptions<double>(), learningRate)),
            "FinDiff" => new FinDiffGenerator<double>(architecture, Small(new FinDiffOptions<double>(), learningRate)),
            "GOGGLE" => new GOGGLEGenerator<double>(architecture, Small(new GOGGLEOptions<double>(), learningRate)),
            "MedGAN" => new MedGANGenerator<double>(architecture, Small(new MedGANOptions<double>(), learningRate)),
            "MisGAN" => new MisGANGenerator<double>(architecture, Small(new MisGANOptions<double>(), learningRate)),
            "OCTGAN" => new OCTGANGenerator<double>(architecture, Small(new OCTGANOptions<double>(), learningRate)),
            "PATEGAN" => new PATEGANGenerator<double>(architecture, Small(new PATEGANOptions<double>(), learningRate)),
            "REaLTabFormer" => new REaLTabFormerGenerator<double>(architecture, Small(new REaLTabFormerOptions<double>(), learningRate)),
            "TVAE" => new TVAEGenerator<double>(architecture, Small(new TVAEOptions<double>(), learningRate)),
            "TabDDPM" => new TabDDPMGenerator<double>(architecture, Small(new TabDDPMOptions<double>(), learningRate)),
            "TabFlow" => new TabFlowGenerator<double>(architecture, Small(new TabFlowOptions<double>(), learningRate)),
            "TabLLMGen" => new TabLLMGenGenerator<double>(architecture, Small(new TabLLMGenOptions<double>(), learningRate)),
            "TabSyn" => new TabSynGenerator<double>(architecture, Small(new TabSynOptions<double>(), learningRate)),
            "TabTransformerGen" => new TabTransformerGenGenerator<double>(architecture, Small(new TabTransformerGenOptions<double>(), learningRate)),
            "TableGAN" => new TableGANGenerator<double>(architecture, Small(new TableGANOptions<double>(), learningRate)),
            "TimeGAN" => new TimeGANGenerator<double>(architecture, Small(new TimeGANOptions<double>(), learningRate)),
            _ => throw new ArgumentOutOfRangeException(nameof(name), name, null),
        };
    }

    private static IFullModel<double, Matrix<double>, Matrix<double>> Classical(string name) => name switch
    {
        "AIM" => new AIMGenerator<double>(Small(new AIMOptions<double>())),
        "BayesianNetworkSynth" => new BayesianNetworkSynthGenerator<double>(Small(new BayesianNetworkSynthOptions<double>())),
        "CopulaSynth" => new CopulaSynthGenerator<double>(Small(new CopulaSynthOptions<double>())),
        "SMOTENC" => new SMOTENCGenerator<double>(Small(new SMOTENCOptions<double>())),
        _ => throw new ArgumentOutOfRangeException(nameof(name), name, null),
    };

    [Theory(Timeout = 240000)]
    [InlineData("AutoDiffTab")]
    [InlineData("CTABGANPlus")]
    [InlineData("CTGAN")]
    [InlineData("CausalGAN")]
    [InlineData("CopulaGAN")]
    [InlineData("DPCTGAN")]
    [InlineData("FinDiff")]
    [InlineData("GOGGLE")]
    [InlineData("MedGAN")]
    [InlineData("MisGAN")]
    [InlineData("OCTGAN")]
    [InlineData("PATEGAN")]
    [InlineData("REaLTabFormer")]
    [InlineData("TVAE")]
    [InlineData("TabDDPM")]
    [InlineData("TabFlow")]
    [InlineData("TabLLMGen")]
    [InlineData("TabSyn")]
    [InlineData("TabTransformerGen")]
    [InlineData("TableGAN")]
    [InlineData("TimeGAN")]
    public async Task A_network_generator_learns_through_the_builder(string name)
    {
        await Task.Yield();
        var table = Tensor<double>.FromMatrix(Table());
        // Fitting sizes the networks to the table, so weights that stand still are the ones to compare with.
        var still = Neural(name, learningRate: 1e-14);
        Build(still, table);
        var trained = Neural(name);
        var result = Build(trained, table);

        Assert.NotEqual(Weights(still), Weights(trained));
        AssertRows(result);
        AssertSameAfterCopies(result, trained, () => Neural(name));
    }

    [Theory(Timeout = 120000)]
    [InlineData("AIM")]
    [InlineData("BayesianNetworkSynth")]
    [InlineData("CopulaSynth")]
    [InlineData("SMOTENC")]
    public async Task A_statistical_generator_learns_through_the_builder(string name)
    {
        await Task.Yield();
        var model = Classical(name);
        var result = Build(model, Table());

        AssertRows(result);
        if (name is "CopulaSynth" or "SMOTENC")
        {
            AssertSameAfterCopies(result, model, () => Classical(name));
            return;
        }

        var clone = model.Clone();
        Assert.Equal(Generated(model), Generated(clone));
        Assert.Throws<NotSupportedException>(() => model.Serialize());
        Assert.Throws<NotSupportedException>(() => result.Serialize());
    }

    [Fact(Timeout = 120000)]
    public async Task Without_column_types_two_values_are_a_category_and_everything_else_a_number()
    {
        await Task.Yield();
        var options = Small(new CopulaSynthOptions<double>());
        options.Columns = null;
        var generator = new CopulaSynthGenerator<double>(options);
        Build(generator, Table());

        Assert.Equal(new[] { ColumnDataType.Continuous, ColumnDataType.Continuous, ColumnDataType.Categorical },
            generator.Columns.Select(column => column.DataType));
        Assert.Equal(new[] { "0", "1" }, generator.Columns[2].Categories);
        Assert.Equal(new[] { 3.0, 9.0 }, new[] { generator.Columns[1].Min, generator.Columns[1].Max });
    }

    // The type a column got can be read after the fit and overruled in the options.
    [Fact(Timeout = 120000)]
    public async Task A_column_of_two_values_can_be_declared_a_number()
    {
        await Task.Yield();
        var options = Small(new CopulaSynthOptions<double>());
        options.Columns = new[]
        {
            new ColumnMetadata("amount", ColumnDataType.Continuous),
            new ColumnMetadata("plan", ColumnDataType.Categorical, new[] { "3", "5", "9" }),
            new ColumnMetadata("churned", ColumnDataType.Continuous),
        };
        var generator = new CopulaSynthGenerator<double>(options);
        Build(generator, Table());

        Assert.Equal(new[] { ColumnDataType.Continuous, ColumnDataType.Categorical, ColumnDataType.Continuous },
            generator.Columns.Select(column => column.DataType));
    }

    // The whole table is fitted: with the usual 70/15/15 split the smallest and largest amount would often be missing.
    [Fact(Timeout = 120000)]
    public async Task No_row_is_held_back()
    {
        await Task.Yield();
        var generator = new CopulaSynthGenerator<double>(Small(new CopulaSynthOptions<double>()));
        Build(generator, Table());

        var amounts = Enumerable.Range(0, Rows).Select(row => Table()[row, 0]).ToList();
        Assert.Equal(amounts.Min(), generator.Columns[0].Min);
        Assert.Equal(amounts.Max(), generator.Columns[0].Max);
        Assert.Equal(amounts.Average(), generator.Columns[0].Mean, 12);
    }

    [Fact(Timeout = 120000)]
    public async Task What_a_generator_cannot_use_is_an_error()
    {
        await Task.Yield();
        var table = Table();
        CopulaSynthGenerator<double> Generator(Action<CopulaSynthOptions<double>>? change = null)
        {
            var options = Small(new CopulaSynthOptions<double>());
            change?.Invoke(options);
            return new CopulaSynthGenerator<double>(options);
        }

        AiModelBuilder<double, Matrix<double>, Matrix<double>> Builder(CopulaSynthGenerator<double> generator)
        {
            var builder = new AiModelBuilder<double, Matrix<double>, Matrix<double>>();
            builder.ConfigureModel(generator);
            return builder;
        }

        var target = Assert.Throws<InvalidOperationException>(() => Builder(Generator()).Build(table, new Matrix<double>(Rows, 1)));
        Assert.Contains("separate target", target.Message, StringComparison.Ordinal);

        var columns = Assert.Throws<ArgumentException>(
            () => Builder(Generator(options => options.Columns = Columns().Take(2).ToList())).Build(table));
        Assert.Contains("column count", columns.Message, StringComparison.Ordinal);

        var setting = Assert.Throws<NotSupportedException>(() =>
        {
            var builder = Builder(Generator());
            builder.ConfigureDataSplitter(new AiDotNet.Preprocessing.DataPreparation.Splitting.Basic.ShuffleSplitter<double>());
            builder.Build(table);
        });
        Assert.Contains("ConfigureDataSplitter", setting.Message, StringComparison.Ordinal);

        var generator = Generator();
        var direct = Assert.Throws<NotSupportedException>(() => generator.Train(table, table));
        Assert.Contains("Build(table)", direct.Message, StringComparison.Ordinal);
        Assert.Throws<NotSupportedException>(() => generator.GetFeatureImportance());

        var result = Builder(generator).Build(table);
        Assert.Throws<NotSupportedException>(() => result.GenerateSamples(1, new Vector<double>(1), new Vector<double>(1)));
    }

    [Fact(Timeout = 120000)]
    public async Task A_network_generator_refuses_a_step_on_an_input_and_a_target_even_after_its_fit()
    {
        await Task.Yield();
        var generator = (TVAEGenerator<double>)Neural("TVAE");
        Build(generator, Tensor<double>.FromMatrix(Table()));

        var error = Assert.Throws<NotSupportedException>(
            () => generator.Train(new Tensor<double>(new[] { 1, 3 }), new Tensor<double>(new[] { 1, 3 })));
        Assert.Contains("Fit", error.Message, StringComparison.Ordinal);
        Assert.Throws<NotSupportedException>(() => generator.GetFeatureImportance());
    }

    // A conditional generator reads a condition as "which categorical column, which of its categories".
    [Fact(Timeout = 120000)]
    public async Task A_condition_must_name_an_existing_category()
    {
        await Task.Yield();
        var result = Build(Neural("CTGAN"), Tensor<double>.FromMatrix(Table()));
        Vector<double> Of(params double[] values) => new(values);

        Assert.Equal(2, result.GenerateSamples(2, Of(0, 1), Of(2, 1)).Rows);
        Assert.Throws<ArgumentException>(() => result.GenerateSamples(2, Of(0, 2), Of(0, 0)));
        Assert.Throws<ArgumentException>(() => result.GenerateSamples(2, Of(0, 1), Of(0, 2)));
        Assert.Throws<ArgumentException>(() => result.GenerateSamples(2, Of(0), Of(0)));
        Assert.Throws<ArgumentException>(() => result.GenerateSamples(2, Of(0, 0)));
    }

    private static AiModelResult<double, TData, TData> Build<TData>(IFullModel<double, TData, TData> model, TData table)
        => new AiModelBuilder<double, TData, TData>().ConfigureModel(model).Build(table);

    private static void AssertRows<TData>(AiModelResult<double, TData, TData> result)
    {
        var rows = result.GenerateSamples(40);
        Assert.Equal((40, 3), (rows.Rows, rows.Columns));
        for (int row = 0; row < rows.Rows; row++)
        {
            Assert.False(double.IsNaN(rows[row, 0]) || double.IsInfinity(rows[row, 0]));
            Assert.Contains(rows[row, 1], Plans);
            Assert.Contains(rows[row, 2], new[] { 0.0, 1.0 });
        }
    }

    // A loaded file and a clone hold the fitted generator, random stream included, so they write the same next rows.
    private static void AssertSameAfterCopies<TData>(AiModelResult<double, TData, TData> result,
        IFullModel<double, TData, TData> model, Func<IFullModel<double, TData, TData>> create)
    {
        var loaded = create();
        loaded.Deserialize(model.Serialize());
        var clone = model.Clone();
        var resultClone = (AiModelResult<double, TData, TData>)result.Clone();
        string file = Path.Combine(Path.GetTempPath(), $"generator_{Guid.NewGuid():N}.aimf");
        AiModelResult<double, TData, TData> loadedResult;
        try
        {
            result.SaveModel(file);
            loadedResult = AiModelResult<double, TData, TData>.LoadModel(file, _ => create());
        }
        finally
        {
            if (File.Exists(file)) File.Delete(file);
        }

        var expected = Generated(model);
        Assert.Equal(expected, Generated(loaded));
        Assert.Equal(expected, Generated(clone));
        Assert.Equal(expected, resultClone.GenerateSamples(12).AsSpan().ToArray());
        Assert.Equal(expected, loadedResult.GenerateSamples(12).AsSpan().ToArray());
        Assert.Equal(new[] { "amount", "plan", "churned" },
            ((ISyntheticTabularGenerator<double>)loaded).Columns.Select(column => column.Name));
    }

    private static double[] Generated<TData>(IFullModel<double, TData, TData> model)
        => ((ISyntheticTabularGenerator<double>)model).Generate(12).AsSpan().ToArray();

    private static double[] Weights(IFullModel<double, Tensor<double>, Tensor<double>> model)
        => ((NeuralNetworkBase<double>)model).CollectTrainableParameters()
            .SelectMany(tensor => tensor.ToVector().ToArray()).Select(value => Math.Round(value, 9)).ToArray();
}
