using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TimeSeries;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.TimeSeries;

/// <summary>
/// The deep time-series models honour <c>Options.Seed</c>. They used hard-coded seeds and ignored it, so runs with
/// different seeds were the same run and seed-to-seed variance could not be measured.
/// </summary>
public class TimeSeriesSeedTests
{
    public static TheoryData<string> Models => new()
    {
        "DeepAR", "NBEATS", "NHiTS", "TFT", "Informer", "Autoformer", "TiDE",
    };

    private static Vector<double> InitialParameters(string model, int? seed) => Create(model, seed).GetParameters();

    private static TimeSeriesModelBase<double> Create(string model, int? seed) => model switch
    {
        "DeepAR" => new DeepARModel<double>(new DeepAROptions<double>
            { LookbackWindow = 8, ForecastHorizon = 2, HiddenSize = 8, NumLayers = 1, Seed = seed }),
        "NBEATS" => new NBEATSModel<double>(new NBEATSModelOptions<double>
            { NumStacks = 2, NumBlocksPerStack = 1, LookbackWindow = 8, ForecastHorizon = 2, HiddenLayerSize = 8, NumHiddenLayers = 1, Seed = seed }),
        "NHiTS" => new NHiTSModel<double>(new NHiTSOptions<double>
            { LookbackWindow = 8, ForecastHorizon = 2, HiddenLayerSize = 8, Seed = seed }),
        "TFT" => new TemporalFusionTransformer<double>(new TemporalFusionTransformerOptions<double>
            { LookbackWindow = 8, ForecastHorizon = 2, HiddenSize = 8, NumAttentionHeads = 2, Seed = seed }),
        "Informer" => new InformerModel<double>(new InformerOptions<double>
            { LookbackWindow = 8, LabelLength = 4, ForecastHorizon = 2, EmbeddingDim = 8, FeedForwardDim = 16, NumAttentionHeads = 2, Seed = seed }),
        "Autoformer" => new AutoformerModel<double>(new AutoformerOptions<double>
            { LookbackWindow = 8, LabelLength = 4, ForecastHorizon = 2, EmbeddingDim = 8, NumAttentionHeads = 2, Seed = seed }),
        "TiDE" => new TiDEModel<double>(new TiDEOptions<double>
            { LookbackWindow = 8, ForecastHorizon = 2, HiddenSize = 8, Seed = seed }),
        _ => throw new ArgumentOutOfRangeException(nameof(model)),
    };

    private static bool Same(Vector<double> a, Vector<double> b)
    {
        if (a.Length != b.Length) return false;
        for (int i = 0; i < a.Length; i++)
        {
            if (a[i] != b[i]) return false;
        }

        return true;
    }

    [Theory]
    [MemberData(nameof(Models))]
    public void SameSeed_GivesIdenticalInitialWeights(string model)
    {
        var a = InitialParameters(model, 7);
        Assert.True(a.Length > 0, $"{model} exposed no parameters");
        Assert.True(Same(a, InitialParameters(model, 7)), $"{model} is not reproducible under one seed");
    }

    [Theory]
    [MemberData(nameof(Models))]
    public void DifferentSeeds_GiveDifferentInitialWeights(string model)
    {
        Assert.False(Same(InitialParameters(model, 1), InitialParameters(model, 2)), $"{model} ignores Options.Seed");
    }

    [Theory]
    [MemberData(nameof(Models))]
    public void UnseededInitialization_ReplaysWithTheRecordedSeed(string model)
    {
        var first = Create(model, null);
        var initial = first.GetParameters();
        Assert.NotNull(first.UsedSeed);
        Assert.True(Same(initial, InitialParameters(model, first.UsedSeed)), $"{model} cannot replay its own seed");
    }

    /// <summary>DLinear and NLinear start from the 1/L averaging weights by design; the seed drives their training
    /// shuffle, so it shows up in the TRAINED weights.</summary>
    [Theory]
    [InlineData("DLinear")]
    [InlineData("NLinear")]
    public void LinearModels_SeedChangesTheTrainedWeights(string model)
    {
        Vector<double> Trained(int seed)
        {
            const int n = 80;
            var x = new Matrix<double>(n, 1);
            var y = new Vector<double>(n);
            for (int i = 0; i < n; i++)
            {
                x[i, 0] = i;
                y[i] = Math.Sin(i * 0.3) + 0.01 * i;
            }

            var m = model == "DLinear"
                ? (TimeSeriesModelBase<double>)new DLinearModel<double>(new DLinearOptions<double>
                    { LookbackWindow = 8, ForecastHorizon = 2, Epochs = 2, BatchSize = 4, Seed = seed })
                : new NLinearModel<double>(new NLinearOptions<double>
                    { LookbackWindow = 8, ForecastHorizon = 2, Epochs = 2, BatchSize = 4, Seed = seed });
            m.Train(x, y);
            return m.GetParameters();
        }

        Assert.True(Same(Trained(3), Trained(3)), $"{model} training is not reproducible under one seed");
        Assert.False(Same(Trained(3), Trained(4)), $"{model} training ignores Options.Seed");
    }

    [Fact]
    public void NBeatsBlocks_DoNotShareInitialWeights()
    {
        // Two stacks of one generic block each: the two blocks have the same shape. With one shared seed their
        // initial weights were identical.
        var p = InitialParameters("NBEATS", seed: null);
        Assert.Equal(0, p.Length % 2);
        var half = p.Length / 2;
        var differs = false;
        for (int i = 0; i < half && !differs; i++)
        {
            differs = p[i] != p[half + i];
        }

        Assert.True(differs, "every N-BEATS block started from the same weights");
    }
    [Fact]
    public void CopiedOptions_KeepTheSeed()
    {
        // CreateInstance clones a model's options through these copy constructors. They copied their own fields
        // but not the inherited Seed, so a clone of a seeded DeepANT initialised from SeedOr(42) instead.
        Assert.Equal(7, new AiDotNet.TimeSeries.AnomalyDetection.DeepANTOptions<double>(
            new AiDotNet.TimeSeries.AnomalyDetection.DeepANTOptions<double> { Seed = 7 }).Seed);
        Assert.Equal(7, new AiDotNet.TimeSeries.AnomalyDetection.LSTMVAEOptions<double>(
            new AiDotNet.TimeSeries.AnomalyDetection.LSTMVAEOptions<double> { Seed = 7 }).Seed);
        Assert.Equal(7, new ChronosOptions<double>(new ChronosOptions<double> { Seed = 7 }).Seed);
    }
}