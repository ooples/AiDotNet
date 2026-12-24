using System;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Models.Options;
using AiDotNet.Models.Parameters;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TimeSeries;
using AiDotNet.TimeSeries.AnomalyDetection;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.TimeSeries;

/// <summary>
/// A time-series model's parameter vector holds the coefficients its forecasts read. The training series, residuals and
/// smoothed states it also needs are saved as named state, and whatever depends on the coefficients is recomputed when
/// they are replaced.
/// </summary>
public class FittedStateParameterTests
{
    private const int Length = 64;
    private const int Horizon = 5;

    public static TheoryData<string> Models => new()
    {
        "AR", "ARMA", "MA", "ARIMAX", "DynamicRegression", "GARCH", "Intervention", "NeuralNetworkARIMA", "STL", "StateSpace",
        "TBATS", "TransferFunction", "UnobservedComponents", "BSTS", "Spectral", "DeepANT", "Autoformer", "Chronos", "DeepAR",
        "Informer", "NBEATS", "NHiTS", "TFT", "TiDE",
    };

    private static TimeSeriesModelBase<double> Create(string model) => model switch
    {
        "AR" => new ARModel<double>(new ARModelOptions<double> { AROrder = 2, AutoDetectSeasonality = false }),
        "ARMA" => new ARMAModel<double>(new ARMAOptions<double>()),
        "MA" => new MAModel<double>(new MAModelOptions<double>()),
        "ARIMAX" => new ARIMAXModel<double>(new ARIMAXModelOptions<double>
            { DifferenceOrder = 1, Trend = AiDotNet.Enums.AutoRegressiveTrend.ConstantAndLinear }),
        "DynamicRegression" => new DynamicRegressionWithARIMAErrors<double>(
            new DynamicRegressionWithARIMAErrorsOptions<double> { DifferenceOrder = 1 }),
        // The default mean model, ARIMA, still keeps its training series among its own parameters.
        "GARCH" => new GARCHModel<double>(new GARCHModelOptions<double>
            { MeanModel = new ARModel<double>(new ARModelOptions<double> { AROrder = 2, AutoDetectSeasonality = false }) }),
        "Intervention" => new InterventionAnalysisModel<double>(),
        "NeuralNetworkARIMA" => new NeuralNetworkARIMAModel<double>(new NeuralNetworkARIMAOptions<double> { TrainingEpochs = 2 }),
        "STL" => new STLDecomposition<double>(new STLDecompositionOptions<double> { SeasonalPeriod = 7 }),
        "StateSpace" => new StateSpaceModel<double>(new StateSpaceModelOptions<double> { MaxIterations = 20 }),
        "TBATS" => new TBATSModel<double>(new TBATSModelOptions<double> { SeasonalPeriods = new[] { 7.0 }, ARMAOrder = 1, MaxIterations = 50 }),
        "TransferFunction" => new TransferFunctionModel<double>(),
        "UnobservedComponents" => new UnobservedComponentsModel<double, Matrix<double>, Vector<double>>(
            new UnobservedComponentsOptions<double, Matrix<double>, Vector<double>> { SeasonalPeriod = 7 }),
        "BSTS" => new BayesianStructuralTimeSeriesModel<double>(
            new BayesianStructuralTimeSeriesOptions<double> { SeasonalPeriods = { 7 }, MaxIterations = 20 }),
        "Spectral" => new SpectralAnalysisModel<double>(),
        "DeepANT" => new DeepANT<double>(new DeepANTOptions<double> { WindowSize = 12, Epochs = 1 }),
        "Autoformer" => new AutoformerModel<double>(new AutoformerOptions<double>
            { LookbackWindow = 8, LabelLength = 4, ForecastHorizon = 2, EmbeddingDim = 8, FeedForwardDim = 16, NumAttentionHeads = 2, Epochs = 1 }),
        "Chronos" => new ChronosFoundationModel<double>(new ChronosOptions<double>
        {
            T5 = new AiDotNet.Models.Options.ChronosT5Settings
            {
                ContextLength = 16, PredictionLength = 4, MinPast = 8, NumTokens = 32, ModelDim = 8, FeedForwardDim = 16,
                KeyValueDim = 4, NumHeads = 2, NumLayers = 1, TrainingSteps = 2, BatchSize = 4,
            },
        }),
        "DeepAR" => new DeepARModel<double>(new DeepAROptions<double>
            { LookbackWindow = 8, ForecastHorizon = 2, HiddenSize = 8, NumLayers = 1, NumSamples = 10, Epochs = 1 }),
        "Informer" => new InformerModel<double>(new InformerOptions<double>
            { LookbackWindow = 8, LabelLength = 4, ForecastHorizon = 2, EmbeddingDim = 8, FeedForwardDim = 16, NumAttentionHeads = 2, Epochs = 1 }),
        "NBEATS" => new NBEATSModel<double>(new NBEATSModelOptions<double>
            { NumStacks = 2, LookbackWindow = 8, ForecastHorizon = 2, HiddenLayerSize = 8, NumHiddenLayers = 1, Epochs = 1 }),
        "NHiTS" => new NHiTSModel<double>(new NHiTSOptions<double>
            { LookbackWindow = 8, ForecastHorizon = 2, HiddenLayerSize = 8, Epochs = 1 }),
        "TFT" => new TemporalFusionTransformer<double>(new TemporalFusionTransformerOptions<double>
            { LookbackWindow = 8, ForecastHorizon = 2, HiddenSize = 8, NumAttentionHeads = 2, Epochs = 1 }),
        "TiDE" => new TiDEModel<double>(new TiDEOptions<double> { LookbackWindow = 8, ForecastHorizon = 2, HiddenSize = 8, Epochs = 1 }),
        _ => throw new ArgumentOutOfRangeException(nameof(model)),
    };

    private static bool TakesRegressors(string model) => model is "ARIMAX" or "DynamicRegression";

    private static Matrix<double> Column(int first, int count, Func<int, double> value)
    {
        var column = new Matrix<double>(count, 1);
        for (int i = 0; i < count; i++) column[i, 0] = value(first + i);
        return column;
    }

    private static double Regressor(int t) => Math.Cos(1.3 * t) + (0.02 * t);

    // A level, a slope, a weekly cycle, the regressor and autocorrelated noise.
    private static Vector<double> Series(int count)
    {
        var random = new Random(5);
        var values = new Vector<double>(count);
        double noise = 0.0;
        for (int t = 0; t < count; t++)
        {
            noise = (0.6 * noise) + random.NextDouble() - 0.5;
            values[t] = 20.0 + (0.1 * t) + (2.0 * Math.Sin(2.0 * Math.PI * t / 7.0)) + (1.5 * Regressor(t)) + noise;
        }

        return values;
    }

    private static TimeSeriesModelBase<double> Trained(string name, int count = Length)
    {
        var model = Create(name);
        model.Train(Column(0, count, TakesRegressors(name) ? Regressor : t => t), Series(count));
        return model;
    }

    private static double[] Forecast(string name, TimeSeriesModelBase<double> model)
    {
        // Dynamic regression counts its rows from the start of training; ARIMAX's rows are the periods after it.
        int first = name == "DynamicRegression" ? 0 : Length;
        return model.Predict(Column(first, Length + Horizon - first, TakesRegressors(name) ? Regressor : t => t)).ToArray();
    }

    private static ParameterSlotDescriptor Slot(TimeSeriesModelBase<double> model, string field) =>
        model.ParameterLayout.Slots.Single(slot => slot.StableId.EndsWith(field, StringComparison.Ordinal));

    private static void Change(TimeSeriesModelBase<double> model, string field, Func<double, double> change)
    {
        var slot = Slot(model, field);
        int offset = (int)(slot.Offset ?? throw new InvalidOperationException($"{field} has no place in the vector."));
        int count = (int)(slot.ParameterCount ?? 0);
        Assert.True(count > 0, $"{field} is empty");
        var parameters = model.GetParameters();
        for (int i = offset; i < offset + count; i++) parameters[i] = change(parameters[i]);
        model.SetParameters(parameters);
    }

    [Theory(Timeout = 120000)]
    [MemberData(nameof(Models))]
    public async Task ParameterVector_HoldsNoFittedStatistics(string name)
    {
        await Task.Yield();
        var model = Trained(name);
        Assert.NotEmpty(model.GetParameters().ToArray());
        Assert.DoesNotContain(model.ParameterLayout.Slots, slot => slot.Role == ParameterSlotRole.Buffer);

        // The periodogram is the spectral model's estimate itself and has one value per frequency of the series.
        if (name != "Spectral")
        {
            Assert.Equal(model.GetParameters().Length, Trained(name, Length + 14).GetParameters().Length);
        }
    }

    [Theory(Timeout = 120000)]
    [MemberData(nameof(Models))]
    public async Task ReplacingParametersAndSaving_KeepForecastsConsistent(string name)
    {
        await Task.Yield();
        var model = Trained(name);
        var fitted = model.GetParameters();
        double[] expected = Forecast(name, model);

        var loaded = Create(name);
        loaded.Deserialize(model.Serialize());
        Assert.Equal(expected, Forecast(name, loaded));
        Assert.Equal(fitted.ToArray(), loaded.GetParameters().ToArray());

        var changed = new Vector<double>(fitted.Select(value => value * 0.9).ToArray());
        loaded.SetParameters(changed);
        double[] moved = Forecast(name, loaded);
        var reloaded = Create(name);
        reloaded.Deserialize(loaded.Serialize());
        Assert.Equal(moved, Forecast(name, reloaded));

        // Nothing of the replaced parameters is left behind.
        reloaded.SetParameters(fitted);
        Assert.Equal(expected, Forecast(name, reloaded));
    }

    /// <summary>
    /// Rewrites a checkpoint as versions before parameter names wrote it: no version marker, no layout, and the fitted
    /// statistics among the parameter values.
    /// </summary>
    private static byte[] BeforeParameterNames(byte[] checkpoint, int statistics)
    {
        using var source = new MemoryStream(checkpoint);
        using var reader = new BinaryReader(source);
        using var target = new MemoryStream();
        using var writer = new BinaryWriter(target);
        reader.ReadInt32(); // marker
        Assert.Equal(2, reader.ReadInt32());
        writer.Write(reader.ReadBytes((3 * sizeof(int)) + 2)); // lag order, trend, seasonal period, correction, model type
        writer.Write(reader.ReadBoolean()); // trained
        Assert.True(reader.ReadBoolean()); // has parameters
        int count = reader.ReadInt32();
        writer.Write(count + statistics);
        for (int i = 0; i < statistics; i++) writer.Write(100.0 + i);
        writer.Write(reader.ReadBytes(count * sizeof(double)));

        int slots = reader.ReadInt32();
        for (int i = 0; i < slots; i++)
        {
            reader.ReadString();
            reader.ReadBytes(sizeof(int) + (2 * sizeof(long)));
            int rank = reader.ReadInt32();
            if (rank > 0) reader.ReadBytes(rank * sizeof(int));
        }

        writer.Write(reader.ReadBytes((int)(source.Length - source.Position)));
        writer.Flush();
        return target.ToArray();
    }

    [Theory(Timeout = 120000)]
    [MemberData(nameof(Models))]
    public async Task CheckpointWithUnnamedStatistics_IsRefusedNamingTheModelAndTheReason(string name)
    {
        await Task.Yield();
        byte[] checkpoint = BeforeParameterNames(Trained(name).Serialize(), statistics: Length);

        var loaded = Create(name);
        var error = Assert.Throws<InvalidOperationException>(() => loaded.Deserialize(checkpoint));
        Assert.Contains(loaded.GetType().Name, error.Message, StringComparison.Ordinal);
        Assert.Contains("unnamed parameter values", error.Message, StringComparison.Ordinal);
        Assert.Contains("Retrain the model", error.Message, StringComparison.Ordinal);
    }

    [Fact(Timeout = 120000)]
    public async Task DynamicRegression_ReplacedSlope_ForecastsFromItsOwnResiduals()
    {
        await Task.Yield();
        var model = (DynamicRegressionWithARIMAErrors<double>)Trained("DynamicRegression");
        Change(model, "_regressionCoefficients", slope => slope + 1.0);

        // Given the training data as history, the model computes the residuals of its current slopes from scratch.
        var future = Column(Length, Horizon, Regressor);
        double[] expected = model.Forecast(Series(Length), Column(0, Length, Regressor), future).ToArray();
        double[] actual = model.ForecastWithExogenous(future).ToArray();
        for (int h = 0; h < Horizon; h++) Assert.Equal(expected[h], actual[h], 10);
    }

    [Fact(Timeout = 120000)]
    public async Task Arimax_ReplacedCoefficients_ForecastFromTheirOwnErrors()
    {
        await Task.Yield();
        var model = new ARIMAXModel<double>(new ARIMAXModelOptions<double>
            { AROrder = 1, MAOrder = 0, Trend = AiDotNet.Enums.AutoRegressiveTrend.ConstantAndLinear });
        var y = Series(Length);
        model.Train(Column(0, Length, Regressor), y);
        Change(model, "_exogenousCoefficients", slope => slope + 1.0);
        Change(model, "_trendSlope", slope => slope + 0.05);

        double At(string field) => model.GetParameters()[(int)(Slot(model, field).Offset ?? -1)];
        double Mean(int t) => At("_intercept") + (At("_trendSlope") * (t + 1)) + (At("_exogenousCoefficients") * Regressor(t));

        // One step ahead an AR(1) error is the coefficient times the last error.
        double expected = Mean(Length) + (At("_arCoefficients") * (y[Length - 1] - Mean(Length - 1)));
        Assert.Equal(expected, model.Predict(Column(Length, 1, Regressor))[0], 9);
    }

    [Fact(Timeout = 120000)]
    public async Task StateSpace_ReplacedMatrices_ForecastFromTheirOwnStates()
    {
        await Task.Yield();
        var model = Trained("StateSpace");
        Change(model, "_transitionMatrix", value => value * 0.8);
        Change(model, "_observationNoise", value => value * 3.0);

        double[] expected = model.Forecast(Series(Length), Horizon).ToArray();
        double[] actual = Forecast("StateSpace", model);
        for (int h = 0; h < Horizon; h++) Assert.Equal(expected[h], actual[h], 8);
    }

    [Fact(Timeout = 120000)]
    public async Task UnobservedComponents_ReplacedVariances_ChangeTheFittedSignal()
    {
        await Task.Yield();
        var model = Trained("UnobservedComponents");
        var training = Column(0, Length, t => t);
        double[] before = model.Predict(training).ToArray();
        var parameters = model.GetParameters();
        parameters[1] = (parameters[1] * 100.0) + 1.0;
        model.SetParameters(parameters);

        // With a larger level variance the signal follows the series more closely; it used to stay the one of the old
        // variances. The irregular variance would not show it: beside a level that never moves it changes nothing.
        Assert.Contains(model.Predict(training).ToArray().Zip(before, (a, b) => Math.Abs(a - b)), gap => gap > 1e-3);
    }

    [Theory(Timeout = 120000)]
    [InlineData("TBATS", "_arCoefficients")]
    [InlineData("STL", "_adjustedAr")]
    [InlineData("BSTS", "_variances")]
    public async Task CoefficientsForecastsRead_AreParameters(string name, string field)
    {
        await Task.Yield();
        var model = Trained(name);
        double[] before = Forecast(name, model);
        Change(model, field, value => (value * 0.5) + 0.1);
        Assert.NotEqual(before, Forecast(name, model));
    }

    [Theory]
    [InlineData(ParameterSlotRole.Buffer, true)]
    [InlineData(ParameterSlotRole.Trainable, false)]
    public void StrictRestore_AcceptsOnlyABufferThatLeftTheVector(ParameterSlotRole role, bool accepted)
    {
        double[] weight = Array.Empty<double>();
        var registry = new ParameterComponentRegistry<double>();
        registry.Register("weight", new VariableLengthParameterSource<double>(
            () => weight.Length, () => new Vector<double>(weight), values => weight = values.ToArray()));
        var layout = new ParameterLayoutSnapshot(new[]
        {
            new ParameterSlotDescriptor("gone", role, ParameterReadiness.Materialized, parameterCount: 2, offset: 0, shape: new[] { 2 }),
            new ParameterSlotDescriptor(
                "weight", ParameterSlotRole.Trainable, ParameterReadiness.Materialized, parameterCount: 1, offset: 2, shape: new[] { 1 }),
        });
        void Restore() => registry.SetMatchingParameters(new Vector<double>(new[] { 8d, 9d, 3d }), layout, requireEverySlot: true);

        if (!accepted)
        {
            Assert.Throws<InvalidDataException>(Restore);
            return;
        }

        Restore();
        Assert.Equal(new[] { 3d }, weight);
    }
}
