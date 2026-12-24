using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Text;
using System.Threading.Tasks;
using AiDotNet.Models.Options;
using AiDotNet.Models.Parameters;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TimeSeries;
using AiDotNet.TimeSeries.AnomalyDetection;
using Newtonsoft.Json;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.TimeSeries;

/// <summary>
/// A time series model takes the settings of the file it loads. It used to keep the network its constructor had built, so a
/// file of another size left weights at their random start, without an error for most models.
/// </summary>
public class SavedSizeTests
{
    private const int Length = 90;

    // What was saved, and the instance it is loaded into.
    private static readonly Dictionary<string, (Func<TimeSeriesModelBase<double>> Saved, Func<TimeSeriesModelBase<double>> Other)> Cases = new()
    {
        ["DeepAR"] = (() => DeepAR(), () => new DeepARModel<double>()),
        ["DeepAR likelihood"] = (() => DeepAR(likelihood: "StudentT"), () => DeepAR()),
        ["DeepAR layers"] = (() => DeepAR(layers: 2), () => DeepAR()),
        ["Informer"] = (() => Informer(), () => new InformerModel<double>()),
        ["Informer heads"] = (() => Informer(heads: 4), () => Informer()),
        ["Autoformer"] = (() => Autoformer(), () => new AutoformerModel<double>()),
        ["Autoformer heads"] = (() => Autoformer(heads: 4), () => Autoformer()),
        ["Chronos"] = (() => Chronos(), () => Chronos(width: 16, layers: 2)),
        ["Chronos heads"] = (() => Chronos(heads: 4, keys: 2), () => Chronos()),
        ["NBEATS"] = (() => NBeats(), () => new NBEATSModel<double>()),
        ["NBEATS blocks"] = (() => NBeats(blocks: 2), () => NBeats()),
        ["NHiTS"] = (() => NHiTS(), () => new NHiTSModel<double>()),
        ["NHiTS pooling"] = (() => NHiTS(NHiTSPoolingMode.MaxPool), () => NHiTS(NHiTSPoolingMode.AvgPool)),
        ["TFT"] = (() => Tft(), () => new TemporalFusionTransformer<double>()),
        ["TFT quantiles"] = (() => Tft(0.2, 0.5), () => Tft(0.1, 0.4, 0.5, 0.9)),
        ["TiDE"] = (
            () => new TiDEModel<double>(new TiDEOptions<double> { LookbackWindow = 8, ForecastHorizon = 2, HiddenSize = 8, Epochs = 1, Seed = 3 }),
            () => new TiDEModel<double>()),
        ["DLinear"] = (
            () => new DLinearModel<double>(new DLinearOptions<double> { LookbackWindow = 8, MovingAverageKernel = 5, Epochs = 1, Seed = 3 }),
            () => new DLinearModel<double>()),
        ["NLinear"] = (
            () => new NLinearModel<double>(new NLinearOptions<double> { LookbackWindow = 8, Epochs = 1, Seed = 3 }),
            () => new NLinearModel<double>()),
        ["DeepANT"] = (
            () => new DeepANT<double>(new DeepANTOptions<double> { WindowSize = 12, Filters = 8, HiddenUnits = 6, Epochs = 1, Seed = 3 }),
            () => new DeepANT<double>()),
        ["LSTMVAE"] = (
            () => new LSTMVAE<double>(new LSTMVAEOptions<double> { WindowSize = 10, LatentDim = 4, HiddenSize = 8, Epochs = 1, Seed = 3 }),
            () => new LSTMVAE<double>()),
        ["SARIMA"] = (
            () => new SARIMAModel<double>(new SARIMAOptions<double>
                { P = 2, D = 1, Q = 0, SeasonalP = 1, SeasonalD = 0, SeasonalQ = 0, SeasonalPeriod = 7, AutoDetectSeasonality = false }),
            () => new SARIMAModel<double>()),
        ["StateSpace"] = (
            () => new StateSpaceModel<double>(new StateSpaceModelOptions<double> { StateSize = 2, MaxIterations = 20 }),
            () => new StateSpaceModel<double>()),
        ["NeuralNetworkARIMA"] = (
            () => new NeuralNetworkARIMAModel<double>(new NeuralNetworkARIMAOptions<double> { AROrder = 2, LaggedPredictions = 3, TrainingEpochs = 2, Seed = 3 }),
            () => new NeuralNetworkARIMAModel<double>()),
        ["TBATS"] = (
            () => new TBATSModel<double>(new TBATSModelOptions<double> { SeasonalPeriods = new[] { 7 }, MaxIterations = 50 }),
            () => new TBATSModel<double>()),
        ["GARCH"] = (() => Garch(2), () => Garch(1)),
    };

    public static TheoryData<string> Names()
    {
        var names = new TheoryData<string>();
        foreach (string name in Cases.Keys) names.Add(name);
        return names;
    }

    private static DeepARModel<double> DeepAR(string likelihood = "Gaussian", int layers = 1) => new(new DeepAROptions<double>
        { LookbackWindow = 8, ForecastHorizon = 2, HiddenSize = 8, NumLayers = layers, NumSamples = 10, LikelihoodType = likelihood, Epochs = 1, Seed = 3 });

    private static InformerModel<double> Informer(int heads = 2) => new(new InformerOptions<double>
        { LookbackWindow = 8, LabelLength = 4, ForecastHorizon = 2, EmbeddingDim = 8, FeedForwardDim = 16, NumAttentionHeads = heads, Epochs = 1, Seed = 3 });

    private static AutoformerModel<double> Autoformer(int heads = 2) => new(new AutoformerOptions<double>
        { LookbackWindow = 8, LabelLength = 4, ForecastHorizon = 2, EmbeddingDim = 8, FeedForwardDim = 16, NumAttentionHeads = heads, Epochs = 1, Seed = 3 });

    private static ChronosFoundationModel<double> Chronos(int width = 8, int layers = 1, int heads = 2, int keys = 4) => new(new ChronosOptions<double>
    {
        ContextLength = 16, PredictionLength = 4, MinPast = 8, NumTokens = 32, ModelDim = width, FeedForwardDim = 16,
        KeyValueDim = keys, NumHeads = heads, NumLayers = layers, TrainingSteps = 2, BatchSize = 4, Seed = 3,
    });

    private static NBEATSModel<double> NBeats(int blocks = 1) => new(new NBEATSModelOptions<double>
    {
        NumStacks = 2, NumBlocksPerStack = blocks, LookbackWindow = 8, ForecastHorizon = 2, HiddenLayerSize = 8, NumHiddenLayers = 1, Epochs = 1, Seed = 3
    });

    private static NHiTSModel<double> NHiTS(NHiTSPoolingMode pooling = NHiTSPoolingMode.MaxPool) => new(new NHiTSOptions<double>
    {
        NumStacks = 2, PoolingKernelSizes = new[] { 2, 1 }, PoolingModes = new[] { pooling, pooling }, LookbackWindow = 8, ForecastHorizon = 2,
        HiddenLayerSize = 8, Epochs = 1, Seed = 3
    });

    private static TemporalFusionTransformer<double> Tft(params double[] quantiles) => new(new TemporalFusionTransformerOptions<double>
    {
        LookbackWindow = 8, ForecastHorizon = 2, HiddenSize = 8, NumAttentionHeads = 2, Epochs = 1, Seed = 3,
        QuantileLevels = quantiles.Length == 0 ? new[] { 0.1, 0.5, 0.9 } : quantiles
    });

    private static GARCHModel<double> Garch(int order) => new(new GARCHModelOptions<double>
        { MeanModel = new ARModel<double>(new ARModelOptions<double> { AROrder = order, AutoDetectSeasonality = false }) });

    private static (Matrix<double> X, Vector<double> Y) Data()
    {
        var random = new Random(5);
        var x = new Matrix<double>(Length, 1);
        var y = new Vector<double>(Length);
        for (int t = 0; t < Length; t++)
        {
            x[t, 0] = t;
            y[t] = 20 + (0.1 * t) + (2 * Math.Sin(2 * Math.PI * t / 7)) + random.NextDouble();
        }

        return (x, y);
    }

    private static TimeSeriesModelBase<double> Trained(string name)
    {
        var (x, y) = Data();
        var model = Cases[name].Saved();
        model.Train(x, y);
        return model;
    }

    // The training rows and the seven steps after them.
    private static double[] Answers(TimeSeriesModelBase<double> model)
    {
        var x = new Matrix<double>(Length + 7, 1);
        for (int t = 0; t < x.Rows; t++) x[t, 0] = t;
        return model.Predict(x).ToArray();
    }

    /// <summary>Runs in the new process: loads the file into the other instance and returns its answers.</summary>
    private static string Load(string name, string path)
    {
        var model = Cases[name].Other();
        model.Deserialize(File.ReadAllBytes(path));
        return JsonConvert.SerializeObject(Answers(model));
    }

    [Theory(Timeout = 300000)]
    [MemberData(nameof(Names))]
    public async Task AModelOfAnotherSize_AnswersLikeTheSavedOne(string name)
    {
        await Task.Yield();
        var model = Trained(name);
        string path = Path.GetTempFileName();
        try
        {
            File.WriteAllBytes(path, model.Serialize());
            double[] expected = Answers(model);
            Assert.All(expected, value => Assert.False(double.IsNaN(value) || double.IsInfinity(value)));
            Assert.Equal(expected, JsonConvert.DeserializeObject<double[]>(await InNewProcess(nameof(Load), name, path)));
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Theory(Timeout = 300000)]
    [MemberData(nameof(Names))]
    public async Task ALoadedModel_CanBeSavedAndTrainedAgain(string name)
    {
        await Task.Yield();
        var model = Trained(name);
        var loaded = Cases[name].Other();
        loaded.Deserialize(model.Serialize());
        Assert.Equal(model.GetParameters().ToArray(), loaded.GetParameters().ToArray());

        var again = Cases[name].Other();
        again.Deserialize(loaded.Serialize());
        Assert.Equal(Answers(model), Answers(again));

        var (x, y) = Data();
        loaded.Train(x, y);
        Assert.Equal(Length + 7, Answers(loaded).Length);
    }

    [Theory(Timeout = 300000)]
    [MemberData(nameof(Names))]
    public async Task AFailedLoad_LeavesTheModelAsItWas(string name)
    {
        await Task.Yield();
        var model = Trained(name);
        double[] answers = Answers(model);
        double[] parameters = model.GetParameters().ToArray();
        string settings = Settings(model);

        var (x, y) = Data();
        var other = name is "DeepAR" or "Informer" or "Autoformer" or "Chronos" or "NBEATS" or "NHiTS" or "TFT" or "LSTMVAE" or "DeepANT"
            ? Cases[name].Saved()
            : Cases[name].Other();
        other.Train(x, y);
        // Ends in the middle of the weights, after the settings have been read.
        byte[] broken = WithShorterBody(other.Serialize());

        Assert.ThrowsAny<Exception>(() => model.Deserialize(broken));
        Assert.Equal(settings, Settings(model));
        Assert.Equal(parameters, model.GetParameters().ToArray());
        Assert.Equal(answers, Answers(model));
    }

    [Theory]
    [InlineData("DeepAR")]
    [InlineData("Informer")]
    [InlineData("Autoformer")]
    [InlineData("Chronos")]
    [InlineData("NHiTS")]
    [InlineData("DeepANT")]
    [InlineData("LSTMVAE")]
    [InlineData("NLinear")]
    [InlineData("NBEATS")]
    [InlineData("TFT")]
    [InlineData("TiDE")]
    public void AFileWhoseWeightsDoNotFitItsSettings_IsRefusedAndNamesThem(string name)
    {
        var model = Trained(name);
        string slot = model.ParameterLayout.Slots.First(candidate => candidate.Role == ParameterSlotRole.Trainable && candidate.ParameterCount > 0).StableId;
        byte[] file = model.Serialize();
        byte[] entry = Encoding.UTF8.GetBytes(slot);
        int at = Enumerable.Range(0, file.Length - entry.Length).First(start => entry.Select((value, i) => file[start + i] == value).All(same => same));
        file[at + entry.Length - 1] = (byte)'~';

        var error = Assert.Throws<InvalidOperationException>(() => Cases[name].Saved().Deserialize(file));
        Assert.Contains(slot, error.Message, StringComparison.Ordinal);
        Assert.Contains("etrain", error.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void WhatTheCallerSupplied_IsKept()
    {
        var saved = Trained("NLinear");
        var options = new NLinearOptions<double> { LookbackWindow = 20 };
        var optimizer = new AdamOptimizer<double, Matrix<double>, Vector<double>>(null);
        var model = new NLinearModel<double>(options, optimizer);
        int calls = 0;
        model.TrainingEpochCallback = _ => { calls++; return true; };
        var callback = model.TrainingEpochCallback;

        model.Deserialize(saved.Serialize());

        Assert.Same(options, model.GetOptions());
        Assert.Equal(8, options.LookbackWindow);
        Assert.Same(callback, model.TrainingEpochCallback);
        Assert.Same(optimizer, typeof(NLinearModel<double>).GetField("_optimizer", BindingFlags.Instance | BindingFlags.NonPublic)?.GetValue(model));
        Assert.Equal(Answers(saved), Answers(model));
    }

    [Fact]
    public void ACopyOfAGarchModel_DoesNotShareItsMeanModel()
    {
        var mean = new ARModel<double>(new ARModelOptions<double> { AROrder = 2, AutoDetectSeasonality = false });
        var model = new GARCHModel<double>(new GARCHModelOptions<double> { MeanModel = mean });
        var (x, y) = Data();
        model.Train(x, y);
        double[] answers = Answers(model);

        var copy = model.Clone();
        for (int i = 0; i < y.Length; i++) y[i] = 5 - y[i];
        copy.Train(x, y);
        Assert.Equal(answers, Answers(model));
    }

    private static string Settings(TimeSeriesModelBase<double> model)
        => string.Join(";", model.GetOptions().GetType().GetProperties()
            .Where(property => property.GetIndexParameters().Length == 0 && (property.PropertyType.IsValueType || property.PropertyType == typeof(string)))
            .OrderBy(property => property.Name, StringComparer.Ordinal)
            .Select(property => $"{property.Name}={property.GetValue(model.GetOptions())}"));

    /// <summary>The file with the first 60 bytes of its body only; the state behind the body, which holds the settings, is complete.</summary>
    private static byte[] WithShorterBody(byte[] file)
    {
        // The last eight bytes are the trailer: the length of the state block and the marker.
        int blockLength = BitConverter.ToInt32(file, file.Length - (2 * sizeof(int)));
        int body = file.Length - (2 * sizeof(int)) - blockLength;
        Assert.InRange(body, 61, file.Length);
        return file.Take(60).Concat(file.Skip(body)).ToArray();
    }

    /// <summary>Calls a method of this class in a new process. .NET Framework has no worker and calls it here.</summary>
    private static async Task<string> InNewProcess(string method, params string[] arguments)
    {
#if NET10_0_OR_GREATER
        var output = new DirectoryInfo(AppContext.BaseDirectory.TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar));
        string worker = Path.Combine(output.Parent?.Parent?.Parent?.Parent?.FullName ?? string.Empty, "AiDotNet.ParameterSweepWorker",
            "bin", output.Parent?.Name ?? "Release", "net10.0", "AiDotNet.ParameterSweepWorker.dll");
        Assert.True(File.Exists(worker), $"Build the worker first: {worker}");
        var start = new ProcessStartInfo("dotnet")
        {
            UseShellExecute = false, RedirectStandardOutput = true, RedirectStandardError = true, CreateNoWindow = true
        };
        var type = typeof(SavedSizeTests);
        foreach (string argument in new[] { worker, "call", type.Assembly.Location, type.FullName ?? type.Name, method }.Concat(arguments))
            start.ArgumentList.Add(argument);
        using var process = Process.Start(start) ?? throw new InvalidOperationException("Could not start the worker.");
        var text = process.StandardOutput.ReadToEndAsync();
        var errors = process.StandardError.ReadToEndAsync();
        await process.WaitForExitAsync();
        Assert.True(process.ExitCode == 0, await errors);
        return (await text).Split(new[] { '\r', '\n' }, StringSplitOptions.RemoveEmptyEntries).Last();
#else
        await Task.Yield();
        return (string)(typeof(SavedSizeTests).GetMethod(method, BindingFlags.Static | BindingFlags.NonPublic)
            ?.Invoke(null, arguments.ToArray<object>()) ?? string.Empty);
#endif
    }
}
