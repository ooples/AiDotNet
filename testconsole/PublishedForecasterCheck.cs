using System.Diagnostics;
using System.Text.Json;
using AiDotNet.Enums;
using AiDotNet.Finance.Forecasting.Foundation;
using AiDotNet.ModelLoading;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNetTestConsole;

/// <summary>
/// Loads the released Sundial, Kronos and Timer checkpoints and compares their forecasts with the authors' code
/// (tools/reference-data/published_forecasters_reference.py, which also names the checkpoints and the folder layout).
/// </summary>
/// <remarks>
/// Usage: published-forecasters {weights directory} {published_forecasters.json}. A missing file or a difference above the
/// limit ends the run with exit code 1. It also times a long Kronos forecast at several context strides.
/// </remarks>
internal static class PublishedForecasterCheck
{
    // Both sides compute in float64; the reference stores the full values.
    private const double RelativeLimit = 1e-6;

    public static void Run()
    {
        var args = Environment.GetCommandLineArgs();
        int at = Array.IndexOf(args, "published-forecasters");
        if (at < 0 || args.Length < at + 3)
        {
            Console.Error.WriteLine("Usage: published-forecasters <weights directory> <published_forecasters.json>");
            Environment.ExitCode = 1;
            return;
        }

        string weights = args[at + 1];
        using var reference = JsonDocument.Parse(File.ReadAllText(args[at + 2]));
        bool matches = CheckSundial(Path.Combine(weights, "sundial"), Values(reference.RootElement.GetProperty("sundial")));
        var timer = reference.RootElement.GetProperty("timer");
        matches &= CheckTimer(Path.Combine(weights, "timer"), wholeContext: false, Values(timer[0]));
        matches &= CheckTimer(Path.Combine(weights, "timer"), wholeContext: true, Values(timer[1]));
        foreach (var item in reference.RootElement.GetProperty("kronos").EnumerateArray())
            matches &= CheckKronos(weights, item);
        TimeStrides(weights);
        Console.WriteLine(matches ? "All forecasts match the released code." : "A forecast differs from the released code.");
        if (!matches) Environment.ExitCode = 1;
    }

    private static double[] Values(JsonElement array) => array.EnumerateArray().Select(value => value.GetDouble()).ToArray();

    private static NeuralNetworkArchitecture<double> Architecture(int inputs, int outputs) =>
        new(InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: inputs, outputSize: outputs);

    private static TorchCheckpointFile Open(string directory) =>
        TorchCheckpointFile.Open(Path.Combine(directory, "model.safetensors"), strictAxes: true);

    private static bool CheckSundial(string directory, double[] expected)
    {
        var model = new Sundial<double>(Architecture(2880, 96), new SundialOptions<double> { NumSamples = 4 });
        using (var file = Open(directory))
        {
            model.LoadPublishedWeights(file);
            file.RequireAllUsed("Sundial", PublishedDecoderWeights.IsBuffer);
        }

        var series = Series();
        var noise = new Tensor<double>(new[] { 4, 720 });
        for (int s = 0; s < 4; s++)
        for (int i = 0; i < 720; i++)
            noise[s, i] = Math.Sqrt(2.0) * Math.Sin(1.0 + 12.9898 * s + 78.233 * i);
        model.SetTrainingMode(false);
        var clock = Stopwatch.StartNew();
        var forecast = model.Sample(series, 96, null, () => noise).ToArray();
        return Report("Sundial base", expected, forecast, clock.Elapsed);
    }

    private static Tensor<double> Series()
    {
        var series = new Tensor<double>(new[] { 2880 });
        for (int t = 0; t < 2880; t++) series[t] = 20.0 + 3.0 * Math.Sin(0.13 * t) + 1.5 * Math.Cos(0.031 * t) + 0.002 * t;
        return series;
    }

    private static bool CheckTimer(string directory, bool wholeContext, double[] expected)
    {
        var model = new Timer<double>(Architecture(2880, 288), new TimerOptions<double>
        {
            ForecastHorizon = 288, RenormalizeWholeContext = wholeContext,
        });
        using (var file = Open(directory))
        {
            model.LoadPublishedWeights(file);
            file.RequireAllUsed("Timer", PublishedDecoderWeights.IsBuffer);
        }

        var clock = Stopwatch.StartNew();
        var forecast = model.Forecast(Series()).ToArray();
        return Report($"Timer base, whole context normalized: {wholeContext}", expected, forecast, clock.Elapsed);
    }

    private static bool CheckKronos(string weights, JsonElement item)
    {
        string name = item.GetProperty("forecaster").GetString() ?? throw new InvalidDataException("The reference names no forecaster.");
        string tokenizer = item.GetProperty("tokenizer").GetString() ?? throw new InvalidDataException("The reference names no tokenizer.");
        int history = item.GetProperty("history").GetInt32(), horizon = item.GetProperty("horizon").GetInt32();
        var model = LoadKronos(weights, name, tokenizer, item.GetProperty("context").GetInt32(), horizon, stride: 1);
        var clock = Stopwatch.StartNew();
        var forecast = model.Forecast(Dated(history, horizon)).ToArray();
        return Report($"{name}, {history} candles, {horizon} ahead", Values(item.GetProperty("forecast")), forecast, clock.Elapsed);
    }

    private static Kronos<double> LoadKronos(string weights, string name, string tokenizer, int context, int horizon, int stride)
    {
        var model = new Kronos<double>(Architecture(context * 6, horizon * 6), new KronosOptions<double>
        {
            ModelSize = name == "kronos-mini" ? FoundationModelSize.Mini : FoundationModelSize.Base,
            ContextLength = context, ForecastHorizon = horizon, ContextStride = stride,
            NumSamples = 1, Temperature = 1.0, TopK = 1, TopP = 1.0,
        });
        using var codes = Open(Path.Combine(weights, tokenizer));
        using var forecaster = Open(Path.Combine(weights, name));
        model.LoadPublishedWeights(codes, forecaster);
        codes.RequireAllUsed(tokenizer, PublishedDecoderWeights.IsBuffer);
        forecaster.RequireAllUsed(name, PublishedDecoderWeights.IsBuffer);
        return model;
    }

    // Candles of 5 minutes with their calendar; the rows to forecast hold the calendar only.
    private static Tensor<double> Dated(int history, int horizon)
    {
        var input = new Tensor<double>(new[] { history + horizon, 11 });
        for (int t = 0; t < history + horizon; t++)
        {
            double opened = 100.0 + 4.0 * Math.Sin(0.05 * t) + 0.8 * Math.Sin(0.7 * t);
            double closed = 100.0 + 4.0 * Math.Sin(0.05 * (t + 1)) + 0.8 * Math.Sin(0.7 * (t + 1));
            double volume = 1000.0 + 300.0 * Math.Cos(0.11 * t);
            int day = 5 * t / 1440;
            var row = new[]
            {
                opened, Math.Max(opened, closed) + 0.3, Math.Min(opened, closed) - 0.3, closed, volume, volume * 0.5 * (opened + closed),
                5 * t % 60, 5 * t / 60 % 24, day % 7, 1 + day % 28, 6,
            };
            for (int column = t < history ? 0 : 6; column < 11; column++) input[t, column] = row[column];
        }

        return input;
    }

    // A full context of 512 candles and 64 ahead: at a stride of 1 every step reads the whole context again.
    private static void TimeStrides(string weights)
    {
        foreach (int stride in new[] { 1, 16, 64 })
        {
            var model = LoadKronos(weights, "kronos-base", "kronos-tokenizer-base", 512, 64, stride);
            var input = Dated(512, 64);
            model.Forecast(input);
            var clock = Stopwatch.StartNew();
            model.Forecast(input);
            Console.WriteLine($"kronos-base, 512 candles, 64 ahead, ContextStride {stride}: {clock.Elapsed.TotalSeconds:F2} s");
        }
    }

    private static bool Report(string what, double[] expected, double[] actual, TimeSpan elapsed)
    {
        if (expected.Length != actual.Length)
        {
            Console.WriteLine($"{what}: {actual.Length} values, the released code gives {expected.Length}");
            return false;
        }

        double worst = expected.Zip(actual, (e, a) => Math.Abs(e - a) / Math.Max(1.0, Math.Abs(e))).Max();
        // A NaN fails the comparison, as it must.
        bool matches = worst <= RelativeLimit;
        Console.WriteLine($"{what}: largest relative difference {worst:E2} (limit {RelativeLimit:E0}), {elapsed.TotalSeconds:F2} s");
        return matches;
    }
}
