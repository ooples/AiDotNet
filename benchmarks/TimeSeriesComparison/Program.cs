// Forecast error of the classical time series models on fixed series. Trains and forecasts only; nothing is saved.
//
//   dotnet run -c Release --project benchmarks/TimeSeriesComparison [-- <part of a model's name>]
//
// Part 1: 15 real and made series, 12 steps ahead from 4 origins (1 when it has 60 values or fewer). The error is the mean absolute error divided by
// the mean absolute change of the training values; the table has its geometric mean, and "master" is that of commit
// f18e9e37856. Part 2: 6 made series, trained on the first 80 percent, then forecast from every later origin; the error is
// relative to repeating the last value, for 1 step and for 12 steps.
using System.Collections.Concurrent;
using System.Diagnostics;
using System.Globalization;
using System.Text.Json;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TimeSeries;

CultureInfo.CurrentCulture = CultureInfo.DefaultThreadCurrentCulture = CultureInfo.InvariantCulture;
const int Horizon = 12;
const AutoRegressiveTrend Auto = AutoRegressiveTrend.Auto;

// name, error on master, model for (order, season); season 0 is none.
var models = new (string Name, string Master, Func<int, int, TimeSeriesModelBase<double>> Make)[]
{
    ("AutoRegressive", "0.894", (p, s) => new ARModel<double>(new ARModelOptions<double> { AROrder = p, Trend = Auto, AutoDetectSeasonality = false, SeasonalPeriod = s })),
    ("VARMA", "2.154", (p, _) => new VARMAModel<double>(new VARMAModelOptions<double> { Lag = p, MaLag = 1, OutputDimension = 1 })),
    ("TBATS without ARMA errors", "0.959", (_, s) => new TBATSModel<double>(new TBATSModelOptions<double> { SeasonalPeriods = s > 1 ? [s] : [], ARMAOrder = 0 })),
    ("TBATS with ARMA errors", "-", (_, s) => new TBATSModel<double>(new TBATSModelOptions<double> { SeasonalPeriods = s > 1 ? [s] : [], ARMAOrder = 1 })),
    ("STLDecomposition", "1.149", (_, s) => new STLDecomposition<double>(new STLDecompositionOptions<double> { SeasonalPeriod = s > 1 ? s : 12, Trend = Auto })),
    ("NeuralNetworkARIMA", "0.955", (p, s) => new NeuralNetworkARIMAModel<double>(new NeuralNetworkARIMAOptions<double> { AROrder = p, MAOrder = 0, LaggedPredictions = p, Trend = Auto, SeasonalPeriod = s, Seed = 401 })),
    ("GARCH", "-", (p, s) => new GARCHModel<double>(new GARCHModelOptions<double> { MeanModel = new ARModel<double>(new ARModelOptions<double> { AROrder = p, Trend = Auto, AutoDetectSeasonality = false, SeasonalPeriod = s }) })),
};

string wanted = args.Length > 0 ? args[0] : "";
models = models.Where(model => model.Name.Contains(wanted, StringComparison.OrdinalIgnoreCase)).ToArray();
using var document = JsonDocument.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "series.json")));
static double[] Values(JsonElement array) => array.EnumerateArray().Select(value => value.GetDouble()).ToArray();
var real = document.RootElement.GetProperty("real").EnumerateObject()
    .Select(series => (series.Name, Season: series.Value.GetProperty("season").GetInt32(), Values: Values(series.Value.GetProperty("values")))).ToArray();
var made = document.RootElement.GetProperty("made").EnumerateObject().Select(series => (series.Name, Values: Values(series.Value))).ToArray();

static TimeSeriesModelBase<double> Train(TimeSeriesModelBase<double> model, double[] training)
{
    var time = new Matrix<double>(training.Length, 1);
    for (int t = 0; t < training.Length; t++) time[t, 0] = t;
    model.Train(time, new Vector<double>(training));
    return model;
}

static string Short(Exception error) => error.GetType().Name + ": " + error.Message.ReplaceLineEndings(" ");

var origins = real
    .SelectMany(series => Enumerable.Range(0, series.Values.Length > 60 ? 4 : 1).Select(k => (series.Name, series.Season, series.Values, Count: series.Values.Length - Horizon - 7 * k)))
    .ToArray();
Console.WriteLine($"PART 1: {origins.Length} forecasts of {Horizon} steps. MODEL / ERROR / ON MASTER / WORST / FAILED / SECONDS");
var clock = Stopwatch.StartNew();
int failures = 0;
var details = new ConcurrentDictionary<(int Model, int Origin), string>();
for (int m = 0; m < models.Length; m++)
{
    clock.Restart();
    var errors = new double[origins.Length];
    int index = m;
    Parallel.For(0, origins.Length, i =>
    {
        var origin = origins[i];
        double[] training = origin.Values[..origin.Count];
        try
        {
            Vector<double> forecast = Train(models[index].Make(Math.Min(12, origin.Count / 4), origin.Season > 1 ? origin.Season : 0), training)
                .Forecast(new Vector<double>(training), Horizon);
            double scale = Enumerable.Range(1, origin.Count - 1).Average(t => Math.Abs(training[t] - training[t - 1]));
            errors[i] = Enumerable.Range(0, Horizon).Average(h => Math.Abs(forecast[h] - origin.Values[origin.Count + h])) / scale;
            details[(index, i)] = errors[i].ToString("G5");
        }
        catch (Exception error)
        {
            errors[i] = double.NaN;
            details[(index, i)] = Short(error);
        }
    });
    double[] finite = errors.Where(double.IsFinite).ToArray();
    int failed = errors.Length - finite.Length;
    failures += failed;
    string mean = finite.Length == 0 ? "-" : Math.Exp(finite.Average(error => Math.Log(Math.Max(error, 1e-9)))).ToString("F3");
    Console.WriteLine($"{models[m].Name}\t{mean}\t{models[m].Master}\t{(finite.Length == 0 ? "-" : finite.Max().ToString("G4"))}\t{failed}\t{clock.Elapsed.TotalSeconds:F0}");
}

Console.WriteLine();
Console.WriteLine("PART 2: 1 step / 12 steps, relative to repeating the last value. MODEL / " + string.Join(" / ", made.Select(series => series.Name)));
foreach (var model in models)
{
    var cells = new string[made.Length];
    Parallel.For(0, made.Length, i =>
    {
        double[] values = made[i].Values;
        int training = values.Length * 4 / 5;
        try
        {
            var trained = Train(model.Make(12, 12), values[..training]);
            double Relative(int steps)
            {
                double missed = 0, repeated = 0;
                for (int from = training; from <= values.Length - steps; from++)
                {
                    Vector<double> forecast = trained.Forecast(new Vector<double>(values[..from]), steps);
                    for (int h = 0; h < steps; h++)
                    {
                        missed += Math.Abs(forecast[h] - values[from + h]);
                        repeated += Math.Abs(values[from - 1] - values[from + h]);
                    }
                }

                return missed / repeated;
            }

            cells[i] = $"{Relative(1):F3}/{Relative(Horizon):F3}";
        }
        catch (Exception error)
        {
            cells[i] = Short(error);
        }
    });
    failures += cells.Count(cell => cell.Contains(':'));
    Console.WriteLine(model.Name + "\t" + string.Join("\t", cells));
}

Console.WriteLine();
Console.WriteLine("DETAILS OF PART 1: SERIES / VALUES / " + string.Join(" / ", models.Select(model => model.Name)));
for (int i = 0; i < origins.Length; i++)
    Console.WriteLine($"{origins[i].Name}\t{origins[i].Count}\t" + string.Join("\t", Enumerable.Range(0, models.Length).Select(m => details[(m, i)])));
Console.WriteLine($"FAILED: {failures}");
return failures == 0 ? 0 : 1;
