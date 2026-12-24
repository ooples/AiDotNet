using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Threading.Tasks;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TimeSeries;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.TimeSeries;

/// <summary>
/// Prophet against the Python package prophet 1.6.0, at the maximum of prophet's own posterior density. The values are written
/// by <c>scripts/reference-fixtures/prophet_forecasts.py</c>.
/// </summary>
/// <remarks>
/// prophet's optimiser stops short of the maximum, by up to 3.5 in the log density on these cases. The references are the same
/// model at the maximum, certified there by Stan's own density and gradient.
/// </remarks>
public class ProphetReferenceTests
{
    [Theory]
    [InlineData(1)]
    [InlineData(7)]
    public void CopyPreservesInheritedOptionsAndOwnsItsRegressors(int features)
    {
        var source = new ProphetOptions<double, Matrix<double>, Vector<double>>
        {
            NumFeatures = features, Seed = 17, Regressors = new List<ProphetRegressor> { new() }
        };
        var copy = new ProphetOptions<double, Matrix<double>, Vector<double>>(source);
        Assert.Equal(features, copy.NumFeatures);
        Assert.Equal(source.Seed, copy.Seed);
        Assert.NotSame(source.Regressors[0], copy.Regressors[0]);
        Assert.Null(copy.YearlyFourierOrder);
    }

    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    [InlineData(4)]
    public void ColumnErrorsReferToTheOriginalUnsortedRow(int column)
    {
        var settings = new ProphetSettings
        {
            Growth = ProphetGrowth.Logistic, CapacityColumn = 2, FloorColumn = 3,
            Regressors = new[] { new ProphetRegressor() },
            Seasonalities = new[] { new ProphetSeasonality { Name = "special", Period = 6, FourierOrder = 2, ConditionColumn = 4 } }
        };
        double[] time = { 7, 5, 3, 10, 1 };
        double[] y = { 1, double.NaN, 2, 3, 4 };
        double[][] x = { time, new[] { 8.0, 0, 1, 2, 4 }, new[] { 9.0, 9, 9, 9, 9 }, new double[5], new double[5] };
        var design = ProphetDesign.Learn(settings, x, y).Design;
        x[column][4] = double.NaN;
        Assert.Contains("row 4", Assert.Throws<ArgumentException>(() => ProphetDesign.Learn(settings, x, y)).Message);
        Assert.Contains("row 4", Assert.Throws<ArgumentException>(() => design.Prepare(x)).Message);
    }

    [Fact]
    public void Forecast_UsesTheOriginalTimeAxisWhenTheFirstTargetIsMissing()
    {
        const int n = 70;
        var history = WeeklySeries(n, 4);
        history[0] = double.NaN;
        var model = new ProphetModel<double, Matrix<double>, Vector<double>>();
        model.Train(Days(n), history);
        var expected = model.Predict(Days(4, 43831.0 + n));
        Assert.Equal(expected.ToArray(), model.Forecast(history, 4).ToArray());
    }

    // The exact core bytes written by 5d2b363285 and ecc3b340f7 for the six-row training set below.
    // The base still writes the fitted parameters and the rest of the checkpoint through its public API.
    private sealed class FormatTwoProphet : ProphetModel<double, Matrix<double>, Vector<double>>
    {
        private readonly bool _shifted;

        internal FormatTwoProphet(bool shifted) : base(OriginOptions()) => _shifted = shifted;

        protected override void SerializeCore(BinaryWriter writer)
        {
            const string master = "SFBSUAIAAAAAAAAAAAAAAAAAAAAAAAAAAQAAAAAAAAAAAAD4/wAAAAAAAAAA//////////8AAAAAAIBZQAAAAAAAACBAAAAAAAAAJEAAAAAAAAAAQAUAAACamZmZmZmpPwEAAQAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA==";
            const string shifted = "SFBSUAIAAAAAAAAAAAAAAAAAAAAAAAAAAQAAAAAAAAAAAAD4/wAAAAAAAAAA//////////8AAAAAAIBZQAAAAAAAACBAAAAAAAAAJEAAAAAAAMBYQAAAAAAAAABABQAAAJqZmZmZmak/AQABAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA";
            writer.Write(Convert.FromBase64String(_shifted ? shifted : master));
        }
    }

    private static ProphetOptions<double, Matrix<double>, Vector<double>> OriginOptions() => new()
    {
        ChangepointCount = 0, YearlySeasonality = false, WeeklySeasonality = false, DailySeasonality = false,
    };

    [Theory]
    [InlineData(2, 114.0)]
    [InlineData(3, 111.0)]
    public void ForecastAfterLoadingUsesTheOriginOfTheSavedFormat(int format, double firstForecast)
    {
        // The first gap is different so the base cannot infer a regular time axis. Five nonmissing rows
        // give a spacing of two. The old forecast began at 102 + 6 * 2, the new one at 99 + 6 * 2.
        var input = new Matrix<double>(new double[,] { { 99 }, { 102 }, { 104 }, { 106 }, { 108 }, { 110 } });
        var history = new Vector<double>(new[] { double.NaN, 2.0, 4.1, 5.9, 8.1, 10.0 });
        var model = format == 2
            ? new FormatTwoProphet(shifted: false)
            : new ProphetModel<double, Matrix<double>, Vector<double>>(OriginOptions());
        model.Train(input, history);
        var expected = model.Predict(new Matrix<double>(new[,] { { firstForecast }, { firstForecast + 2 } }));

        var restored = new ProphetModel<double, Matrix<double>, Vector<double>>(OriginOptions());
        restored.Deserialize(model.Serialize());
        Assert.Equal(expected.ToArray(), restored.Forecast(history, 2).ToArray());
    }

    [Fact]
    public void FormatTwoWithAnInsertedOriginRequiresRetraining()
    {
        var model = new FormatTwoProphet(shifted: true);
        model.Train(new Matrix<double>(new double[,] { { 99 }, { 102 }, { 104 }, { 106 }, { 108 }, { 110 } }),
            new Vector<double>(new[] { double.NaN, 2.0, 4.1, 5.9, 8.1, 10.0 }));
        byte[] payload = model.Serialize();
        var restored = new ProphetModel<double, Matrix<double>, Vector<double>>(OriginOptions());
        var error = Assert.Throws<InvalidOperationException>(() => restored.Deserialize(payload));
        Assert.IsType<InvalidDataException>(error.InnerException);
        Assert.Contains("state format 2", error.Message);
        Assert.Contains("Train the model and save it again", error.Message);
    }

    [Fact]
    public void FormatTwoRequiresExactlyOneCompleteInterpretation()
    {
        // Here the first of two changepoints also encodes a length of one, so both layouts reach
        // the exact end. They disagree on five versus ten training rows and on the forecast origin.
        const string ambiguous = "AAAAAAAAAAAAAPj/AAAAAAAAAAD//////////wAAAAAAgFlAAAAAAAAAIEAAAAAAAAAkQAAAAAAAAABABQAAAAAA8D8KAAAAAAACAAAAAAAAAAEAAAAAAAAAAADgPwAAAAAAAAAAAAAAAAAAAAA=";
        using var stream = new MemoryStream(Convert.FromBase64String(ambiguous));
        using var reader = new BinaryReader(stream);
        var shifted = ProphetDesign.Read(reader, includesOrigin: true);
        Assert.Equal(10, shifted.TrainingRows);
        Assert.Equal(stream.Length, stream.Position);
        stream.Position = 0;
        var error = Assert.Throws<InvalidDataException>(() => ProphetDesign.Read(reader, includesOrigin: false));
        Assert.Contains("ambiguous", error.Message);
    }

    [Fact]
    public void AnomalyThreshold_BelongsToTheCurrentFit()
    {
        const int count = 42;
        var x = Days(count);
        var y = WeeklySeries(count, 4);
        var model = new ProphetModel<double, Matrix<double>, Vector<double>>();
        var options = Assert.IsType<ProphetOptions<double, Matrix<double>, Vector<double>>>(model.GetOptions());
        options.EnableAnomalyDetection = true;
        model.Train(x, y);
        Assert.True(model.GetAnomalyThreshold() > 0);
        model.SetAnomalyThreshold(0);
        Assert.Equal(0d, model.GetAnomalyThreshold());
        Assert.Equal(count, model.DetectAnomalies(x, y).Length);

        options.EnableAnomalyDetection = false;
        model.Train(x, y);
        options.EnableAnomalyDetection = true;
        Assert.Throws<InvalidOperationException>(() => model.GetAnomalyThreshold());
        Assert.Throws<InvalidOperationException>(() => model.DetectAnomalies(x, y));
        Assert.Throws<InvalidOperationException>(() => model.DetectAnomaliesDetailed(x, y));

        model.SetAnomalyThreshold(0);
        Assert.Equal(0d, model.GetAnomalyThreshold());
        model.Reset();
        Assert.Throws<InvalidOperationException>(() => model.GetAnomalyThreshold());
    }

    [Fact]
    public void AnomalyCalibration_ExcludesTheSameMissingRowsFromTargetsAndRegressors()
    {
        const int n = 60;
        var x = new Matrix<double>(n, 2);
        for (int i = 0; i < n; i++) (x[i, 0], x[i, 1]) = (43831.0 + i, i % 5);
        var y = WeeklySeries(n, 4);
        x[7, 1] = y[7] = double.NaN;
        int[] kept = Enumerable.Range(0, n).Where(i => i != 7).ToArray();
        var options = new ProphetOptions<double, Matrix<double>, Vector<double>>
        {
            EnableAnomalyDetection = true, Regressors = new List<ProphetRegressor> { new() }
        };
        var model = new ProphetModel<double, Matrix<double>, Vector<double>>(options);
        model.Train(x, y);
        var observed = new ProphetModel<double, Matrix<double>, Vector<double>>(options);
        observed.Train(x.GetRows(kept), y.GetElements(kept));
        Assert.Equal(observed.GetAnomalyThreshold(), model.GetAnomalyThreshold(), 10);
    }

    [Fact]
    public void Sampler_KeepsTheStepFoundAfterTheLastWarmUpRestart()
    {
        // Unit steps leave the sampler stuck at the mode of this narrow normal.
        var sampler = new NoUTurnSampler((x, gradient) =>
        {
            gradient[0] = -1e6 * x[0];
            return -0.5 * 1e6 * x[0] * x[0];
        }, 1, new Random(17));
        var samples = sampler.Run(new[] { 0.0 }, 1, 40, default);
        Assert.NotNull(samples);
        Assert.True(samples!.Select(x => x[0]).Distinct().Count() > 1);
    }

    // In units of the noise's standard deviation.
    private const double Tolerance = 1e-4;

    private static readonly Lazy<JsonElement> Reference = new(() =>
    {
        string path = Path.Combine(AppContext.BaseDirectory, "ModelFamilyTests", "TimeSeries", "ReferenceData", "prophet_reference.json");
        using JsonDocument document = JsonDocument.Parse(File.ReadAllText(path));
        return document.RootElement.Clone();
    });

    private static readonly Lazy<Dictionary<string, JsonElement>> Cases = new(() =>
        Reference.Value.GetProperty("cases").EnumerateArray().ToDictionary(c => c.GetProperty("name").GetString() ?? string.Empty));

    public static IEnumerable<object[]> Names() => Cases.Value.Keys.Select(name => new object[] { name });

    // A float holds a date to about five minutes, too coarse for a daily pattern in hourly data.
    public static IEnumerable<object[]> FloatNames() => Cases.Value.Keys.Where(name => name != "hourly").Select(name => new object[] { name });

    public static IEnumerable<object[]> IntervalNames()
        => Cases.Value.Where(c => c.Value.TryGetProperty("lower", out _)).Select(c => new object[] { c.Key });

    private static double[] Values(JsonElement array)
        => array.EnumerateArray().Select(value => value.ValueKind == JsonValueKind.Null ? double.NaN : value.GetDouble()).ToArray();

    private static ProphetComponentMode? Mode(JsonElement owner, string name)
        => !owner.TryGetProperty(name, out JsonElement value) ? null
            : value.GetString() == "multiplicative" ? ProphetComponentMode.Multiplicative : ProphetComponentMode.Additive;

    private static double? Number(JsonElement owner, string name) => owner.TryGetProperty(name, out JsonElement value) ? value.GetDouble() : null;

    private static bool? Flag(JsonElement owner, string name) => owner.TryGetProperty(name, out JsonElement value) ? value.GetBoolean() : null;

    private static string? Text(JsonElement owner, string name) => owner.TryGetProperty(name, out JsonElement value) ? value.GetString() : null;

    private static List<(string Name, double[] Values)> InputColumns(JsonElement c)
        => new[] { ("ds", Values(c.GetProperty("ds"))) }
            .Concat(c.GetProperty("columns").EnumerateObject().Select(column => (column.Name, Values(column.Value)))).ToList();

    private static ProphetOptions<T, Matrix<T>, Vector<T>> OptionsFor<T>(JsonElement c)
    {
        JsonElement config = c.GetProperty("config");
        List<string> columns = InputColumns(c).ConvertAll(column => column.Name);
        int? Column(string? name) => columns.IndexOf(name ?? string.Empty) is var index && index > 0 ? index : null;

        var options = new ProphetOptions<T, Matrix<T>, Vector<T>>
        {
            YearlySeasonality = Flag(config, "yearly"),
            WeeklySeasonality = Flag(config, "weekly"),
            DailySeasonality = Flag(config, "daily"),
            CountryHolidays = Text(config, "country"),
            HolidaysMode = Mode(config, "holidays_mode"),
        };
        // Only what the case sets: everything else has to be right by default.
        if (Mode(config, "seasonality_mode") is { } mode) options.SeasonalityMode = mode;
        if (Text(config, "scaling") == "minmax") options.Scaling = ProphetScaling.MinMax;
        if (Number(config, "n_changepoints") is { } count) options.ChangepointCount = (int)count;
        if (Number(config, "changepoint_range") is { } range) options.ChangepointRange = range;
        if (Number(config, "changepoint_prior_scale") is { } changes) options.ChangePointPriorScale = changes;
        if (Number(config, "seasonality_prior_scale") is { } seasons) options.SeasonalityPriorScale = seasons;
        if (Number(config, "interval_width") is { } width) options.PredictionIntervalWidth = width;
        if (Text(config, "growth") == "flat") options.Growth = ProphetGrowth.Flat;
        if (Text(config, "growth") == "logistic")
        {
            options.Growth = ProphetGrowth.Logistic;
            options.Capacity = Number(config, "cap");
            if (options.Capacity is null) options.CapacityColumn = Column("cap");
            if (Number(config, "floor") is not null) options.FloorColumn = Column("floor");
        }

        if (config.TryGetProperty("changepoints", out JsonElement changepoints))
        {
            var convert = AiDotNet.Tensors.Helpers.MathHelper.GetNumericOperations<T>();
            options.Changepoints = Values(changepoints).Select(convert.FromDouble).ToList();
        }

        if (config.TryGetProperty("seasonalities", out JsonElement seasonalities))
        {
            options.Seasonalities = seasonalities.EnumerateArray().Select(s => new ProphetSeasonality
            {
                Name = Text(s, "name") ?? string.Empty,
                Period = s.GetProperty("period").GetDouble(),
                FourierOrder = s.GetProperty("fourier_order").GetInt32(),
                PriorScale = Number(s, "prior_scale"),
                Mode = Mode(s, "mode"),
                ConditionColumn = Column(Text(s, "condition_name")),
            }).ToList();
        }

        if (config.TryGetProperty("holidays", out JsonElement holidays))
        {
            options.Holidays = holidays.EnumerateArray().Select(h => new ProphetHoliday
            {
                Name = Text(h, "holiday") ?? string.Empty,
                Date = DateTime.FromOADate(h.GetProperty("ds").GetDouble()),
                LowerWindow = h.GetProperty("lower_window").GetInt32(),
                UpperWindow = h.GetProperty("upper_window").GetInt32(),
                PriorScale = Number(h, "prior_scale"),
            }).ToList();
        }

        if (config.TryGetProperty("regressors", out JsonElement regressors))
        {
            options.Regressors = regressors.EnumerateObject().Select(r => new ProphetRegressor
            {
                PriorScale = Number(r.Value, "prior_scale"),
                Standardize = Flag(r.Value, "standardize"),
                Mode = Mode(r.Value, "mode"),
            }).ToList();
        }

        return options;
    }

    private static Matrix<T> Rows<T>(JsonElement c, int first, int count)
    {
        var convert = AiDotNet.Tensors.Helpers.MathHelper.GetNumericOperations<T>();
        List<(string Name, double[] Values)> columns = InputColumns(c);
        var rows = new Matrix<T>(count, columns.Count);
        for (int i = 0; i < count; i++)
        {
            for (int k = 0; k < columns.Count; k++) rows[i, k] = convert.FromDouble(columns[k].Values[first + i]);
        }

        return rows;
    }

    private static Vector<T> Series<T>(JsonElement c)
    {
        var convert = AiDotNet.Tensors.Helpers.MathHelper.GetNumericOperations<T>();
        return new Vector<T>(Values(c.GetProperty("y")).Select(convert.FromDouble).ToArray());
    }

    private static ProphetModel<T, Matrix<T>, Vector<T>> Trained<T>(JsonElement c)
    {
        var model = new ProphetModel<T, Matrix<T>, Vector<T>>(OptionsFor<T>(c));
        model.Train(Rows<T>(c, 0, c.GetProperty("history").GetInt32()), Series<T>(c));
        return model;
    }

    private static int RowCount(JsonElement c) => c.GetProperty("ds").GetArrayLength();

    private static double Noise(JsonElement c) => c.GetProperty("sigma").GetDouble();

    private static void AssertClose(double[] expected, double[] actual, double tolerance, string what)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.True(Math.Abs(expected[i] - actual[i]) <= tolerance, $"{what}[{i}]: expected {expected[i]}, got {actual[i]}.");
        }
    }

    private static Matrix<double> Days(int count, double first = 43831.0, double step = 1.0)
    {
        var days = new Matrix<double>(count, 1);
        for (int i = 0; i < count; i++) days[i, 0] = first + step * i;
        return days;
    }

    private static double Normal(Random random)
        => Math.Sqrt(-2.0 * Math.Log(1.0 - random.NextDouble())) * Math.Cos(2.0 * Math.PI * random.NextDouble());

    // A line with a weekly pattern and noise of standard deviation 1.
    private static Vector<double> WeeklySeries(int count, int seed)
    {
        var random = new Random(seed);
        var y = new Vector<double>(count);
        for (int i = 0; i < count; i++) y[i] = 50.0 + 0.1 * i + 4.0 * Math.Sin(2.0 * Math.PI * i / 7.0) + Normal(random);
        return y;
    }

    [Theory]
    [MemberData(nameof(Names))]
    public void Fitted_values_forecasts_and_noise_are_prophets(string name)
    {
        JsonElement c = Cases.Value[name];
        ProphetModel<double, Matrix<double>, Vector<double>> model = Trained<double>(c);

        AssertClose(Values(c.GetProperty("yhat")), model.Predict(Rows<double>(c, 0, RowCount(c))).ToArray(), Tolerance * Noise(c), "yhat");
        double noise = Assert.IsType<double>(model.GetModelMetadata().AdditionalInfo["NoiseStandardDeviation"]);
        Assert.InRange(noise / Noise(c), 1.0 - 1e-6, 1.0 + 1e-6);
    }

    [Theory]
    [MemberData(nameof(FloatNames))]
    public void Float_forecasts_are_prophets(string name)
    {
        JsonElement c = Cases.Value[name];
        double[] actual = Trained<float>(c).Predict(Rows<float>(c, 0, RowCount(c))).ToArray().Select(value => (double)value).ToArray();
        AssertClose(Values(c.GetProperty("yhat")), actual, 1e-3 * Noise(c), "yhat");
    }

    [Theory]
    [MemberData(nameof(IntervalNames))]
    public void Intervals_are_prophets(string name)
    {
        JsonElement c = Cases.Value[name];
        int history = c.GetProperty("history").GetInt32();
        ProphetOptions<double, Matrix<double>, Vector<double>> options = OptionsFor<double>(c);
        options.UncertaintySamples = 20000;
        // prophet takes the fitted curve as known.
        options.IncludeCurveUncertainty = false;
        var model = new ProphetModel<double, Matrix<double>, Vector<double>>(options);
        model.Train(Rows<double>(c, 0, history), Series<double>(c));

        var (_, lower, upper) = model.PredictWithIntervals(Rows<double>(c, history, RowCount(c) - history));

        // Both are simulations with 20000 draws, whose percentiles differ by up to about 2% of the width.
        double[] low = Values(c.GetProperty("lower")), high = Values(c.GetProperty("upper"));
        for (int i = 0; i < low.Length; i++)
        {
            Assert.InRange(lower[i], low[i] - 0.04 * (high[i] - low[i]), low[i] + 0.04 * (high[i] - low[i]));
            Assert.InRange(upper[i], high[i] - 0.04 * (high[i] - low[i]), high[i] + 0.04 * (high[i] - low[i]));
        }
    }

    [Theory]
    [MemberData(nameof(Names))]
    public void Matching_prophet_gives_its_own_predictions_and_default_intervals(string name)
    {
        JsonElement c = Cases.Value[name];
        int history = c.GetProperty("history").GetInt32();
        ProphetOptions<double, Matrix<double>, Vector<double>> options = OptionsFor<double>(c);
        options.MatchProphetPredictions = true;
        options.UncertaintySamples = 20000;
        var model = new ProphetModel<double, Matrix<double>, Vector<double>>(options);
        model.Train(Rows<double>(c, 0, history), Series<double>(c));

        // Where the floor makes a difference the case holds prophet's prediction beside that of the fitted model.
        JsonElement own = c.TryGetProperty("prophet_yhat", out JsonElement different) ? different : c.GetProperty("yhat");
        AssertClose(Values(own), model.Predict(Rows<double>(c, 0, RowCount(c))).ToArray(), Tolerance * Noise(c), "yhat");
        var (_, lower, upper) = model.PredictWithIntervals(Rows<double>(c, history, RowCount(c) - history));
        double[] low = Values(c.GetProperty("prophet_lower")), high = Values(c.GetProperty("prophet_upper"));
        Assert.Equal(low.Length, lower.Length);
        for (int i = 0; i < low.Length; i++)
        {
            Assert.InRange(lower[i], low[i] - 0.04 * (high[i] - low[i]), low[i] + 0.04 * (high[i] - low[i]));
            Assert.InRange(upper[i], high[i] - 0.04 * (high[i] - low[i]), high[i] + 0.04 * (high[i] - low[i]));
        }
    }

    [Fact]
    public void Default_intervals_hold_the_share_they_promise_and_prophets_hold_less()
    {
        const int n = 60, steps = 14, runs = 200;
        int[] inside = new int[2];
        for (int run = 0; run < runs; run++)
        {
            Vector<double> all = WeeklySeries(n + steps, 5000 + run);
            foreach (bool asProphet in new[] { false, true })
            {
                var model = new ProphetModel<double, Matrix<double>, Vector<double>>(
                    new ProphetOptions<double, Matrix<double>, Vector<double>> { MatchProphetPredictions = asProphet });
                model.Train(Days(n), all.GetSubVector(0, n));
                var (_, lower, upper) = model.PredictWithIntervals(Days(n + steps).GetSubMatrix(n, 0, steps, 1));
                for (int h = 0; h < steps; h++)
                {
                    if (all[n + h] >= lower[h] && all[n + h] <= upper[h]) inside[asProphet ? 1 : 0]++;
                }
            }
        }

        double share = inside[0] / (double)(runs * steps), prophets = inside[1] / (double)(runs * steps);
        Assert.InRange(share, 0.77, 0.85);
        Assert.True(prophets < share - 0.05, $"prophet's intervals hold {prophets:F3}, the default ones {share:F3}.");
    }

    [Fact]
    public void The_uncertainty_of_the_curve_cannot_be_combined_with_matching_prophet()
    {
        var model = new ProphetModel<double, Matrix<double>, Vector<double>>(new ProphetOptions<double, Matrix<double>, Vector<double>>
        {
            IncludeCurveUncertainty = true, MatchProphetPredictions = true,
        });

        var error = Assert.Throws<ArgumentException>(() => model.Train(Days(60), WeeklySeries(60, 1)));
        Assert.Contains("cannot both be true", error.Message);
    }

    [Theory]
    [MemberData(nameof(Names))]
    public void Saved_and_cloned_models_predict_exactly_the_same(string name)
    {
        JsonElement c = Cases.Value[name];
        ProphetModel<double, Matrix<double>, Vector<double>> model = Trained<double>(c);
        Matrix<double> rows = Rows<double>(c, 0, RowCount(c));
        var expected = model.PredictWithIntervals(rows);
        Assert.IsType<ProphetOptions<double, Matrix<double>, Vector<double>>>(model.GetOptions()).EnableAnomalyDetection = true;
        model.SetAnomalyThreshold(0.125);

        // The receiving model starts from default options: the file has to carry every setting.
        var loaded = new ProphetModel<double, Matrix<double>, Vector<double>>();
        loaded.Deserialize(model.Serialize());
        var copies = new[] { loaded, Assert.IsType<ProphetModel<double, Matrix<double>, Vector<double>>>(model.Clone()) };
        foreach (var copy in copies)
        {
            Assert.Equal(0.125, copy.GetAnomalyThreshold());
            var actual = copy.PredictWithIntervals(rows);
            Assert.Equal(expected.Predictions.ToArray(), actual.Predictions.ToArray());
            Assert.Equal(expected.LowerBound.ToArray(), actual.LowerBound.ToArray());
            Assert.Equal(expected.UpperBound.ToArray(), actual.UpperBound.ToArray());

            // Trained again, a copy uses the same settings.
            copy.Train(Rows<double>(c, 0, c.GetProperty("history").GetInt32()), Series<double>(c));
            Assert.Equal(expected.Predictions.ToArray(), copy.Predict(rows).ToArray());
        }
    }

    [Theory]
    [InlineData("default, daily")]
    [InlineData("country holidays")]
    public async Task The_builder_gives_the_same_forecast_after_saving_and_loading(string name)
    {
        JsonElement c = Cases.Value[name];
        int history = c.GetProperty("history").GetInt32();
        Matrix<double> future = Rows<double>(c, history, RowCount(c) - history);

        var result = await new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(new ProphetModel<double, Matrix<double>, Vector<double>>(OptionsFor<double>(c)))
            .ConfigureDataLoader(AiDotNet.Data.Loaders.DataLoaders.FromMatrixVector(Rows<double>(c, 0, history), Series<double>(c)))
            .BuildAsync();

        // The builder may hold out the end of the series, so it is compared with itself: finite, and the same once reloaded.
        double[] forecast = result.Predict(future).ToArray();
        Assert.All(forecast, value => Assert.False(double.IsNaN(value) || double.IsInfinity(value)));
        Assert.True(forecast.Distinct().Count() > 1);
        var restored = new AiDotNet.Models.Results.AiModelResult<double, Matrix<double>, Vector<double>>();
        restored.Deserialize(result.Serialize());
        Assert.Equal(forecast, restored.Predict(future).ToArray());
    }

    [Fact]
    public void Sampled_means_and_spreads_are_prophets()
    {
        JsonElement c = Reference.Value.GetProperty("sampled");
        int history = c.GetProperty("history").GetInt32();
        double[] times = Values(c.GetProperty("ds")), mean = Values(c.GetProperty("yhat")), spread = Values(c.GetProperty("spread"));
        var rows = new Matrix<double>(times.Length, 1);
        for (int i = 0; i < times.Length; i++) rows[i, 0] = times[i];
        var model = new ProphetModel<double, Matrix<double>, Vector<double>>(
            new ProphetOptions<double, Matrix<double>, Vector<double>> { McmcSamples = 4000, UncertaintySamples = 20000 });
        model.Train(rows.GetSubMatrix(0, 0, history, 1), Series<double>(c));

        var (predictions, lower, upper) = model.PredictWithIntervals(rows);

        double noise = c.GetProperty("sigma").GetDouble();
        for (int i = 0; i < times.Length; i++)
        {
            // Two samplers with thousands of independent draws each differ by a few hundredths of the spread.
            Assert.InRange(predictions[i], mean[i] - 0.15 * spread[i], mean[i] + 0.15 * spread[i]);
            if (i >= history) continue;
            // Inside the data the values are nearly normal, with the spread of the curve on top of the noise.
            double half = 1.2816 * Math.Sqrt(noise * noise + spread[i] * spread[i]);
            Assert.InRange((upper[i] - lower[i]) / (2.0 * half), 0.95, 1.05);
        }

        var loaded = new ProphetModel<double, Matrix<double>, Vector<double>>();
        loaded.Deserialize(model.Serialize());
        Assert.Equal(predictions.ToArray(), loaded.Predict(rows).ToArray());
        Assert.Equal(upper.ToArray(), loaded.PredictWithIntervals(rows).UpperBound.ToArray());
    }

    [Theory]
    [InlineData("DE", "DEU")]
    [InlineData("US", "USA")]
    [InlineData("GB", "GBR")]
    [InlineData("GB", "UK")]
    [InlineData("TR", "TU")]
    public void Country_holiday_aliases_have_the_same_dated_holidays(string country, string alias)
    {
        var expected = CountryHolidayCalendar.For(country);
        var actual = CountryHolidayCalendar.For(alias);
        Assert.NotEmpty(expected);
        Assert.Equal(expected.Count, actual.Count);
        foreach (var holiday in expected)
            Assert.Equal(holiday.Value, actual[holiday.Key]);
    }

    [Fact]
    public void Country_holidays_are_those_of_the_holidays_package()
    {
        foreach (JsonProperty country in Reference.Value.GetProperty("country_holidays_2024").EnumerateObject())
        {
            double first = new DateTime(2024, 1, 1).ToOADate(), after = new DateTime(2025, 1, 1).ToOADate();
            string[] Lines(IEnumerable<KeyValuePair<string, double[]>> table) => table
                .Select(holiday => $"{holiday.Key}: {string.Join(" ", holiday.Value.Where(day => day >= first && day < after))}")
                .Where(line => !line.EndsWith(": ", StringComparison.Ordinal)).OrderBy(line => line, StringComparer.Ordinal).ToArray();

            string[] expected = Lines(country.Value.EnumerateObject().Select(h => new KeyValuePair<string, double[]>(h.Name, Values(h.Value))));
            Assert.NotEmpty(expected);
            Assert.Equal(expected, Lines(CountryHolidayCalendar.For(country.Name)));
        }
    }

    [Fact]
    public void Changed_coefficients_change_every_kind_of_prediction_together()
    {
        const int n = 60;
        var model = new ProphetModel<double, Matrix<double>, Vector<double>>(
            new ProphetOptions<double, Matrix<double>, Vector<double>> { WeeklySeasonality = false, McmcSamples = 20 });
        model.Train(Days(n), WeeklySeries(n, 1));

        // Twice every coefficient is twice every prediction, as the curve is linear in them; the draws no longer count.
        double[] mean = model.GetParameters().ToArray();
        model.SetParameters(new Vector<double>(mean.Select(value => 2.0 * value).ToArray()));
        double[] doubled = model.Predict(Days(5, 43831.0 + n)).ToArray();
        model.SetParameters(new Vector<double>(mean));
        double[] original = model.Predict(Days(5, 43831.0 + n)).ToArray();
        AssertClose(original.Select(value => 2.0 * value).ToArray(), doubled, 1e-8, "prediction");

        model.SetParameters(new Vector<double>(mean.Select(value => 2.0 * value).ToArray()));
        AssertClose(doubled, model.Forecast(new Vector<double>(n), 5).ToArray(), 1e-8, "history forecast");
        AssertClose(doubled, model.Predict(new Vector<double>(n), 5).ToArray(), 1e-8, "lookback prediction");
        Assert.Equal(doubled[2], model.PredictSingle(new Vector<double>(new[] { 43831.0 + n + 2 })), 8);
        var loaded = new ProphetModel<double, Matrix<double>, Vector<double>>();
        loaded.Deserialize(model.Serialize());
        Assert.Equal(doubled, loaded.Predict(Days(5, 43831.0 + n)).ToArray());
    }

    [Fact]
    public void Rows_may_come_in_any_order()
    {
        const int n = 100;
        Vector<double> y = WeeklySeries(n, 2);
        Matrix<double> x = Days(n), shuffledX = new(n, 1);
        var shuffledY = new Vector<double>(n);
        for (int i = 0; i < n; i++) (shuffledX[i, 0], shuffledY[i]) = (x[(i * 37) % n, 0], y[(i * 37) % n]);
        var ordered = new ProphetModel<double, Matrix<double>, Vector<double>>();
        var shuffled = new ProphetModel<double, Matrix<double>, Vector<double>>();
        ordered.Train(x, y);
        shuffled.Train(shuffledX, shuffledY);

        Assert.Equal(ordered.Predict(Days(10, 43931.0)).ToArray(), shuffled.Predict(Days(10, 43931.0)).ToArray());
    }

    [Fact]
    public void An_outlier_is_found_and_a_missing_value_is_not_one()
    {
        const int n = 150;
        Vector<double> y = WeeklySeries(n, 3);
        y[60] = double.NaN;
        y[100] += 15.0;
        var model = new ProphetModel<double, Matrix<double>, Vector<double>>(
            new ProphetOptions<double, Matrix<double>, Vector<double>> { EnableAnomalyDetection = true });
        model.Train(Days(n), y);

        bool[] anomalies = model.DetectAnomalies(Days(n), y);

        Assert.True(anomalies[100]);
        Assert.False(anomalies[60]);
        Assert.Contains(model.DetectAnomaliesDetailed(Days(n), y), anomaly => anomaly.Index == 100);
        model.SetAnomalyThreshold(100.0);
        Assert.DoesNotContain(true, model.DetectAnomalies(Days(n), y));
    }

    [Fact]
    public void A_constant_series_is_continued()
    {
        var y = new Vector<double>(Enumerable.Repeat(7.0, 40).ToArray());
        var model = new ProphetModel<double, Matrix<double>, Vector<double>>();
        model.Train(Days(40), y);

        Assert.All(model.Predict(Days(5, 43871.0)).ToArray(), value => Assert.Equal(7.0, value, 9));
    }

    [Fact]
    public void A_model_that_needs_more_than_the_time_says_so()
    {
        const int n = 60;
        var x = new Matrix<double>(n, 2);
        for (int i = 0; i < n; i++) (x[i, 0], x[i, 1]) = (43831.0 + i, i % 5);
        var model = new ProphetModel<double, Matrix<double>, Vector<double>>(
            new ProphetOptions<double, Matrix<double>, Vector<double>> { Regressors = new List<ProphetRegressor> { new() } });
        model.Train(x, WeeklySeries(n, 4));

        Assert.Contains("Predict", Assert.Throws<InvalidOperationException>(() => model.Forecast(WeeklySeries(n, 4), 3)).Message);
        Assert.Throws<ArgumentException>(() => model.Predict(Days(3)));
        x[7, 1] = double.NaN;
        Assert.Contains("row 7", Assert.Throws<ArgumentException>(() => model.Predict(x)).Message);
    }

    [Fact]
    public void Settings_that_cannot_work_are_refused()
    {
        const int n = 60;
        foreach (var options in new[]
        {
            new ProphetOptions<double, Matrix<double>, Vector<double>> { Growth = ProphetGrowth.Logistic },
            new ProphetOptions<double, Matrix<double>, Vector<double>> { Growth = ProphetGrowth.Logistic, Capacity = -1.0 },
            new ProphetOptions<double, Matrix<double>, Vector<double>> { Capacity = 100.0 },
            new ProphetOptions<double, Matrix<double>, Vector<double>> { ChangePointPriorScale = 0.0 },
            new ProphetOptions<double, Matrix<double>, Vector<double>> { ChangepointRange = 1.5 },
            new ProphetOptions<double, Matrix<double>, Vector<double>> { McmcSamples = -1 },
            new ProphetOptions<double, Matrix<double>, Vector<double>> { CountryHolidays = "Atlantis" },
            new ProphetOptions<double, Matrix<double>, Vector<double>> { Changepoints = new List<double> { 1.0 } },
            new ProphetOptions<double, Matrix<double>, Vector<double>> { Regressors = new List<ProphetRegressor> { new() } },
            new ProphetOptions<double, Matrix<double>, Vector<double>>
            {
                Seasonalities = new List<ProphetSeasonality> { new() { Name = "monthly", FourierOrder = 3 } },
            },
            new ProphetOptions<double, Matrix<double>, Vector<double>>
            {
                Holidays = new List<ProphetHoliday>
                {
                    new() { Name = "fair", Date = new DateTime(2020, 1, 5), PriorScale = 1.0 },
                    new() { Name = "fair", Date = new DateTime(2020, 2, 5), PriorScale = 2.0 },
                },
            },
        })
        {
            Assert.Throws<ArgumentException>(
                () => new ProphetModel<double, Matrix<double>, Vector<double>>(options).Train(Days(n), WeeklySeries(n, 5)));
        }

        var noIntervals = new ProphetModel<double, Matrix<double>, Vector<double>>(
            new ProphetOptions<double, Matrix<double>, Vector<double>> { UncertaintySamples = 0 });
        noIntervals.Train(Days(n), WeeklySeries(n, 5));
        Assert.Throws<InvalidOperationException>(() => noIntervals.PredictWithIntervals(Days(3)));
        Assert.Throws<InvalidOperationException>(() => noIntervals.DetectAnomalies(Days(n), WeeklySeries(n, 5)));
        Assert.Throws<InvalidOperationException>(() => new ProphetModel<double, Matrix<double>, Vector<double>>().Predict(Days(3)));
        var years = new ProphetModel<double, Matrix<double>, Vector<double>>(
            new ProphetOptions<double, Matrix<double>, Vector<double>> { CountryHolidays = "US" });
        Assert.Contains("1970", Assert.Throws<ArgumentException>(() => years.Train(Days(n, 0.0), WeeklySeries(n, 5))).Message);
    }

    [Fact]
    public void A_first_month_that_is_missing_does_not_move_the_forecast()
    {
        // Months are not evenly spaced, so the forecast steps on from the first row by the usual distance.
        double[] days = Enumerable.Range(0, 48).Select(month => new DateTime(2020, 1, 1).AddMonths(month).ToOADate()).ToArray();
        var x = new Matrix<double>(48, 1);
        for (int i = 0; i < 48; i++) x[i, 0] = days[i];
        ProphetModel<double, Matrix<double>, Vector<double>> Fitted(Vector<double> y)
        {
            var trained = new ProphetModel<double, Matrix<double>, Vector<double>>();
            trained.Train(x, y);
            return trained;
        }

        Vector<double> series = WeeklySeries(48, 10);
        series[0] = double.NaN;
        var model = Fitted(series);
        var next = new Matrix<double>(1, 1);
        next[0, 0] = days[0] + 48 * 31.0;

        Assert.Equal(model.Predict(next)[0], model.Forecast(series, 1)[0]);
        var restored = new ProphetModel<double, Matrix<double>, Vector<double>>();
        restored.Deserialize(model.Serialize());
        Assert.Equal(model.Predict(next)[0], restored.Forecast(series, 1)[0]);
    }

    [Fact]
    public void Training_without_anomaly_detection_drops_a_computed_threshold()
    {
        var options = new ProphetOptions<double, Matrix<double>, Vector<double>> { EnableAnomalyDetection = true };
        var model = new ProphetModel<double, Matrix<double>, Vector<double>>(options);
        model.Train(Days(60, 0.0), WeeklySeries(60, 5));
        Assert.True(model.GetAnomalyThreshold() > 0);

        options.EnableAnomalyDetection = false;
        model.Train(Days(60, 0.0), WeeklySeries(60, 5));
        options.EnableAnomalyDetection = true;
        Assert.Throws<InvalidOperationException>(() => model.GetAnomalyThreshold());
    }
}
