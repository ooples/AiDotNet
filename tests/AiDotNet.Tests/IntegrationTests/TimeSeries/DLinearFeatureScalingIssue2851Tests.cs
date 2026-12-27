using AiDotNet.Data.Loaders;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.Preprocessing.Scalers;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TimeSeries;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.TimeSeries;

/// <summary>
/// Issue #2851. DLinear fitted ONE scaler on the targets and applied it to the input rows too. With feature
/// columns as rows and a small-spread target (returns, std ~1e-2) the rows were blown up ~100x, the fit diverged and
/// every prediction was the same constant, in float and in double. And a model saved with
/// <c>ConfigureTargetScaling()</c> failed after reload because the target scaler's fitted state was not serialized.
/// </summary>
public class DLinearFeatureScalingIssue2851Tests
{
    private const int N = 220;
    private const int Test = 40;

    // AR(1) target with std ~0.01 and two lagged-target feature columns: the issue's repro.
    private static (double[,] X, double[] Y) Ar1WithLagFeatures()
    {
        var rand = RandomHelper.CreateSeededRandom(2851);
        var series = new double[N + 2];
        for (int t = 1; t < series.Length; t++)
        {
            // Box-Muller normal noise.
            double u1 = 1.0 - rand.NextDouble();
            double u2 = rand.NextDouble();
            double z = Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2);
            series[t] = (0.8 * series[t - 1]) + (0.006 * z);
        }

        var x = new double[N, 2];
        var y = new double[N];
        for (int i = 0; i < N; i++)
        {
            x[i, 0] = series[i + 1]; // lag 1
            x[i, 1] = series[i];     // lag 2
            y[i] = series[i + 2];
        }

        return (x, y);
    }

    private static double Std(IReadOnlyList<double> v)
    {
        double mean = v.Average();
        return Math.Sqrt(v.Sum(a => (a - mean) * (a - mean)) / v.Count);
    }

    private static double Correlation(IReadOnlyList<double> a, IReadOnlyList<double> b)
    {
        double ma = a.Average();
        double mb = b.Average();
        double cov = 0.0, va = 0.0, vb = 0.0;
        for (int i = 0; i < a.Count; i++)
        {
            cov += (a[i] - ma) * (b[i] - mb);
            va += (a[i] - ma) * (a[i] - ma);
            vb += (b[i] - mb) * (b[i] - mb);
        }

        return cov / Math.Sqrt(va * vb);
    }

    // The model on its own, given the feature rows (z-scored, as the issue's StandardScaler preprocessing left
    // them) and asked for the value after each held-out row.
    private static (double[] Predicted, double[] Actual) FitAndPredictRows<T>()
    {
        var ops = AiDotNet.Tensors.Helpers.MathHelper.GetNumericOperations<T>();
        var (xs, ys) = Ar1WithLagFeatures();
        int train = N - Test;

        var mean = new double[2];
        var std = new double[2];
        for (int c = 0; c < 2; c++)
        {
            var col = Enumerable.Range(0, train).Select(i => xs[i, c]).ToArray();
            mean[c] = col.Average();
            std[c] = Std(col);
        }

        Matrix<T> Rows(int from, int count)
        {
            var m = new Matrix<T>(count, 2);
            for (int i = 0; i < count; i++)
                for (int c = 0; c < 2; c++)
                    m[i, c] = ops.FromDouble((xs[from + i, c] - mean[c]) / std[c]);
            return m;
        }

        var y = new Vector<T>(train);
        for (int i = 0; i < train; i++) y[i] = ops.FromDouble(ys[i]);

        var model = new DLinearModel<T>(new DLinearOptions<T> { LookbackWindow = 16, Epochs = 20, LearningRate = 0.01 });
        model.Train(Rows(0, train), y);

        var pred = model.Predict(Rows(train, Test));
        var predicted = new double[Test];
        var actual = new double[Test];
        for (int i = 0; i < Test; i++)
        {
            predicted[i] = ops.ToDouble(pred[i]);
            actual[i] = ys[train + i];
        }

        return (predicted, actual);
    }

    private static void AssertTracksTheTarget(double[] predicted, double[] actual)
    {
        Assert.All(predicted, p => Assert.False(double.IsNaN(p) || double.IsInfinity(p), $"non-finite prediction {p}"));

        // Before the fix every prediction was the same value (std 0). The best linear forecast of an AR(1) with
        // phi 0.8 from its lags has std ~0.8 of the target's.
        double predStd = Std(predicted);
        double actualStd = Std(actual);
        Assert.True(predStd > 0.25 * actualStd,
            $"predictions collapsed: std {predStd:G4} vs target std {actualStd:G4}; first {predicted[0]:G6}");
        double corr = Correlation(predicted, actual);
        Assert.True(corr > 0.5, $"predictions do not track the target: correlation {corr:F3}");
    }

    [Fact]
    public void Float_feature_rows_with_small_spread_target_do_not_predict_a_constant()
    {
        var (predicted, actual) = FitAndPredictRows<float>();
        AssertTracksTheTarget(predicted, actual);
    }

    [Fact]
    public void Double_feature_rows_with_small_spread_target_do_not_predict_a_constant()
    {
        var (predicted, actual) = FitAndPredictRows<double>();
        AssertTracksTheTarget(predicted, actual);
    }

    [Fact(Timeout = 180000)]
    public async Task Builder_forecast_with_feature_preprocessing_stays_in_the_target_range()
    {
        // The issue's facade repro. Predict(matrix) on a time-series model is a horizon forecast that continues the
        // training target, so it decays towards the mean; before the fix it was 26.28 in double and 0 in float for
        // a target of std 0.007.
        var (xs, ys) = Ar1WithLagFeatures();
        int train = N - Test;
        var x = new Matrix<float>(train, 2);
        var y = new Vector<float>(train);
        for (int i = 0; i < train; i++)
        {
            x[i, 0] = (float)xs[i, 0];
            x[i, 1] = (float)xs[i, 1];
            y[i] = (float)ys[i];
        }

        var result = await new AiModelBuilder<float, Matrix<float>, Vector<float>>()
            .ConfigureModel(new DLinearModel<float>(new DLinearOptions<float> { LookbackWindow = 16, Epochs = 20 }))
            .ConfigureDataLoader(new InMemoryDataLoader<float, Matrix<float>, Vector<float>>(x, y))
            .ConfigurePreprocessing(new StandardScaler<float>())
            .BuildAsync();

        var forecast = result.Predict(new Matrix<float>(Test, 2));
        double bound = 5.0 * Std(ys);
        Assert.All(Enumerable.Range(0, forecast.Length), i =>
            Assert.True(!float.IsNaN(forecast[i]) && Math.Abs(forecast[i]) < bound,
                $"forecast[{i}] = {forecast[i]} is outside +/-{bound:G3}"));
        Assert.True(forecast.Distinct().Count() > 1, $"every forecast is {forecast[0]}");
    }

    [Fact]
    public void Fitted_scalers_and_geometry_survive_serialize_and_deserialize()
    {
        // A series around 50: forecasts made with the identity scaler (the state a reload used to come back with)
        // are far from those of the trained model.
        const int n = 160;
        var x = new Matrix<double>(n, 1);
        var y = new Vector<double>(n);
        for (int i = 0; i < n; i++)
        {
            x[i, 0] = i;
            y[i] = 50.0 + (5.0 * Math.Sin(2.0 * Math.PI * i / 12.0));
        }

        var model = new DLinearModel<double>(new DLinearOptions<double> { LookbackWindow = 12, MovingAverageKernel = 7, Epochs = 10 });
        model.Train(x, y);

        var windows = new Matrix<double>(3, 12);
        for (int r = 0; r < 3; r++)
            for (int c = 0; c < 12; c++)
                windows[r, c] = y[n - 12 - r + c - 3];
        var before = model.Predict(windows);

        // Restored into a DEFAULT-options instance, as a saved AiModelResult is: the geometry must come from the bytes.
        var restored = new DLinearModel<double>();
        restored.Deserialize(model.Serialize());
        var after = restored.Predict(windows);

        for (int i = 0; i < before.Length; i++)
        {
            Assert.True(Math.Abs(before[i] - 50.0) < 10.0, $"trained forecast {before[i]} is not near the series");
            Assert.Equal(before[i], after[i], 9);
        }
    }

    [Fact]
    public void Saved_geometry_is_the_fitted_geometry_not_later_option_changes()
    {
        // The model keeps the caller's options object; changing it after training must not change what is saved.
        const int n = 160;
        var x = new Matrix<double>(n, 1);
        var y = new Vector<double>(n);
        for (int i = 0; i < n; i++)
        {
            x[i, 0] = i;
            y[i] = 50.0 + (5.0 * Math.Sin(2.0 * Math.PI * i / 12.0));
        }

        var options = new DLinearOptions<double> { LookbackWindow = 12, MovingAverageKernel = 7, Epochs = 10 };
        var model = new DLinearModel<double>(options);
        model.Train(x, y);

        var windows = new Matrix<double>(3, 12);
        for (int r = 0; r < 3; r++)
            for (int c = 0; c < 12; c++)
                windows[r, c] = y[n - 12 - r + c - 3];
        var before = model.Predict(windows);

        options.MovingAverageKernel = 1;
        options.LookbackWindow = 4;
        var restored = new DLinearModel<double>();
        restored.Deserialize(model.Serialize());
        var after = restored.Predict(windows);

        for (int i = 0; i < before.Length; i++)
            Assert.Equal(before[i], after[i], 9);
    }

    // Trains on the two lag-feature rows with LookbackWindow = 2, optionally behind leading columns the window
    // discards and with every value multiplied by scale, and predicts the held-out rows divided by scale.
    private static double[] FitAndPredictWindowedRows(int leadingColumns, double leadingValue, double scale)
    {
        var (xs, ys) = Ar1WithLagFeatures();
        int train = N - Test;
        int cols = leadingColumns + 2;

        Matrix<double> Rows(int from, int count)
        {
            var m = new Matrix<double>(count, cols);
            for (int i = 0; i < count; i++)
            {
                for (int c = 0; c < leadingColumns; c++)
                    m[i, c] = (i % 2 == 0 ? 1.0 : -1.0) * leadingValue;
                m[i, leadingColumns] = xs[from + i, 0] * scale;
                m[i, leadingColumns + 1] = xs[from + i, 1] * scale;
            }

            return m;
        }

        var y = new Vector<double>(train);
        for (int i = 0; i < train; i++) y[i] = ys[i] * scale;

        var model = new DLinearModel<double>(new DLinearOptions<double> { LookbackWindow = 2, MovingAverageKernel = 1, Epochs = 20, Seed = 42 });
        model.Train(Rows(0, train), y);
        var pred = model.Predict(Rows(train, Test));
        return Enumerable.Range(0, Test).Select(i => pred[i] / scale).ToArray();
    }

    [Fact]
    public void Columns_the_window_discards_do_not_change_the_input_scale()
    {
        // Leading columns of +/-1e308 used to enter the input mean and deviation, which then scaled the two
        // retained columns to nothing, and the forecast was constant.
        var plain = FitAndPredictWindowedRows(0, 0.0, 1.0);
        var withDiscarded = FitAndPredictWindowedRows(2, 1e308, 1.0);

        var actual = Ar1WithLagFeatures().Y.Skip(N - Test).ToArray();
        Assert.True(Std(plain) > 0.25 * Std(actual), $"baseline forecast collapsed: std {Std(plain):G4}");
        for (int i = 0; i < Test; i++)
            Assert.Equal(plain[i], withDiscarded[i], 12);
    }

    [Fact]
    public void Retained_values_near_double_max_do_not_overflow_the_scaler()
    {
        // 180 rows of values ~1e306 sum past double.MaxValue; the scaler must still be finite and the forecast,
        // brought back to the original units, must match the forecast of the same data at its own scale.
        var plain = FitAndPredictWindowedRows(0, 0.0, 1.0);
        var predicted = FitAndPredictWindowedRows(0, 0.0, 1e306 / 0.03);
        var actual = Ar1WithLagFeatures().Y.Skip(N - Test).ToArray();
        Assert.True(Std(predicted) > 0.25 * Std(actual), $"forecast collapsed: std {Std(predicted):G4}");
        for (int i = 0; i < Test; i++)
            Assert.True(Math.Abs(plain[i] - predicted[i]) <= 1e-9 * Math.Max(1e-12, Math.Abs(plain[i])) + 1e-12,
                $"forecast[{i}] {predicted[i]:G17} differs from the unscaled forecast {plain[i]:G17}");
    }

    [Fact(Timeout = 180000)]
    public async Task Model_built_with_target_scaling_reloads_and_predicts_the_same()
    {
        var (xs, ys) = Ar1WithLagFeatures();
        var x = new Matrix<double>(N, 2);
        var y = new Vector<double>(N);
        for (int i = 0; i < N; i++)
        {
            x[i, 0] = xs[i, 0];
            x[i, 1] = xs[i, 1];
            y[i] = ys[i];
        }

        var result = await new AiModelBuilder<double, Matrix<double>, Vector<double>>()
            .ConfigureModel(new DLinearModel<double>(new DLinearOptions<double> { LookbackWindow = 16, Epochs = 20 }))
            .ConfigureDataLoader(new InMemoryDataLoader<double, Matrix<double>, Vector<double>>(x, y))
            .ConfigurePreprocessing(new StandardScaler<double>())
            .ConfigureTargetScaling()
            .BuildAsync();

        var probe = new Matrix<double>(5, 2);
        for (int i = 0; i < 5; i++)
        {
            probe[i, 0] = xs[N - 5 + i, 0];
            probe[i, 1] = xs[N - 5 + i, 1];
        }

        var before = result.Predict(probe);

        var restored = new AiModelResult<double, Matrix<double>, Vector<double>>();
        restored.Deserialize(result.Serialize());
        Assert.True(restored.PreprocessingInfo?.IsTargetFitted == true, "target scaler came back unfitted");
        var after = restored.Predict(probe);

        Assert.Equal(before.Length, after.Length);
        for (int i = 0; i < before.Length; i++)
            Assert.Equal(before[i], after[i], 9);
    }

    [Fact]
    public void Checkpoint_with_the_legacy_shared_scaler_keys_restores_both_scalers()
    {
        // Before the scaler split, DLinear kept ONE scaler in _scaleMean/_scaleStd, persisted by the generated state
        // as "DLinearModel._scaleMean"/"DLinearModel._scaleStd". Such a checkpoint must reload with that scaler on
        // both the rows and the targets, not with the identity scaler.
        const int n = 160;
        var x = new Matrix<double>(n, 1);
        var y = new Vector<double>(n);
        for (int i = 0; i < n; i++)
        {
            x[i, 0] = i;
            y[i] = 50.0 + (5.0 * Math.Sin(2.0 * Math.PI * i / 12.0));
        }

        var model = new DLinearModel<double>(new DLinearOptions<double> { LookbackWindow = 12, MovingAverageKernel = 7, Epochs = 10 });
        model.Train(x, y);

        // The old model applied one shared scaler: give the trained model exactly that.
        var flags = System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic;
        var modelType = typeof(DLinearModel<double>);
        void SetField(string name, double value) =>
            (modelType.GetField(name, flags) ?? throw new InvalidOperationException($"{name} is gone.")).SetValue(model, value);
        SetField("_xMean", 50.0);
        SetField("_yMean", 50.0);
        SetField("_xStd", 3.5);
        SetField("_yStd", 3.5);

        var windows = new Matrix<double>(3, 12);
        for (int r = 0; r < 3; r++)
            for (int c = 0; c < 12; c++)
                windows[r, c] = y[n - 12 - r + c - 3];
        var before = model.Predict(windows);

        // Write the payload as the old model did: the legacy keys, and none of the split scaler keys.
        var state = (AiDotNet.Models.ModelStateRegistry<double>)(typeof(TimeSeriesModelBase<double>)
            .GetProperty("DeclaredState", flags)?.GetValue(model)
            ?? throw new InvalidOperationException("TimeSeriesModelBase.DeclaredState is gone."));
        var entries = (System.Collections.IEnumerable)(typeof(AiDotNet.Models.ModelStateRegistry<double>)
            .GetField("_entries", flags)?.GetValue(state)
            ?? throw new InvalidOperationException("ModelStateRegistry no longer keeps an _entries list."));
        var legacyNames = new[] { "DLinearModel._scaleMean", "DLinearModel._scaleStd" };
        var splitNames = new[] { "DLinearModel._xMean", "DLinearModel._xStd", "DLinearModel._yMean", "DLinearModel._yStd" };
        var toggled = new List<(object Entry, bool ReadOnly)>();
        foreach (var entry in entries)
        {
            var name = (string?)entry.GetType().GetField("Name")?.GetValue(entry);
            if (name is null) continue;
            if (Array.IndexOf(legacyNames, name) >= 0) toggled.Add((entry, false));
            else if (Array.IndexOf(splitNames, name) >= 0) toggled.Add((entry, true));
        }
        Assert.Equal(6, toggled.Count);
        var readOnlyField = toggled[0].Entry.GetType().GetField("ReadOnly")
            ?? throw new InvalidOperationException("Entry.ReadOnly is gone.");
        byte[] legacyPayload;
        foreach (var (entry, readOnly) in toggled) readOnlyField.SetValue(entry, readOnly);
        try
        {
            legacyPayload = model.Serialize();
        }
        finally
        {
            foreach (var (entry, readOnly) in toggled) readOnlyField.SetValue(entry, !readOnly);
        }

        var restored = new DLinearModel<double>();
        restored.Deserialize(legacyPayload);
        var after = restored.Predict(windows);

        for (int i = 0; i < before.Length; i++)
            Assert.Equal(before[i], after[i], 9);

        // New checkpoints keep writing the split keys and never the legacy ones.
        Assert.Equal(0, Occurrences(model.Serialize(), System.Text.Encoding.UTF8.GetBytes("DLinearModel._scaleMean")));
    }

    private static int Occurrences(byte[] haystack, byte[] needle)
    {
        int count = 0;
        for (int i = 0; i + needle.Length <= haystack.Length; i++)
        {
            int j = 0;
            while (j < needle.Length && haystack[i + j] == needle[j]) j++;
            if (j == needle.Length) count++;
        }
        return count;
    }
}
