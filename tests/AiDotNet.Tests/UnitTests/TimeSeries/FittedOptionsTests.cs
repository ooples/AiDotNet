using System;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TimeSeries;
using Xunit;

namespace AiDotNet.Tests.UnitTests.TimeSeries;

public class FittedOptionsTests
{
    private static void CheckForecast(TimeSeriesModelBase<double> model, Action changeOptions)
    {
        var x = new Matrix<double>(48, 1);
        var y = new Vector<double>(48);
        for (int i = 0; i < y.Length; i++)
        {
            x[i, 0] = i;
            y[i] = 4 + 0.1 * i + Math.Sin(i * Math.PI / 3) + Math.Cos(i * Math.PI / 4);
        }
        model.Train(x, y);
        var future = new Matrix<double>(4, 1);
        for (int i = 0; i < future.Rows; i++) future[i, 0] = y.Length + i;
        var before = model.Predict(future).ToArray();
        changeOptions();
        Assert.Equal(before, model.Predict(future).ToArray());
    }

    [Fact]
    public void BayesianTrendUsesTheFittedStateLayout()
    {
        var model = new BayesianStructuralTimeSeriesModel<double>();
        var options = (BayesianStructuralTimeSeriesOptions<double>)model.GetOptions();
        options.IncludeTrend = false;
        CheckForecast(model, () => options.IncludeTrend = true);
    }

    [Fact]
    public void NeuralArimaUsesTheFittedDifferencingOrder()
    {
        var model = new NeuralNetworkARIMAModel<double>();
        var options = (NeuralNetworkARIMAOptions<double>)model.GetOptions();
        options.DifferencingOrder = 0;
        options.TrainingEpochs = 2;
        CheckForecast(model, () => options.DifferencingOrder = 1);
    }

    [Fact]
    public void ProphetKeepsFittedHarmonicsAndRequiresATrainedThreshold()
    {
        var model = new ProphetModel<double, Matrix<double>, Vector<double>>();
        var options = (ProphetOptions<double, Matrix<double>, Vector<double>>)model.GetOptions();
        options.SeasonalPeriods = new() { 6, 8 };
        options.FourierOrder = 2;
        options.EnableAnomalyDetection = false;
        options.ComputePredictionIntervals = false;
        CheckForecast(model, () => options.FourierOrder = 1);
        options.EnableAnomalyDetection = true;
        Assert.Throws<InvalidOperationException>(() => model.GetAnomalyThreshold());
    }

    private sealed class ArimaProbe : ARIMAModel<double>
    {
        public ARIMAModel<double> CreateCopyTarget() => (ARIMAModel<double>)CreateInstance();
    }

    [Fact]
    public void ArimaCopyTargetHasIndependentOptions()
    {
        var model = new ArimaProbe();
        var options = (ARIMAOptions<double>)model.GetOptions();
        options.LagOrder = 4;
        var copy = (ARIMAOptions<double>)model.CreateCopyTarget().GetOptions();
        Assert.Equal(4, copy.LagOrder);
        copy.LagOrder = 7;
        Assert.Equal(4, options.LagOrder);
    }

    [Fact]
    public void ArimaRequiresATrainedThreshold()
    {
        var model = new ARIMAModel<double>();
        var options = (ARIMAOptions<double>)model.GetOptions();
        options.EnableAnomalyDetection = false;
        CheckForecast(model, () => options.EnableAnomalyDetection = true);
        Assert.Throws<InvalidOperationException>(() => model.DetectAnomalies(new Vector<double>(12)));
    }

    private const int Count = 42;

    private static Matrix<double> Times(int start, int rows)
    {
        var times = new Matrix<double>(rows, 1);
        for (int t = 0; t < rows; t++) times[t, 0] = start + t;
        return times;
    }

    private static Vector<double> Observations()
    {
        var data = new Vector<double>(Count);
        for (int t = 0; t < Count; t++)
        {
            data[t] = 10 + 0.1 * t + 2 * Math.Sin(4 * Math.PI * t / 7) + Math.Cos(2 * Math.PI * t / 11);
        }
        return data;
    }

    [Fact]
    public void Arima_AnomalyDetectionRequiresThresholdFromLatestFit()
    {
        var model = new ARIMAModel<double>();
        var options = Assert.IsType<ARIMAOptions<double>>(model.GetOptions());
        options.P = 1;
        options.D = options.Q = 0;
        options.AutoDetectSeasonality = false;
        options.MaxIterations = 10;
        var x = Times(0, Count);
        var y = Observations();
        options.EnableAnomalyDetection = true;
        model.Train(x, y);
        model.SetAnomalyThreshold(0);
        Assert.Equal(0d, model.GetAnomalyThreshold());
        Assert.NotEmpty(model.DetectAnomalies(y));

        options.EnableAnomalyDetection = false;
        model.Train(x, y);
        options.EnableAnomalyDetection = true;
        Assert.Throws<InvalidOperationException>(() => model.GetAnomalyThreshold());
        Assert.Throws<InvalidOperationException>(() => model.DetectAnomalies(y));
        Assert.Throws<InvalidOperationException>(() => model.DetectAnomaliesDetailed(y));

        model.SetAnomalyThreshold(0);
        model.Reset();
        Assert.Throws<InvalidOperationException>(() => model.GetAnomalyThreshold());
    }

    [Fact]
    public void Arima_RestoresTheFittedThresholdWithTheModel()
    {
        var model = new ARIMAModel<double>(new ARIMAOptions<double> { EnableAnomalyDetection = true });
        var y = Observations();
        model.Train(Times(0, Count), y);
        Assert.True(model.GetAnomalyThreshold() > 0);
        var restored = new ARIMAModel<double>();
        restored.Deserialize(model.Serialize());
        Assert.Equal(model.GetAnomalyThreshold(), restored.GetAnomalyThreshold());
        Assert.Equal(model.DetectAnomalies(y), restored.DetectAnomalies(y));
    }

    [Fact]
    public void Prophet_AnomalyDetectionRequiresResidualStatisticsFromLatestFit()
    {
        var model = new ProphetModel<double, Matrix<double>, Vector<double>>();
        var options = Assert.IsType<ProphetOptions<double, Matrix<double>, Vector<double>>>(model.GetOptions());
        var x = Times(0, Count);
        var y = Observations();
        options.EnableAnomalyDetection = false;
        options.ComputePredictionIntervals = true;
        model.Train(x, y);
        options.EnableAnomalyDetection = true;
        Assert.True(model.GetAnomalyThreshold() > 0);
        model.SetAnomalyThreshold(0);
        Assert.Equal(0d, model.GetAnomalyThreshold());
        Assert.Equal(Count, model.DetectAnomalies(x, y).Length);

        options.EnableAnomalyDetection = false;
        options.ComputePredictionIntervals = false;
        model.Train(x, y);
        options.EnableAnomalyDetection = true;
        Assert.Throws<InvalidOperationException>(() => model.GetAnomalyThreshold());
        Assert.Throws<InvalidOperationException>(() => model.DetectAnomalies(x, y));
        Assert.Throws<InvalidOperationException>(() => model.DetectAnomaliesDetailed(x, y));
        Assert.Throws<InvalidOperationException>(() => model.PredictWithIntervals(x));

        model.Train(x, y);
        Assert.Equal(Count, model.DetectAnomalies(x, y).Length);
        model.Reset();
        Assert.Throws<InvalidOperationException>(() => model.GetAnomalyThreshold());
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void StructuralModel_PreservesFittedSlopeAndSeasonalVarianceLayout(bool includeTrend)
    {
        var model = new BayesianStructuralTimeSeriesModel<double>();
        var options = Assert.IsType<BayesianStructuralTimeSeriesOptions<double>>(model.GetOptions());
        options.IncludeTrend = includeTrend;
        options.SeasonalPeriods.Add(7);
        options.MaxIterations = 3;
        var history = Observations();
        var future = Times(Count, 5);
        model.Train(Times(0, Count), history);
        double[] predicted = model.Predict(future).ToArray();
        double[] forecast = model.Forecast(history, 5).ToArray();

        options.IncludeTrend = !includeTrend;
        Assert.Equal(predicted, model.Predict(future).ToArray());
        Assert.Equal(forecast, model.Forecast(history, 5).ToArray());
        Assert.Equal(includeTrend, model.GetModelMetadata().AdditionalInfo["IncludeTrend"]);

        options.SeasonalPeriods.Add(11);
        model.Train(Times(0, Count), history);
        Assert.Equal(!includeTrend, model.GetModelMetadata().AdditionalInfo["IncludeTrend"]);
    }

    [Theory]
    [InlineData(0, 1)]
    [InlineData(1, 2)]
    public void HybridArima_ForecastsUseTheFittedDifferencingOrder(int fitted, int requested)
    {
        var model = new NeuralNetworkARIMAModel<double>();
        var options = Assert.IsType<NeuralNetworkARIMAOptions<double>>(model.GetOptions());
        options.TrainingEpochs = 0;
        options.DifferencingOrder = fitted;
        var history = Observations();
        var future = Times(Count, 5);
        model.Train(Times(0, Count), history);
        double[] predicted = model.Predict(future).ToArray();
        double[] forecast = model.Forecast(history, 5).ToArray();

        options.DifferencingOrder = requested;
        Assert.Equal(predicted, model.Predict(future).ToArray());
        Assert.Equal(forecast, model.Forecast(history, 5).ToArray());
        Assert.Equal(fitted, model.GetModelMetadata().AdditionalInfo["Differencing"]);

        model.Train(Times(0, Count), history);
        Assert.Equal(requested, model.GetModelMetadata().AdditionalInfo["Differencing"]);
    }

    [Fact]
    public void Prophet_PreservesHarmonicsAcrossTwoPeriodsUntilRetrained()
    {
        var model = new ProphetModel<double, Matrix<double>, Vector<double>>();
        var options = Assert.IsType<ProphetOptions<double, Matrix<double>, Vector<double>>>(model.GetOptions());
        options.SeasonalPeriods.AddRange(new[] { 7, 11 });
        options.FourierOrder = 2;
        var history = Observations();
        var future = Times(Count, 5);
        model.Train(Times(0, Count), history);
        double[] predicted = model.Predict(future).ToArray();
        Assert.NotEqual(predicted[0], predicted[1]);

        options.FourierOrder = 1;
        Assert.Equal(predicted, model.Predict(future).ToArray());
        Assert.Equal(2, model.GetModelMetadata().AdditionalInfo["FourierOrder"]);

        model.Train(Times(0, Count), history);
        Assert.Equal(1, model.GetModelMetadata().AdditionalInfo["FourierOrder"]);
        Assert.NotEqual(predicted, model.Predict(future).ToArray());
    }

    [Fact]
    public void Clone_DefaultModelsHaveSeparateOptionsIncludingMutableCollections()
    {
        TimeSeriesModelBase<double>[] models =
        {
            new ARIMAModel<double>(),
            new BayesianStructuralTimeSeriesModel<double>(),
            new InterventionAnalysisModel<double>(),
            new MAModel<double>(),
            new STLDecomposition<double>(),
            new TransferFunctionModel<double>(),
            new UnobservedComponentsModel<double, Matrix<double>, Vector<double>>()
        };

        foreach (var model in models)
        {
            var original = Assert.IsAssignableFrom<TimeSeriesRegressionOptions<double>>(model.GetOptions());
            int initial = original.LagOrder;
            var clone = Assert.IsAssignableFrom<TimeSeriesModelBase<double>>(model.Clone());
            var copy = Assert.IsAssignableFrom<TimeSeriesRegressionOptions<double>>(clone.GetOptions());
            Assert.NotSame(original, copy);
            copy.LagOrder = initial + 3;
            Assert.Equal(initial, original.LagOrder);

            if (original is BayesianStructuralTimeSeriesOptions<double> structural)
            {
                var clonedOptions = Assert.IsType<BayesianStructuralTimeSeriesOptions<double>>(copy);
                clonedOptions.SeasonalPeriods.Add(13);
                Assert.DoesNotContain(13, structural.SeasonalPeriods);
            }
        }
    }

    private static TimeSeriesModelBase<double> Fitted(string name, out Action changeOptions, out Func<TimeSeriesModelBase<double>> unfitted)
    {
        TimeSeriesModelBase<double> model;
        switch (name)
        {
            case "ARIMAModel":
                var arima = new ARIMAOptions<double> { P = 1, D = 0, Q = 0, AutoDetectSeasonality = false, MaxIterations = 10, EnableAnomalyDetection = true };
                model = new ARIMAModel<double>(arima);
                changeOptions = () => arima.P = 2;
                unfitted = () => new ARIMAModel<double>(new ARIMAOptions<double> { EnableAnomalyDetection = true });
                break;
            case "ProphetModel":
                static ProphetOptions<double, Matrix<double>, Vector<double>> Seasonal(int order)
                    => new() { FourierOrder = order, SeasonalPeriods = new() { 7, 11 }, EnableAnomalyDetection = true };
                var prophet = Seasonal(2);
                model = new ProphetModel<double, Matrix<double>, Vector<double>>(prophet);
                changeOptions = () => prophet.FourierOrder = 1;
                unfitted = () => new ProphetModel<double, Matrix<double>, Vector<double>>(Seasonal(prophet.FourierOrder));
                break;
            case "NeuralNetworkARIMAModel":
                var hybrid = new NeuralNetworkARIMAOptions<double> { DifferencingOrder = 1, TrainingEpochs = 0 };
                model = new NeuralNetworkARIMAModel<double>(hybrid);
                changeOptions = () => hybrid.DifferencingOrder = 0;
                unfitted = () => new NeuralNetworkARIMAModel<double>(
                    new NeuralNetworkARIMAOptions<double> { DifferencingOrder = hybrid.DifferencingOrder, TrainingEpochs = 0 });
                break;
            default:
                var structural = new BayesianStructuralTimeSeriesOptions<double> { IncludeTrend = true, MaxIterations = 3 };
                model = new BayesianStructuralTimeSeriesModel<double>(structural);
                changeOptions = () => structural.IncludeTrend = false;
                unfitted = () => new BayesianStructuralTimeSeriesModel<double>(
                    new BayesianStructuralTimeSeriesOptions<double> { IncludeTrend = structural.IncludeTrend, MaxIterations = 3 });
                break;
        }

        model.Train(Times(0, Count), Observations());
        return model;
    }

    private static double? Threshold(TimeSeriesModelBase<double> model) => model switch
    {
        ARIMAModel<double> arima => arima.GetAnomalyThreshold(),
        ProphetModel<double, Matrix<double>, Vector<double>> prophet => prophet.GetAnomalyThreshold(),
        _ => null
    };

    private static void AssertSameFit(TimeSeriesModelBase<double> expected, TimeSeriesModelBase<double> actual)
    {
        var future = Times(Count, 5);
        Assert.Equal(expected.Predict(future).ToArray(), actual.Predict(future).ToArray());
        Assert.Equal(Threshold(expected), Threshold(actual));
    }

    [Theory]
    [InlineData("ARIMAModel")]
    [InlineData("ProphetModel")]
    [InlineData("NeuralNetworkARIMAModel")]
    [InlineData("BayesianStructuralTimeSeriesModel")]
    public void LoadedAndClonedModels_KeepTheFit(string name)
    {
        var model = Fitted(name, out var changeOptions, out var unfitted);
        changeOptions();

        var clone = Assert.IsAssignableFrom<TimeSeriesModelBase<double>>(model.Clone());
        AssertSameFit(model, clone);
        if (clone.GetOptions() is ProphetOptions<double, Matrix<double>, Vector<double>> copied) Assert.True(copied.EnableAnomalyDetection);
        var loaded = unfitted();
        loaded.Deserialize(model.Serialize());
        AssertSameFit(model, loaded);

        // Into a model that was fitted with the changed options, which has another layout.
        var other = unfitted();
        other.Train(Times(0, Count), Observations());
        other.Deserialize(model.Serialize());
        AssertSameFit(model, other);
    }

    [Theory]
    [InlineData("ARIMAModel", "_hasAnomalyThreshold")]
    [InlineData("ProphetModel", "_hasAnomalyThreshold", "_fittedFourierOrder")]
    [InlineData("NeuralNetworkARIMAModel", "_fittedDifferencingOrder")]
    [InlineData("BayesianStructuralTimeSeriesModel", "_fittedTrend")]
    public void FilesWrittenBeforeTheFittedSettingsWereSaved_LoadUnchanged(string name, params string[] fields)
    {
        var model = Fitted(name, out _, out var unfitted);
        byte[] file = model.Serialize();
        foreach (string field in fields) RenameEntry(file, $"{name}.{field}");

        var loaded = unfitted();
        loaded.Deserialize(file);
        AssertSameFit(model, loaded);
    }

    // An entry with an unknown name is skipped on loading, which leaves the file as if the entry had never been written.
    private static void RenameEntry(byte[] file, string entry)
    {
        byte[] name = System.Text.Encoding.UTF8.GetBytes(entry);
        int found = 0;
        for (int at = 0; at + name.Length <= file.Length; at++)
        {
            int k = 0;
            while (k < name.Length && file[at + k] == name[k]) k++;
            if (k < name.Length) continue;
            file[at + name.Length - 1] = (byte)'?';
            found++;
        }
        Assert.Equal(1, found);
    }
}
