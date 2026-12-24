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
        options.WeeklySeasonality = false;
        options.Seasonalities.Add(new ProphetSeasonality { Name = "six", Period = 6, FourierOrder = 2 });
        options.Seasonalities.Add(new ProphetSeasonality { Name = "eight", Period = 8, FourierOrder = 2 });
        options.EnableAnomalyDetection = false;
        options.UncertaintySamples = 0;
        CheckForecast(model, () => options.Seasonalities.ForEach(season => season.FourierOrder = 1));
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
        // Prophet simulates intervals independently of the fitted anomaly threshold.
        options.EnableAnomalyDetection = false;
        options.UncertaintySamples = 32;
        model.Train(x, y);
        Assert.Equal(Count, model.PredictWithIntervals(x).Predictions.Length);
        options.EnableAnomalyDetection = true;
        Assert.Throws<InvalidOperationException>(() => model.GetAnomalyThreshold());

        model.Train(x, y);
        Assert.True(model.GetAnomalyThreshold() > 0);
        model.SetAnomalyThreshold(0);
        Assert.Equal(0d, model.GetAnomalyThreshold());
        Assert.Equal(Count, model.DetectAnomalies(x, y).Length);

        options.EnableAnomalyDetection = false;
        options.UncertaintySamples = 0;
        model.Train(x, y);
        options.EnableAnomalyDetection = true;
        Assert.Throws<InvalidOperationException>(() => model.GetAnomalyThreshold());
        Assert.Throws<InvalidOperationException>(() => model.DetectAnomalies(x, y));
        Assert.Throws<InvalidOperationException>(() => model.DetectAnomaliesDetailed(x, y));
        Assert.Throws<InvalidOperationException>(() => model.PredictWithIntervals(x));
        options.UncertaintySamples = 32;
        var bounds = model.PredictWithIntervals(x);
        Assert.Equal(Count, bounds.LowerBound.Length);
        Assert.Equal(Count, bounds.UpperBound.Length);

        var restored = new ProphetModel<double, Matrix<double>, Vector<double>>();
        restored.Deserialize(model.Serialize());
        Assert.Equal(model.Predict(x).ToArray(), restored.Predict(x).ToArray());
        Assert.Throws<InvalidOperationException>(() => restored.GetAnomalyThreshold());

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
        options.WeeklySeasonality = false;
        options.Seasonalities.Add(new ProphetSeasonality { Name = "seven", Period = 7, FourierOrder = 2 });
        options.Seasonalities.Add(new ProphetSeasonality { Name = "eleven", Period = 11, FourierOrder = 2 });
        var history = Observations();
        var future = Times(Count, 5);
        model.Train(Times(0, Count), history);
        double[] predicted = model.Predict(future).ToArray();
        Assert.NotEqual(predicted[0], predicted[1]);

        options.Seasonalities.ForEach(season => season.FourierOrder = 1);
        Assert.Equal(predicted, model.Predict(future).ToArray());
        Assert.Equal(new[] { "seven (2)", "eleven (2)" },
            Assert.IsType<string[]>(model.GetModelMetadata().AdditionalInfo["Seasonalities"]));

        model.Train(Times(0, Count), history);
        Assert.Equal(new[] { "seven (1)", "eleven (1)" },
            Assert.IsType<string[]>(model.GetModelMetadata().AdditionalInfo["Seasonalities"]));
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
}
