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
}
