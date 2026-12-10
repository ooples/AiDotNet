using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.TimeSeries;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.TimeSeries;

public class GARCHModelTests : TimeSeriesModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new GARCHModel<double>();

    public override string? Reference => "GARCH(1,1) Gaussian maximum likelihood, constant mean (scipy.optimize)";

    // GARCH(1,1) on the residuals of a constant mean: the mean model is ARIMA(0,0,0) with an intercept and no
    // seasonal part, whose fit is the training mean.
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(TimeSeriesReferenceFixture.ReferenceCase reference)
        => new GARCHModel<double>(new GARCHModelOptions<double>
        {
            ARCHOrder = 1,
            GARCHOrder = 1,
            MeanModel = new ARIMAModel<double>(new ARIMAOptions<double>
            {
                P = 0, D = 0, Q = 0, SeasonalP = 0, SeasonalD = 0, SeasonalQ = 0,
                AutoDetectSeasonality = false, FitIntercept = true,
            }),
        });

    protected override IReadOnlyDictionary<string, double[]> ReferenceOutputs(
        IFullModel<double, Matrix<double>, Vector<double>> model, TimeSeriesReferenceFixture.ReferenceCase reference)
    {
        double[] train = reference.Train;
        var x = new Matrix<double>(train.Length, 1);
        for (int i = 0; i < train.Length; i++) x[i, 0] = i;
        var y = new Vector<double>(train);
        model.Train(x, y);
        var garch = (GARCHModel<double>)model;
        return new Dictionary<string, double[]>
        {
            ["forecast"] = garch.Forecast(y, reference.Horizon).ToArray(),
            ["variance"] = garch.ForecastVariance(reference.Horizon).ToArray(),
        };
    }

    protected override IReadOnlyDictionary<string, double> FittedParameters(IFullModel<double, Matrix<double>, Vector<double>> model)
        => new Dictionary<string, double>
        {
            ["omega"] = MetadataValues(model, "Omega")[0],
            ["alpha.L1"] = MetadataValues(model, "Alpha")[0],
            ["beta.L1"] = MetadataValues(model, "Beta")[0],
        };
}
