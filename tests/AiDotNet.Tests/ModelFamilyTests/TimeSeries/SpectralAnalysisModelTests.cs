using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.TimeSeries;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.TimeSeries;

public class SpectralAnalysisModelTests : TimeSeriesModelTestBase
{
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new SpectralAnalysisModel<double>();

    // SpectralAnalysis is a frequency-domain tool, not a time-domain forecaster
    protected override bool IsForecastingModel => false;
    protected override bool CanCaptureTrend => false;

    public override string? Reference => "scipy.signal.periodogram(window='boxcar', detrend='constant')";

    // scipy's periodogram: no taper (boxcar), nfft = the series' length (no zero padding), fs = 1, one-sided
    // density scaling. The model's defaults (Hann window, 512 points) are a different, equally standard estimate.
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel(TimeSeriesReferenceFixture.ReferenceCase reference)
        => new SpectralAnalysisModel<double>(new SpectralAnalysisOptions<double>
        {
            UseWindowFunction = false,
            NFFT = reference.Train.Length,
            SamplingRate = 1.0,
        });

    protected override IReadOnlyDictionary<string, double[]> ReferenceOutputs(
        IFullModel<double, Matrix<double>, Vector<double>> model, TimeSeriesReferenceFixture.ReferenceCase reference)
    {
        double[] series = reference.Train;
        var x = new Matrix<double>(series.Length, 1);
        for (int i = 0; i < series.Length; i++) x[i, 0] = i;
        model.Train(x, new Vector<double>(series));
        var spectral = (SpectralAnalysisModel<double>)model;
        return new Dictionary<string, double[]>
        {
            ["frequencies"] = spectral.GetFrequencies().ToArray(),
            ["power"] = spectral.GetPeriodogram().ToArray(),
        };
    }
}
