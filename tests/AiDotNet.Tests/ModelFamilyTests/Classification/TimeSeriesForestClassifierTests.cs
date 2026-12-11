using AiDotNet.Interfaces;
using AiDotNet.Classification.TimeSeries;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Classification;

public class TimeSeriesForestClassifierTests : ClassificationModelTestBase
{
    protected override string Reference => "sktime.classification.interval_based.TimeSeriesForestClassifier(n_estimators=200)";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new TimeSeriesForestClassifier<double>();

    // AiDotNet's documented defaults keep intervals between 5% and 50% of the series; sktime (and Deng et al. 2013)
    // allow any interval of at least 3 points, so the reference check sets those bounds explicitly.
    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel()
        => new TimeSeriesForestClassifier<double>(new AiDotNet.Models.Options.TimeSeriesForestOptions<double>
        {
            MinIntervalFraction = 0.0,
            MaxIntervalFraction = 1.0,
            MinIntervalLength = 3
        });
}
