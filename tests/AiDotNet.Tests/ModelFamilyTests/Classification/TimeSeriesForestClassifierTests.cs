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
}
