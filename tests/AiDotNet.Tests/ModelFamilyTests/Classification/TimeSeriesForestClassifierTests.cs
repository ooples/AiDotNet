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

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateReferenceModel()
        => new TimeSeriesForestClassifier<double>(new AiDotNet.Models.Options.TimeSeriesForestOptions<double> { NumTrees = 200 });
}
