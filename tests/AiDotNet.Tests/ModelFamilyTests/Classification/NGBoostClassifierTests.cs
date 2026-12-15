using AiDotNet.Interfaces;
using AiDotNet.Classification.Boosting;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;

namespace AiDotNet.Tests.ModelFamilyTests.Classification;

public class NGBoostClassifierTests : ClassificationModelTestBase
{
    protected override string Reference => "ngboost.NGBClassifier(Dist=ngboost.distns.k_categorical(3), n_estimators=500, learning_rate=0.01, minibatch_frac=0.5, verbose=False)";

    protected override IFullModel<double, Matrix<double>, Vector<double>> CreateModel()
        => new NGBoostClassifier<double>();

    [Xunit.Fact]
    public void LineSearch_HugeFiniteDirection_StillFindsAStep()
    {
        // One row of class 0 at even logits, moved by a finite direction whose squares overflow (1e160² > MaxValue).
        // The step improves the score, so a usable scale exists; the norm used to overflow to infinity and the
        // round was dropped.
        var fitted = new[] { 0.0, 1e160, 1e160 };
        double scale = NGBoostClassifier<double>.LineSearch(fitted, new double[3], new[] { 0 }, 3);

        Xunit.Assert.True(scale > 0 && !double.IsInfinity(scale), $"scale {scale}");
    }

    [Xunit.Fact]
    public void LineSearch_NonFiniteDirection_ReturnsNoStep()
    {
        // No scale makes an infinite direction finite; the search must end and report no step.
        var fitted = new[] { 0.0, double.PositiveInfinity, 1.0 };
        Xunit.Assert.Equal(0.0, NGBoostClassifier<double>.LineSearch(fitted, new double[3], new[] { 0 }, 3));
    }
}
