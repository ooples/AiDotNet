using System;
using AiDotNet.Preprocessing.Encoders;
using AiDotNet.Preprocessing.FeatureGeneration;
using AiDotNet.Preprocessing.PowerTransforms;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Performance;

/// <summary>
/// Regression tests for the PR #3153 review (group B: encoders, feature generation, power transforms). Each test
/// compares the direct CPU path against the reference tensor path (forced by an active <c>GradientTape</c>) and,
/// where the value is easy to state, against a hand-computed expectation.
/// </summary>
public class PR3153ReviewBRegressionTests
{
    private static Matrix<double> MD(double[,] values) => new Matrix<double>(values);

    private static Matrix<float> MF(float[,] values) => new Matrix<float>(values);

    private static Matrix<double> RefD(Func<Matrix<double>> run)
    {
        using (new GradientTape<double>())
        {
            return run();
        }
    }

    private static Matrix<float> RefF(Func<Matrix<float>> run)
    {
        using (new GradientTape<float>())
        {
            return run();
        }
    }

    private static void AssertSame(Matrix<double> expected, Matrix<double> actual, double relTol = 0.0)
    {
        Assert.Equal(expected.Rows, actual.Rows);
        Assert.Equal(expected.Columns, actual.Columns);
        for (int i = 0; i < expected.Rows; i++)
        {
            for (int j = 0; j < expected.Columns; j++)
            {
                double e = expected[i, j];
                double a = actual[i, j];
                if (double.IsNaN(e) || double.IsNaN(a))
                {
                    Assert.True(double.IsNaN(e) && double.IsNaN(a), $"[{i},{j}] expected {e}, actual {a}");
                    continue;
                }
                double tol = relTol * Math.Max(1.0, Math.Max(Math.Abs(e), Math.Abs(a)));
                Assert.True(Math.Abs(e - a) <= tol, $"[{i},{j}] expected {e:R}, actual {a:R}");
            }
        }
    }

    private static void AssertSame(Matrix<float> expected, Matrix<float> actual, float relTol = 0f)
    {
        Assert.Equal(expected.Rows, actual.Rows);
        Assert.Equal(expected.Columns, actual.Columns);
        for (int i = 0; i < expected.Rows; i++)
        {
            for (int j = 0; j < expected.Columns; j++)
            {
                float e = expected[i, j];
                float a = actual[i, j];
                if (float.IsNaN(e) || float.IsNaN(a))
                {
                    Assert.True(float.IsNaN(e) && float.IsNaN(a), $"[{i},{j}] expected {e}, actual {a}");
                    continue;
                }
                float tol = relTol * Math.Max(1f, Math.Max(Math.Abs(e), Math.Abs(a)));
                Assert.True(Math.Abs(e - a) <= tol, $"[{i},{j}] expected {e:R}, actual {a:R}");
            }
        }
    }

    // #20: a NaN-first fitted table [NaN, 1] made the plain binary search land on the NaN midpoint and miss 1,
    // and an early NaN rejection made the fitted NaN category unknown.
    [Fact]
    public void BaseNEncoder_NaNFittedCategory_MatchesReference()
    {
        var fit = MD(new double[,] { { double.NaN }, { 1 }, { 1 }, { double.NaN } });
        var x = MD(new double[,] { { 1 }, { double.NaN }, { 5 } });
        var fast = new BaseNEncoder<double>(2);
        fast.Fit(fit);
        var got = fast.Transform(x);
        var reference = RefD(() => { var e = new BaseNEncoder<double>(2); e.Fit(fit); return e.Transform(x); });
        AssertSame(reference, got);
        // codes: unknown 0, NaN 1, 1 -> 2; two binary digits, most significant first
        AssertSame(MD(new double[,] { { 1, 0 }, { 0, 1 }, { 0, 0 } }), got);

        var fitF = MF(new float[,] { { float.NaN }, { 1 }, { 1 }, { float.NaN } });
        var xF = MF(new float[,] { { 1 }, { float.NaN }, { 5 } });
        var fastF = new BaseNEncoder<float>(2);
        fastF.Fit(fitF);
        var gotF = fastF.Transform(xF);
        var referenceF = RefF(() => { var e = new BaseNEncoder<float>(2); e.Fit(fitF); return e.Transform(xF); });
        AssertSame(referenceF, gotF);
    }

    [Fact]
    public void OneHotAndLabelEncoders_NaNFittedCategory_MatchReference()
    {
        var fit = MD(new double[,] { { double.NaN }, { 1 }, { 3 }, { double.NaN } });
        var x = MD(new double[,] { { 3 }, { double.NaN }, { 1 } });

        var oneHot = new OneHotEncoder<double>();
        oneHot.Fit(fit);
        var gotOneHot = oneHot.Transform(x);
        AssertSame(RefD(() => { var e = new OneHotEncoder<double>(); e.Fit(fit); return e.Transform(x); }), gotOneHot);
        AssertSame(MD(new double[,] { { 0, 0, 1 }, { 1, 0, 0 }, { 0, 1, 0 } }), gotOneHot);

        var label = new LabelEncoder<double>();
        label.Fit(fit);
        var gotLabel = label.Transform(x);
        AssertSame(RefD(() => { var e = new LabelEncoder<double>(); e.Fit(fit); return e.Transform(x); }), gotLabel);
        AssertSame(MD(new double[,] { { 2 }, { 0 }, { 1 } }), gotLabel);

        var fitF = MF(new float[,] { { float.NaN }, { 1 }, { 3 }, { float.NaN } });
        var xF = MF(new float[,] { { 3 }, { float.NaN }, { 7 } });
        var labelF = new LabelEncoder<float>();
        labelF.Fit(fitF);
        AssertSame(RefF(() => { var e = new LabelEncoder<float>(); e.Fit(fitF); return e.Transform(xF); }), labelF.Transform(xF));
    }

    [Fact]
    public void TargetEncoder_NaNCategory_UsesSharedCategoryMap_MatchesReference()
    {
        var fit = MD(new double[,] { { double.NaN }, { 1 }, { double.NaN }, { 2 } });
        var y = new Vector<double>(new[] { 4.0, 1.0, 6.0, 3.0 });
        var x = MD(new double[,] { { double.NaN }, { 2 }, { 9 } });

        var fast = new TargetEncoder<double>(smoothing: 0.5);
        fast.Fit(fit, y);
        var got = fast.Transform(x);
        var reference = RefD(() => { var e = new TargetEncoder<double>(smoothing: 0.5); e.Fit(fit, y); return e.Transform(x); });
        AssertSame(reference, got, 1e-12);
    }

    // #26: repeated NaN keys were counted as separate singleton categories in the typed fits.
    [Fact]
    public void SupervisedEncoders_RepeatedNaNKeys_AggregateAsOneCategory()
    {
        var fit = MD(new double[,] { { double.NaN }, { double.NaN }, { double.NaN }, { 1 }, { 1 }, { 1 } });
        var y = new Vector<double>(new[] { 0.0, 1.0, 0.0, 1.0, 1.0, 0.0 });
        var x = MD(new double[,] { { double.NaN }, { 1 } });

        var loo = new LeaveOneOutEncoder<double>();
        loo.Fit(fit, y);
        AssertSame(RefD(() => { var e = new LeaveOneOutEncoder<double>(); e.Fit(fit, y); return e.Transform(x); }), loo.Transform(x), 1e-12);

        var js = new JamesSteinEncoder<double>();
        js.Fit(fit, y);
        AssertSame(RefD(() => { var e = new JamesSteinEncoder<double>(); e.Fit(fit, y); return e.Transform(x); }), js.Transform(x), 1e-12);

        var fitF = MF(new float[,] { { float.NaN }, { float.NaN }, { float.NaN }, { 1 }, { 1 }, { 1 } });
        var yF = new Vector<float>(new[] { 0f, 1f, 0f, 1f, 1f, 0f });
        var xF = MF(new float[,] { { float.NaN }, { 1 } });
        var looF = new LeaveOneOutEncoder<float>();
        looF.Fit(fitF, yF);
        AssertSame(RefF(() => { var e = new LeaveOneOutEncoder<float>(); e.Fit(fitF, yF); return e.Transform(xF); }), looF.Transform(xF), 1e-6f);
    }

    // #22: [NaN, NaN, 1] packed a failed lookup (-1) as a category index and mixed the target histories.
    [Fact]
    public void CatBoostEncoder_OrderedFitTransform_NaNCategory_MatchesReference()
    {
        var fit = MD(new double[,] { { double.NaN }, { double.NaN }, { 1 } });
        var y = new Vector<double>(new[] { 0.0, 0.0, 3.0 });

        var fast = new CatBoostEncoder<double>(randomState: 7);
        var got = fast.FitTransform(fit, y);
        var reference = RefD(() => new CatBoostEncoder<double>(randomState: 7).FitTransform(fit, y));
        AssertSame(reference, got, 1e-12);

        var fitF = MF(new float[,] { { float.NaN }, { float.NaN }, { 1 } });
        var yF = new Vector<float>(new[] { 0f, 0f, 3f });
        var gotF = new CatBoostEncoder<float>(randomState: 7).FitTransform(fitF, yF);
        var referenceF = RefF(() => new CatBoostEncoder<float>(randomState: 7).FitTransform(fitF, yF));
        AssertSame(referenceF, gotF, 1e-6f);
    }

    // #24: squaring deviations of 1e155 overflowed the global standard deviation to infinity.
    [Fact]
    public void JamesSteinEncoder_HugeTargets_KeepsFiniteScaledStd()
    {
        var fit = MD(new double[,] { { 1 }, { 1 }, { 1 }, { 2 }, { 2 }, { 2 } });
        var y = new Vector<double>(new[] { -1e155, -1e155, -1e155, 1e155, 1e155, 1e155 });
        var x = MD(new double[,] { { 1 }, { 2 } });

        var fast = new JamesSteinEncoder<double>();
        fast.Fit(fit, y);
        var got = fast.Transform(x);
        var reference = RefD(() => { var e = new JamesSteinEncoder<double>(); e.Fit(fit, y); return e.Transform(x); });
        AssertSame(reference, got, 1e-12);
        Assert.True(Math.Abs(got[0, 0]) < 0.9e155, $"expected partial shrinkage, got {got[0, 0]:R}");
    }

    // #25: unselected columns beyond the fitted table must pass through without touching it.
    [Fact]
    public void LabelEncoder_UnselectedExtraColumn_PassesThrough()
    {
        var fit = MD(new double[,] { { 1 }, { 2 } });
        var x = MD(new double[,] { { 2, 9 }, { 1, 8 } });
        var fast = new LabelEncoder<double>(new[] { 0 });
        fast.Fit(fit);
        var got = fast.Transform(x);
        var reference = RefD(() => { var e = new LabelEncoder<double>(new[] { 0 }); e.Fit(fit); return e.Transform(x); });
        AssertSame(reference, got);
        AssertSame(MD(new double[,] { { 1, 9 }, { 0, 8 } }), got);

        var inv = fast.InverseTransform(got);
        AssertSame(x, inv);
    }

    // #21: a matrix narrower than the fitted layout must not reach the unchecked kernels; it gets whatever the
    // checked reference path gives (the same exception, or the same result).
    [Fact]
    public void FittedLayoutEncoders_NarrowInput_BehaveLikeReference()
    {
        var fit = MD(new double[,] { { 1, 2, 3 }, { 2, 3, 4 } });
        var narrow = MD(new double[,] { { 1, 2 }, { 2, 3 } });

        AssertSameOutcome(
            () => { var e = new BaseNEncoder<double>(2); e.Fit(fit); return e.Transform(narrow); });
        AssertSameOutcome(
            () => { var e = new BinaryEncoder<double>(); e.Fit(fit); return e.Transform(narrow); });
        AssertSameOutcome(
            () => { var e = new OneHotEncoder<double>(); e.Fit(fit); return e.Transform(narrow); });
    }

    private static void AssertSameOutcome(Func<Matrix<double>> run)
    {
        Matrix<double>? fastResult = null;
        Matrix<double>? refResult = null;
        var fastError = Record.Exception(() => { fastResult = run(); });
        var refError = Record.Exception(() => { refResult = RefD(run); });
        if (refError is not null)
        {
            Assert.NotNull(fastError);
            Assert.Equal(refError.GetType(), fastError!.GetType());
            return;
        }

        Assert.Null(fastError);
        AssertSame(refResult!, fastResult!);
    }

    // #23: the bucket layout follows the selection captured at fit, not a later edit of ColumnIndices.
    [Fact]
    public void HashingEncoder_SelectionEditedAfterFit_KeepsFittedLayout()
    {
        var data = MD(new double[,] { { 1, 10 }, { 2, 20 }, { 3, 30 } });
        var selection = new[] { 0 };
        var fast = new HashingEncoder<double>(4, true, selection);
        fast.Fit(data);
        var before = fast.Transform(data);
        Assert.Equal(5, before.Columns);

        selection[0] = 1;
        AssertSame(before, fast.Transform(data));
        AssertSame(before, RefD(() => fast.Transform(data)));
        Assert.Equal(new[] { "x0_hash0", "x0_hash1", "x0_hash2", "x0_hash3", "x1" }, fast.GetFeatureNamesOut());
    }

    // #27: an edited category vector changes the block width; the typed kernels must not use the stale layout.
    [Fact]
    public void OneHotEncoder_EditedCategories_MatchesReference()
    {
        var fit = MD(new double[,] { { 1 }, { 2 }, { 3 } });
        var x = MD(new double[,] { { 4 }, { 1 } });
        var fast = new OneHotEncoder<double>();
        fast.Fit(fit);
        fast.Categories![0] = new Vector<double>(new[] { 1.0, 2.0, 3.0, 4.0 });
        var got = fast.Transform(x);
        var reference = RefD(() => fast.Transform(x));
        AssertSame(reference, got);
        AssertSame(MD(new double[,] { { 0, 0, 0, 1 }, { 1, 0, 0, 0 } }), got);
    }

    // #28: OrdinalEncoder sorts NaN last; a NaN value must still find its configured ordinal.
    [Fact]
    public void OrdinalEncoder_NaNCategory_ReturnsFittedOrdinal()
    {
        var order = new System.Collections.Generic.List<Vector<double>> { new Vector<double>(new[] { 7.0, double.NaN, 7.0 }) };
        var fit = MD(new double[,] { { 7 }, { double.NaN } });
        var x = MD(new double[,] { { 7 }, { double.NaN } });
        var fast = new OrdinalEncoder<double>(order);
        fast.Fit(fit);
        var got = fast.Transform(x);
        var reference = RefD(() => { var e = new OrdinalEncoder<double>(order); e.Fit(fit); return e.Transform(x); });
        AssertSame(reference, got);
        AssertSame(MD(new double[,] { { 2 }, { 1 } }), got);

        var orderF = new System.Collections.Generic.List<Vector<float>> { new Vector<float>(new[] { 7f, float.NaN, 7f }) };
        var xF = MF(new float[,] { { 7 }, { float.NaN } });
        var fastF = new OrdinalEncoder<float>(orderF);
        fastF.Fit(xF);
        AssertSame(MF(new float[,] { { 2 }, { 1 } }), fastF.Transform(xF));
    }

    // #29: the float fit compares counts with the threshold rounded to float, as the tensor fit does.
    [Fact]
    public void TargetEncoderFloat_MinSamplesLeafRoundsToFloat()
    {
        var fit = MF(new float[,] { { 0 }, { 1 } });
        var y = new Vector<float>(new[] { 0f, 2f });
        var fast = new TargetEncoder<float>(smoothing: 0, minSamplesLeaf: 1.00000001);
        fast.Fit(fit, y);
        var got = fast.Transform(fit);
        var reference = RefF(() => { var e = new TargetEncoder<float>(smoothing: 0, minSamplesLeaf: 1.00000001); e.Fit(fit, y); return e.Transform(fit); });
        AssertSame(reference, got);
        AssertSame(MF(new float[,] { { 0 }, { 2 } }), got);
    }

    // #30 / #31: edits to the live InteractionPairs list.
    [Fact]
    public void InteractionFeatures_EditedPairs_SizedFromSnapshotAndValidated()
    {
        var data = MD(new double[,] { { 1, 2, 3 }, { 4, 5, 6 } });
        var fast = new InteractionFeatures<double>();
        fast.Fit(data);
        fast.InteractionPairs!.Add((0, 0));
        var got = fast.Transform(data);
        Assert.Equal(7, got.Columns);
        AssertSame(RefD(() => fast.Transform(data)), got);
        Assert.Equal(16.0, got[1, 6]);

        fast.InteractionPairs![0] = (0, 5);
        Assert.Throws<ArgumentOutOfRangeException>(() => fast.Transform(data));
    }

    // #32: a transform width different from the fitted feature count keeps the generic behaviour.
    [Fact]
    public void PolynomialFeatures_WidthDiffersFromFit_MatchesReference()
    {
        var fit = MD(new double[,] { { 1 }, { 2 } });
        var x = MD(new double[,] { { 3, 7 }, { 5, 11 } });
        var fast = new PolynomialFeatures<double>(degree: 1);
        fast.Fit(fit);
        var got = fast.Transform(x);
        AssertSame(RefD(() => fast.Transform(x)), got);
        AssertSame(MD(new double[,] { { 1, 3 }, { 1, 5 } }), got);
    }

    // #33: powers from degree four are repeated multiplications rounded in the element type.
    [Fact]
    public void PolynomialFeatures_HighDegreeFloat_BitExactWithReference()
    {
        var x = MF(new float[,] { { 1.09f, 0.7f }, { -1.3f, 2.1f } });
        var fast = new PolynomialFeatures<float>(degree: 5);
        fast.Fit(x);
        var got = fast.Transform(x);
        AssertSame(RefF(() => fast.Transform(x)), got);

        float v = 1.09f;
        float expected = v * v;
        expected *= v;
        expected *= v;
        Assert.Equal(expected, got[0, Array.IndexOf(fast.GetFeatureNamesOut(), "x0^4")]);

        var xd = MD(new double[,] { { 1.09, 0.7 }, { -1.3, 2.1 } });
        var fastD = new PolynomialFeatures<double>(degree: 6);
        fastD.Fit(xd);
        AssertSame(RefD(() => fastD.Transform(xd)), fastD.Transform(xd));
    }

    // #45: float stages are rounded to float as in the tensor path (1 + 2^-25 is 1f).
    [Fact]
    public void PowerTransformerFloat_RoundsIntermediatesToFloat()
    {
        var fit = MF(new float[,] { { 0 }, { 0 }, { 0 }, { 0 } });
        float tiny = (float)Math.Pow(2, -25);
        var x = MF(new float[,] { { tiny } });
        var fast = new PowerTransformer<float>(PowerTransformMethod.YeoJohnson, standardize: false);
        fast.Fit(fit);
        var got = fast.Transform(x);
        var reference = RefF(() => { var e = new PowerTransformer<float>(PowerTransformMethod.YeoJohnson, standardize: false); e.Fit(fit); return e.Transform(x); });
        AssertSame(reference, got);
        Assert.Equal(0f, got[0, 0]);
    }

    // #46: the float inverse interpolates against float-rounded reference knots.
    [Fact]
    public void QuantileTransformerFloat_InverseHitsFloatKnot()
    {
        var fit = MF(new float[,] { { 0 }, { 1 }, { 100000000 }, { 200000000 } });
        var x = MF(new float[,] { { 1 } });
        var fast = new QuantileTransformer<float>(OutputDistributionType.Uniform, nQuantiles: 10);
        fast.Fit(fit);
        var forward = fast.Transform(x);
        var back = fast.InverseTransform(forward);

        Matrix<float> refBack = RefF(() =>
        {
            var e = new QuantileTransformer<float>(OutputDistributionType.Uniform, nQuantiles: 10);
            e.Fit(fit);
            return e.InverseTransform(e.Transform(x));
        });
        AssertSame(refBack, back, 1e-6f);
        Assert.True(Math.Abs(back[0, 0] - 1f) < 1e-3f, $"expected ~1, got {back[0, 0]:R}");
    }
}
