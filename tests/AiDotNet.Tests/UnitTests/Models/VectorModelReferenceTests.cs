using System;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.DecompositionMethods.MatrixDecomposition;
using AiDotNet.LossFunctions;
using AiDotNet.Models;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Models;

/// <summary>
/// Reference behaviour for <see cref="VectorModel{T}"/> and the <see cref="ModelBase{T, TInput, TOutput}"/>
/// serialization it inherits, pinned where the engine-op conversion (#2490) fixed a wrong result.
/// </summary>
public class VectorModelReferenceTests
{
    [Fact]
    public void SerializeDeserialize_Half_RoundTripsCoefficients()
    {
        // Half is not IConvertible, so the former Convert.ToDouble serialization threw InvalidCastException.
        var coefficients = new Vector<Half>(new[] { (Half)1.5, (Half)(-2.25), (Half)0.125 });
        using var source = new VectorModel<Half>(coefficients);

        byte[] payload = source.Serialize();
        using var restored = new VectorModel<Half>(new Vector<Half>(3));
        restored.Deserialize(payload);

        Assert.Equal(3, restored.Coefficients.Length);
        Assert.Equal((Half)1.5, restored.Coefficients[0]);
        Assert.Equal((Half)(-2.25), restored.Coefficients[1]);
        Assert.Equal((Half)0.125, restored.Coefficients[2]);
    }

    [Fact]
    public async Task GetPartialDependenceAsync_OnePointGrid_IsTheGridStart()
    {
        // The grid spans [-1, 1]; a one-point grid is its start, -1 (the former i / (n - 1) step gave 0 / 0 = NaN).
        using var model = new VectorModel<double>(new Vector<double>(new[] { 2.0, 3.0 }));

        var pd = await model.GetPartialDependenceAsync(new Vector<int>(new[] { 1 }), gridResolution: 1);

        Assert.Equal(-1.0, pd.GridValues[1][0]);
        Assert.Equal(1, pd.PartialDependenceValues.Columns);
        Assert.Equal(-3.0, pd.PartialDependenceValues[0, 0], 1e-12);
    }

    [Fact]
    public void Train_Half_SumsBeyondHalfRange_FitsTheLine()
    {
        // 64 rows alternating x = 1024 and 1026 with y = 2x. The column sums (65600 and 131200) overflow Half
        // (65504), so summing before dividing by the count made the means infinite; the fit is slope 2, intercept 0.
        const int rows = 64;
        var x = new Matrix<Half>(rows, 1);
        var y = new Vector<Half>(rows);
        for (int i = 0; i < rows; i++)
        {
            double value = i % 2 == 0 ? 1024 : 1026;
            x[i, 0] = (Half)value;
            y[i] = (Half)(2 * value);
        }

        using var model = new VectorModel<Half>(new Vector<Half>(1));
        model.Train(x, y);

        Assert.Equal(2.0, (double)model.Coefficients[0], 1e-3);
        Assert.Equal(0.0, (double)model.Intercept, 1e-3);
    }

    [Fact]
    public void ComputeGradients_Half_SumsBeyondHalfRange_AreFinite()
    {
        // 64 rows of x = 1024 predicting 1024 against a target of 1004. The MSE gradient is 2 * 20 / 64 = 0.625 per
        // row, so dL/dw = X^T g = 40960 and dL/db = 40, both representable in Half (max 65504). Summing the
        // peak-normalized rows without the 1/n gives 64 * 1024 = 65536, which overflows Half, so the sums must be
        // taken over rows divided by n and the n restored afterwards.
        const int rows = 64;
        var x = new Matrix<Half>(rows, 1);
        var target = new Vector<Half>(rows);
        for (int i = 0; i < rows; i++)
        {
            x[i, 0] = (Half)1024;
            target[i] = (Half)1004;
        }

        using var model = new VectorModel<Half>(new Vector<Half>(new[] { (Half)1 }));

        var gradients = model.ComputeGradients(x, target);

        Assert.Equal(2, gradients.Length);
        Assert.Equal(40960.0, (double)gradients[0], 64.0);
        Assert.Equal(40.0, (double)gradients[1], 0.05);
    }

    [Fact]
    public void ComputeGradients_Half_SmallGradientsSurviveTheAverage()
    {
        // 8192 rows of x = 1 predicting 0 against a target of -1. The MSE gradient is 2 * 1 / 8192 = 2^-12 per row,
        // so X^T g = 8192 * 2^-12 = 2 (the gradient of mean((Xw + b - y)^2) = 2 * mean(r)). Dividing each row's
        // 2^-12 by 8192 before normalizing gives 2^-25, which is 0 in Half, so the whole gradient came back as 0.
        const int rows = 8192;
        var x = new Matrix<Half>(rows, 1);
        var target = new Vector<Half>(rows);
        for (int i = 0; i < rows; i++)
        {
            x[i, 0] = (Half)1;
            target[i] = (Half)(-1);
        }

        using var model = new VectorModel<Half>(new Vector<Half>(new[] { (Half)0 }));

        var gradients = model.ComputeGradients(x, target);

        double expected = 2.0;
        Assert.Equal(2, gradients.Length);
        Assert.Equal(expected, (double)gradients[0], expected * 0.02);
        Assert.Equal(expected, (double)gradients[1], expected * 0.02);
    }

    [Fact]
    public void Train_Half_SingularValueBelowHalfPrecision_IsTruncated()
    {
        // X = [diag(1, 1e-4); -diag(1, 1e-4)] has orthogonal, already-centred columns, so its singular values are
        // known exactly: sqrt(2) and sqrt(2) * 1e-4. X^T X = diag(2, 2e-8) is singular in Half (2e-8 rounds to
        // 0), so training takes the SVD path. The numpy/LAPACK cutoff max(m, n) * eps * sigma_max = 4 * 2^-10 *
        // sqrt(2) = 5.5e-3 drops sigma_2, so the fit is the rank-1 minimum-norm solution (1, 0). A 1e-12
        // tolerance rounds to 0 in Half and keeps sigma_2, which fits y = x1 + x2 exactly as (1, 1).
        var x = new Matrix<Half>(new[,]
        {
            { (Half)1, (Half)0 },
            { (Half)0, (Half)1e-4 },
            { (Half)(-1), (Half)0 },
            { (Half)0, (Half)(-1e-4) }
        });
        var y = new Vector<Half>(new[] { (Half)1, (Half)1e-4, (Half)(-1), (Half)(-1e-4) });

        // Precondition: the engine resolves sigma_2 as non-zero and below the cutoff, so the result depends
        // only on the tolerance, not on SVD rounding.
        var singular = new SvdDecomposition<Half>(x).S;
        double sigma1 = Math.Max((double)singular[0], (double)singular[1]);
        double sigma2 = Math.Min((double)singular[0], (double)singular[1]);
        Assert.True(sigma2 > 0, "sigma_2 must be non-zero for the fixture to discriminate.");
        Assert.True(sigma2 < 4 * (1.0 / 1024) * sigma1, "sigma_2 must be below the eps(T) cutoff.");

        using var model = new VectorModel<Half>(new Vector<Half>(2));
        model.Train(x, y);

        Assert.Equal(1.0, (double)model.Coefficients[0], 1e-2);
        Assert.Equal(0.0, (double)model.Coefficients[1], 1e-2);
    }

    // L = sum(predicted * 2^-15): every row's prediction gradient is 2^-15 (exact in Half), independent of n.
    private sealed class ScaledSumLoss : LossFunctionBase<Half>
    {
        private static readonly Half Scale = (Half)Math.Pow(2, -15);

        public override Half CalculateLoss(Vector<Half> predicted, Vector<Half> actual)
            => Engine.TensorSum(Engine.TensorMultiplyScalar(Tensor<Half>.FromVector(predicted), Scale));

        public override Tensor<Half> ComputeTapeLoss(Tensor<Half> predicted, Tensor<Half> target)
            => Engine.ReduceSum(
                Engine.TensorMultiplyScalar(predicted, Scale), Enumerable.Range(0, predicted.Shape.Length).ToArray(),
                keepDims: false);
    }

    [Theory]
    [InlineData(8192, 0.25)]   // finite-count control: n = 8192 is representable in Half
    [InlineData(65536, 2.0)]   // n = 65,536 is +inf in Half
    public void ComputeGradients_Half_RowCountBeyondHalfRange_IsFinite(int rows, double expected)
    {
        // One feature equal to 1 and finite prediction gradients 2^-15 per row, so dL/dw = dL/db = n * 2^-15
        // (0.25 and 2, both exact in Half). Rescaling by the row count converted n to Half, which is +inf at
        // 65,536 rows: the scaled rows became 0 and restoring the scale computed 0 * inf = NaN.
        var x = new Matrix<Half>(rows, 1);
        var target = new Vector<Half>(rows);
        for (int i = 0; i < rows; i++) x[i, 0] = (Half)1;

        using var model = new VectorModel<Half>(new Vector<Half>(new[] { (Half)0 }));

        var gradients = model.ComputeGradients(x, target, new ScaledSumLoss());

        Assert.Equal(2, gradients.Length);
        Assert.Equal(expected, (double)gradients[0], 1e-12);
        Assert.Equal(expected, (double)gradients[1], 1e-12);

        // The gradient step keeps the parameters finite.
        model.ApplyGradients(gradients, (Half)1);
        Assert.Equal(-expected, (double)model.Coefficients[0], 1e-12);
        Assert.Equal(-expected, (double)model.Intercept, 1e-12);
    }
}
