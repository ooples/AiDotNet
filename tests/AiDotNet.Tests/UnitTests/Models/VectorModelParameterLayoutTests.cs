using AiDotNet.LossFunctions;
using AiDotNet.Models;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Models;

/// <summary>
/// Regression tests for issue #2976 on <see cref="VectorModel{T}"/>: one flat parameter order
/// (<c>[coefficients..., intercept]</c>, scikit-learn's <c>coef_</c> then <c>intercept_</c>) across
/// GetParameters / SetParameters / WithParameters / ComputeGradients / ApplyGradients, and a gradient that is
/// the exact gradient of the reported loss (no second division by the row count).
/// </summary>
public class VectorModelParameterLayoutTests
{
    private static Matrix<double> Row(params double[] values)
    {
        var m = new Matrix<double>(1, values.Length);
        for (int j = 0; j < values.Length; j++) m[0, j] = values[j];
        return m;
    }

    [Fact]
    public void WithParametersOfGetParameters_IsTheSameModel()
    {
        // Issue repro: w = [2, -1, 0.5], b = 3, x = [1, 0, 0] predicts 5. GetParameters returned [3, 2, -1, 0.5]
        // (intercept first) while WithParameters read [w..., b], so the copy predicted 3.5.
        using var model = new VectorModel<double>(new Vector<double>(new[] { 2.0, -1.0, 0.5 }));
        model.ApplyGradients(new Vector<double>(new[] { 0.0, 0.0, 0.0, -3.0 }), 1.0);
        var x = Row(1.0, 0.0, 0.0);

        var parameters = model.GetParameters();
        Assert.Equal(new[] { 2.0, -1.0, 0.5, 3.0 }, parameters.ToArray());
        Assert.Equal(5.0, model.Predict(x)[0], 12);

        using var copy = (VectorModel<double>)model.WithParameters(parameters);
        Assert.Equal(5.0, copy.Predict(x)[0], 12);
        Assert.Equal(3.0, copy.Intercept, 12);

        // The gradient uses the same [w..., b] layout: r = 5, n = 1 => dL/dw = 2 r x = [10, 0, 0], dL/db = 2 r = 10.
        var gradient = model.ComputeGradients(x, new Vector<double>(new[] { 0.0 }), new MeanSquaredErrorLoss<double>());
        Assert.Equal(new[] { 10.0, 0.0, 0.0, 10.0 }, gradient.ToArray());
    }

    [Fact]
    public void SetParameters_ReadsCoefficientsThenIntercept()
    {
        using var model = new VectorModel<double>(new Vector<double>(new[] { 0.0, 0.0, 0.0 }));

        model.SetParameters(new Vector<double>(new[] { 1.0, 2.0, 3.0, 4.0 }));

        Assert.Equal(new[] { 1.0, 2.0, 3.0 }, model.Coefficients.ToArray());
        Assert.Equal(4.0, model.Intercept, 12);
        Assert.Equal(new[] { 1.0, 2.0, 3.0, 4.0 }, model.GetParameters().ToArray());
    }

    [Fact]
    public void ComputeGradients_IsTheAnalyticGradientOfTheMeanSquaredError()
    {
        // X = [[1, 2], [3, -1], [0, 1]], w = [1, -1], b = 0.5, y = [0, 1, 2]
        // residuals r = Xw + b - y = [-0.5, 3.5, -2.5]
        // d/dw mean(r^2) = (2/3) X^T r = (2/3) [10, -7] = [20/3, -14/3];  d/db = (2/3) sum(r) = 1/3.
        // The old code divided by n = 3 again and returned a third of this.
        var x = new Matrix<double>(new double[,] { { 1, 2 }, { 3, -1 }, { 0, 1 } });
        var y = new Vector<double>(new[] { 0.0, 1.0, 2.0 });
        using var model = new VectorModel<double>(new Vector<double>(new[] { 1.0, -1.0 }));
        model.ApplyGradients(new Vector<double>(new[] { 0.0, 0.0, -0.5 }), 1.0);

        var gradient = model.ComputeGradients(x, y, new MeanSquaredErrorLoss<double>());

        Assert.Equal(3, gradient.Length);
        Assert.Equal(20.0 / 3.0, gradient[0], 12);
        Assert.Equal(-14.0 / 3.0, gradient[1], 12);
        Assert.Equal(1.0 / 3.0, gradient[2], 12);
    }

    // A checkpoint as written before the parameter layout was versioned: magic, type name, count, then the
    // parameters as doubles in the legacy [intercept, coefficients...] order, and no layout entry.
    private static byte[] LegacyCheckpoint(double intercept, double[] coefficients, bool emptyStateBlock = false)
    {
        using var stream = new System.IO.MemoryStream();
        using (var writer = new System.IO.BinaryWriter(stream, System.Text.Encoding.UTF8, leaveOpen: true))
        {
            writer.Write(unchecked((int)0xA1D00DE1));
            writer.Write(typeof(VectorModel<double>).FullName ?? "");
            writer.Write(coefficients.Length + 1);
            writer.Write(intercept);
            foreach (double c in coefficients) writer.Write(c);
            // Releases that already wrote the declared-state block, before VectorModel declared any state, ended the
            // payload with that block's entry count: zero.
            if (emptyStateBlock) writer.Write(0);
        }

        return stream.ToArray();
    }

    [Fact]
    public void LegacyCheckpointWithItsEmptyStateBlock_LoadsWithInterceptAndCoefficientsInPlace()
    {
        using var model = new VectorModel<double>(new Vector<double>(0));
        model.Deserialize(LegacyCheckpoint(3.0, new[] { 2.0, -1.0, 0.5 }, emptyStateBlock: true));

        Assert.Equal(new[] { 2.0, -1.0, 0.5 }, model.Coefficients.ToArray());
        Assert.Equal(3.0, model.Intercept, 12);
        Assert.Equal(5.0, model.Predict(Row(1.0, 0.0, 0.0))[0], 12);
    }

    [Fact]
    public void CheckpointFromANewerLayout_IsRefused()
    {
        using var model = new VectorModel<double>(new Vector<double>(new[] { 2.0, -1.0, 0.5 }));
        byte[] payload = WithLayoutVersion(model.Serialize(), 2);

        using var reloaded = new VectorModel<double>(new Vector<double>(0));
        var error = Assert.Throws<System.IO.InvalidDataException>(() => reloaded.Deserialize(payload));
        Assert.Contains("layout version 2", error.Message);
    }

    // Rewrites the layout entry of a current payload: header, parameters, then the name-framed state block.
    private static byte[] WithLayoutVersion(byte[] current, int version)
    {
        using var input = new System.IO.BinaryReader(new System.IO.MemoryStream(current));
        using var stream = new System.IO.MemoryStream();
        using (var writer = new System.IO.BinaryWriter(stream, System.Text.Encoding.UTF8, leaveOpen: true))
        {
            writer.Write(input.ReadInt32());
            writer.Write(input.ReadString());
            int count = input.ReadInt32();
            writer.Write(count);
            for (int i = 0; i < count; i++) writer.Write(input.ReadDouble());

            int entries = input.ReadInt32();
            writer.Write(entries);
            bool rewritten = false;
            for (int i = 0; i < entries; i++)
            {
                string name = input.ReadString();
                int length = input.ReadInt32();
                byte[] bytes = input.ReadBytes(length);
                if (name == "VectorModel.$parameterLayout")
                {
                    bytes = System.BitConverter.GetBytes(version);
                    rewritten = true;
                }

                writer.Write(name);
                writer.Write(bytes.Length);
                writer.Write(bytes);
            }

            Assert.True(rewritten, "the payload carries no parameter layout entry");
        }

        return stream.ToArray();
    }

    [Fact]
    public void LegacyCheckpoint_LoadsWithInterceptAndCoefficientsInPlace()
    {
        // Saved by the old layout [b, w...] with w = [2, -1, 0.5], b = 3: must load as that model, not as
        // w = [3, 2, -1], b = 0.5.
        using var model = new VectorModel<double>(new Vector<double>(0));
        model.Deserialize(LegacyCheckpoint(3.0, new[] { 2.0, -1.0, 0.5 }));

        Assert.Equal(new[] { 2.0, -1.0, 0.5 }, model.Coefficients.ToArray());
        Assert.Equal(3.0, model.Intercept, 12);
        Assert.Equal(5.0, model.Predict(Row(1.0, 0.0, 0.0))[0], 12);

        // Re-saving writes the current layout, and that round trip is exact.
        using var reloaded = new VectorModel<double>(new Vector<double>(0));
        reloaded.Deserialize(model.Serialize());
        Assert.Equal(new[] { 2.0, -1.0, 0.5 }, reloaded.Coefficients.ToArray());
        Assert.Equal(3.0, reloaded.Intercept, 12);
    }

    [Fact]
    public void CurrentCheckpoint_RoundTripsWithoutRemapping()
    {
        using var model = new VectorModel<double>(new Vector<double>(new[] { 2.0, -1.0, 0.5 }));
        model.ApplyGradients(new Vector<double>(new[] { 0.0, 0.0, 0.0, -3.0 }), 1.0);

        using var reloaded = new VectorModel<double>(new Vector<double>(0));
        reloaded.Deserialize(model.Serialize());
        Assert.Equal(new[] { 2.0, -1.0, 0.5 }, reloaded.Coefficients.ToArray());
        Assert.Equal(3.0, reloaded.Intercept, 12);
    }
}
