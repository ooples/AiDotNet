using AiDotNet.Deployment.Optimization.Quantization;
using AiDotNet.Deployment.Optimization.Quantization.Calibration;
using AiDotNet.Deployment.Optimization.Quantization.Strategies;
using AiDotNet.Enums;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tests.UnitTests.Quantization;

/// <summary>
/// Unit tests for the lazy-batched block GPTQ coder and the per-channel activation scale floor.
/// </summary>
public class GptqImprovementsTests
{
    private readonly ITestOutputHelper _output;

    public GptqImprovementsTests(ITestOutputHelper output)
    {
        _output = output;
    }

    private static double[] Gaussian(int n, int seed, double std = 1.0)
    {
        var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(seed);
        var data = new double[n];
        for (int i = 0; i < n; i++)
        {
            double u1 = 1.0 - rng.NextDouble();
            double u2 = rng.NextDouble();
            data[i] = std * Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2 * Math.PI * u2);
        }
        return data;
    }

    /// <summary>Correlated inputs X [samples, cols] (shared latent factors plus per-column scale spread).</summary>
    private static double[] CorrelatedInputs(int samples, int cols, int seed)
    {
        var latent = Gaussian(samples * 8, seed);
        var mix = Gaussian(8 * cols, seed + 1);
        var noise = Gaussian(samples * cols, seed + 2, 0.3);
        var x = new double[samples * cols];
        for (int s = 0; s < samples; s++)
        {
            for (int c = 0; c < cols; c++)
            {
                double v = noise[s * cols + c];
                for (int k = 0; k < 8; k++) v += latent[s * 8 + k] * mix[k * cols + c];
                x[s * cols + c] = v * (1.0 + (c % 7));
            }
        }
        return x;
    }

    /// <summary>H = 2 X^T X.</summary>
    private static double[] Hessian(double[] x, int samples, int cols)
    {
        var h = new double[cols * cols];
        for (int s = 0; s < samples; s++)
        {
            int row = s * cols;
            for (int i = 0; i < cols; i++)
            {
                double xi = x[row + i];
                if (xi == 0) continue;
                for (int j = 0; j < cols; j++) h[i * cols + j] += 2.0 * xi * x[row + j];
            }
        }
        return h;
    }

    /// <summary>Squared output error ||(W - Q) X^T||^2.</summary>
    private static double OutputError(double[] w, double[] q, int rows, int cols, double[] x, int samples)
    {
        double total = 0;
        for (int r = 0; r < rows; r++)
        {
            for (int s = 0; s < samples; s++)
            {
                double d = 0;
                for (int c = 0; c < cols; c++) d += (w[r * cols + c] - q[r * cols + c]) * x[s * cols + c];
                total += d * d;
            }
        }
        return total;
    }

    private static GptqCoderOptions Options(int blockSize, bool actOrder, int groupSize = 64, int bits = 4, bool symmetric = true) => new()
    {
        Bits = bits,
        GroupSize = groupSize,
        Symmetric = symmetric,
        ActOrder = actOrder,
        DampPercent = 0.01,
        BlockSize = blockSize
    };

    [Theory]
    [InlineData(false, true)]
    [InlineData(true, true)]
    [InlineData(true, false)]
    public void Blocked_MatchesUnblocked_WithinFloatingPointTolerance(bool actOrder, bool symmetric)
    {
        const int rows = 16, cols = 300, samples = 400;
        var w = Gaussian(rows * cols, 3, 0.05);
        var x = CorrelatedInputs(samples, cols, 7);
        var h = Hessian(x, samples, cols);

        var blocked = GptqBlockCoder.Quantize(w, rows, cols, h, null, Options(128, actOrder, symmetric: symmetric));
        var unblocked = GptqBlockCoder.Quantize(w, rows, cols, h, null, Options(cols, actOrder, symmetric: symmetric));

        int codeMismatches = 0;
        double maxDiff = 0;
        for (int i = 0; i < w.Length; i++)
        {
            if (blocked.Codes[i] != unblocked.Codes[i]) codeMismatches++;
            maxDiff = Math.Max(maxDiff, Math.Abs(blocked.Dequantized[i] - unblocked.Dequantized[i]));
        }
        double maxScaleDiff = 0;
        for (int i = 0; i < blocked.Scales.Length; i++)
        {
            maxScaleDiff = Math.Max(maxScaleDiff, Math.Abs(blocked.Scales[i] - unblocked.Scales[i]));
        }

        _output.WriteLine($"actOrder={actOrder} symmetric={symmetric}: code mismatches={codeMismatches}, " +
                          $"max |dequant diff|={maxDiff:E3}, max |scale diff|={maxScaleDiff:E3}");
        Assert.Equal(0, codeMismatches);
        Assert.True(maxDiff <= 1e-9, $"max dequantized difference {maxDiff}");
    }

    [Fact]
    public void Decode_OfStoredCodes_EqualsCoderDequantizedWeights()
    {
        const int rows = 8, cols = 200, samples = 300;
        var w = Gaussian(rows * cols, 11, 0.1);
        var x = CorrelatedInputs(samples, cols, 12);
        var codes = GptqBlockCoder.Quantize(w, rows, cols, Hessian(x, samples, cols), null,
            Options(64, actOrder: true, groupSize: 32, bits: 3, symmetric: false));

        var decoded = codes.Decode();
        double maxDiff = 0;
        for (int i = 0; i < decoded.Length; i++) maxDiff = Math.Max(maxDiff, Math.Abs(decoded[i] - codes.Dequantized[i]));
        _output.WriteLine($"max |decode - dequantized| = {maxDiff:E3}");
        Assert.True(maxDiff <= 1e-8, $"max difference {maxDiff}");
        Assert.All(codes.Codes, c => Assert.InRange(c, 0, 7));
    }

    [Fact]
    public void FullHessian_ReducesOutputError_VersusRoundToNearest()
    {
        const int rows = 16, cols = 256, samples = 512;
        var w = Gaussian(rows * cols, 21, 0.05);
        var x = CorrelatedInputs(samples, cols, 22);
        var h = Hessian(x, samples, cols);

        var gptq = GptqBlockCoder.Quantize(w, rows, cols, h, null, Options(128, actOrder: false));
        // Diagonal Hessian: no error propagation, i.e. grouped round-to-nearest with the same scales rule.
        var rtn = GptqBlockCoder.Quantize(w, rows, cols, null, new double[cols].Select(_ => 1.0).ToArray(), Options(128, actOrder: false));

        double gptqError = OutputError(w, gptq.Dequantized, rows, cols, x, samples);
        double rtnError = OutputError(w, rtn.Dequantized, rows, cols, x, samples);
        _output.WriteLine($"output error: GPTQ={gptqError:E4} RTN={rtnError:E4}");
        Assert.True(gptqError < rtnError, $"GPTQ {gptqError} should be below RTN {rtnError}");
    }

    [Fact]
    public void DeadInputColumn_IsZeroed_AndOthersStayFinite()
    {
        const int rows = 4, cols = 32, samples = 64;
        var w = Gaussian(rows * cols, 31, 0.1);
        var x = CorrelatedInputs(samples, cols, 32);
        for (int s = 0; s < samples; s++) x[s * cols + 5] = 0;

        var codes = GptqBlockCoder.Quantize(w, rows, cols, Hessian(x, samples, cols), null, Options(16, actOrder: true, groupSize: 16));
        for (int r = 0; r < rows; r++) Assert.Equal(0.0, codes.Dequantized[r * cols + 5]);
        Assert.All(codes.Dequantized, v => Assert.False(double.IsNaN(v) || double.IsInfinity(v)));
    }

    [Fact]
    public void UpperCholeskyOfInverse_SatisfiesUtU_TimesH_IsIdentity()
    {
        const int cols = 24, samples = 60;
        var h = Hessian(CorrelatedInputs(samples, cols, 41), samples, cols);
        for (int i = 0; i < cols; i++) h[i * cols + i] += 0.01;
        var u = GptqBlockCoder.UpperCholeskyOfInverse(h, cols);

        for (int i = 0; i < cols; i++)
        {
            for (int j = 0; j < i; j++) Assert.Equal(0.0, u[i * cols + j]); // upper triangular
        }

        double maxErr = 0;
        for (int i = 0; i < cols; i++)
        {
            for (int j = 0; j < cols; j++)
            {
                // (U^T U H)[i, j]
                double sum = 0;
                for (int k = 0; k < cols; k++)
                {
                    double utu = 0;
                    for (int m = 0; m < cols; m++) utu += u[m * cols + i] * u[m * cols + k];
                    sum += utu * h[k * cols + j];
                }
                maxErr = Math.Max(maxErr, Math.Abs(sum - (i == j ? 1.0 : 0.0)));
            }
        }
        Assert.True(maxErr < 1e-6, $"max |U^T U H - I| = {maxErr}");
    }

    [Theory]
    [InlineData(0.1)]
    [InlineData(1.2345e-3)]
    [InlineData(3.0517578125e-5)]
    [InlineData(7.1e-7)]
    [InlineData(1234.567)]
    [InlineData(70000.0)]
    public void RoundToHalfPrecision_MatchesSystemHalf(double value)
    {
        double expected = (double)(Half)value;
        if (double.IsInfinity(expected)) expected = 65504.0; // the coder saturates instead of overflowing
        Assert.Equal(expected, GptqBlockCoder.RoundToHalfPrecision(value));
    }

    [Fact]
    public void GroupScales_AreHalfPrecisionValues()
    {
        var w = Gaussian(4 * 64, 51, 0.03);
        var codes = GptqBlockCoder.Quantize(w, 4, 64, null, null, Options(128, actOrder: false, groupSize: 16));
        Assert.All(codes.Scales, s => Assert.Equal((double)(Half)s, s));
    }

    // ---------- activation scale floor ----------

    [Fact]
    public void ActivationScaleFloor_FloorsAtRatioTimesMedian_AndZeroDisables()
    {
        var values = new[] { 0.0, 1.0, 2.0, 3.0, 4.0 };
        var floored = ActivationScaleFloor.Apply(values, 0.1);
        Assert.Equal(0.2, floored[0], 12);
        Assert.Equal(values.Skip(1), floored.Skip(1));
        Assert.Equal(values, ActivationScaleFloor.Apply(values, 0.0));
    }

    [Fact]
    public void SmoothQuant_NeverFiringChannel_HasBoundedErrorWithFloor_AndMuchWorseWithout()
    {
        const int n = 64;
        const int dead = 7;
        var w = Gaussian(n, 61, 0.1);
        w[dead] = 0.1;
        var act = Gaussian(n, 62).Select(v => 1.0 + 0.3 * Math.Abs(v)).ToArray();
        act[dead] = 0.0;
        var wAbs = w.Select(v => Math.Abs(v) + 1e-6).ToArray();

        double RelativeError(double ratio)
        {
            var config = QuantizationConfiguration.ForSmoothQuant();
            config.ScaleFloorRatio = ratio;
            var quantizer = new SmoothQuantQuantizer<double, double[], double[]>(config);
            quantizer.ComputeSmoothingScalesFromStatistics(act, wAbs);
            var q = quantizer.QuantizeWithSmoothQuant(new Vector<double>(w), config);
            double s = quantizer.SmoothingScales["global"][dead];
            // The model computes (X / s)(s W): the effective weight is Q(s W) / s.
            return Math.Abs(q[dead] / s - w[dead]) / Math.Abs(w[dead]);
        }

        double off = RelativeError(0.0);
        double on = RelativeError(0.1);
        _output.WriteLine($"dead-channel relative error: floor off={off:F4}, floor on={on:F4}");
        Assert.True(on < 0.05, $"with the floor the error should be bounded, got {on}");
        Assert.True(off > 10 * on, $"without the floor the error should be much worse ({off} vs {on})");
    }

    [Fact]
    public void ScaleFloorRatio_HasDefault_AndValidates()
    {
        var config = new QuantizationConfiguration();
        Assert.Equal(0.1, config.ScaleFloorRatio);
        Assert.True(config.GPTQActOrder); // existing default unchanged
        Assert.Throws<ArgumentOutOfRangeException>(() => config.ScaleFloorRatio = -0.1);
        Assert.Throws<ArgumentOutOfRangeException>(() => config.ScaleFloorRatio = 1.0);
        Assert.Throws<ArgumentOutOfRangeException>(() => config.ScaleFloorRatio = double.NaN);
        Assert.Throws<ArgumentOutOfRangeException>(() => config.ScaleFloorRatio = double.PositiveInfinity);

        config.ScaleFloorRatio = 0.25;
        Assert.Equal(0.25, config.ScaleFloorRatio);
        config.ScaleFloorRatio = 0;
        Assert.Equal(0, config.ScaleFloorRatio);
    }
}
