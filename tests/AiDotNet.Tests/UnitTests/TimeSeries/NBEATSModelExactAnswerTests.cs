using System;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TimeSeries;
using Xunit;

namespace AiDotNet.Tests.UnitTests.TimeSeries;

/// <summary>
/// Exact-answer checks for <see cref="NBEATSModel{T}"/> (issue #2809). No reference implementation is available in
/// the fixture venv (no torch / darts / neuralforecast), so the doubly-residual generic stack is pinned by setting
/// every parameter through <c>SetParameters</c> and recomputing the forecast by hand with plain double loops.
/// </summary>
/// <remarks>
/// Parameter layout relied on (verified by <see cref="ParameterLayout_MatchesBlockRegistrationOrder"/>): blocks in
/// order, each block's tensors in registration order, row-major:
/// W0 [hidden, L], b0 [hidden], Wb [L, hidden], bb [L], Wf [H, hidden], bf [H], Vb [L, L], Vf [H, H]
/// (generic basis, one hidden layer, theta sizes L and H).
/// An untrained model keeps mean 0 / std 1, so normalization is the identity.
/// Tolerance 1e-10: the inputs are a handful of O(1) products and sums, so double rounding differences between the
/// engine's summation order and the loops below stay around 1e-15.
/// </remarks>
public class NBEATSModelExactAnswerTests
{
    private const int L = 3;
    private const int H = 2;
    private const int Hidden = 2;
    private const int BlockSize = Hidden * L + Hidden + L * Hidden + L + H * Hidden + H + L * L + H * H; // 36
    private const double Tol = 1e-10;

    private static NBEATSModel<double> CreateModel() => new(new NBEATSModelOptions<double>
    {
        NumStacks = 2,
        NumBlocksPerStack = 1,
        LookbackWindow = L,
        ForecastHorizon = H,
        HiddenLayerSize = Hidden,
        NumHiddenLayers = 1,
        UseInterpretableBasis = false
    });

    // Offsets inside one block.
    private const int OW0 = 0;
    private const int Ob0 = OW0 + Hidden * L;
    private const int OWb = Ob0 + Hidden;
    private const int Obb = OWb + L * Hidden;
    private const int OWf = Obb + L;
    private const int Obf = OWf + H * Hidden;
    private const int OVb = Obf + H;
    private const int OVf = OVb + L * L;

    [Fact]
    public void ParameterLayout_MatchesBlockRegistrationOrder()
    {
        var model = CreateModel();
        Assert.Equal(2L * BlockSize, model.ParameterCount);
        var p = model.GetParameters();
        for (int b = 0; b < 2; b++)
        {
            int o = b * BlockSize;
            // First-layer bias initialised to 0.01, theta biases to 0, generic bases to identity.
            for (int i = 0; i < Hidden; i++) Assert.Equal(0.01, p[o + Ob0 + i], 12);
            for (int i = 0; i < L; i++) Assert.Equal(0.0, p[o + Obb + i]);
            for (int i = 0; i < H; i++) Assert.Equal(0.0, p[o + Obf + i]);
            for (int r = 0; r < L; r++)
                for (int c = 0; c < L; c++)
                    Assert.Equal(r == c ? 1.0 : 0.0, p[o + OVb + r * L + c]);
            for (int r = 0; r < H; r++)
                for (int c = 0; c < H; c++)
                    Assert.Equal(r == c ? 1.0 : 0.0, p[o + OVf + r * H + c]);
        }
    }

    [Fact]
    public void TwoBlocks_SecondBlockSeesBackcastResidual_ClosedForm()
    {
        // Block 0: hidden0 = relu(x0); backcast0 = 0.5·hidden0 (Wb[0,0] = 0.5); forecast0 = hidden0 (Wf[0,0] = 1).
        // Block 1: hidden0 = relu(r0) with r0 = x0 - 0.5·relu(x0); forecast0 = hidden0.
        // So for x0 > 0 the first forecast step is x0 + 0.5·x0 = 1.5·x0; without the residual subtraction it
        // would be 2·x0.
        var p = new double[2 * BlockSize];
        for (int b = 0; b < 2; b++)
        {
            int o = b * BlockSize;
            p[o + OW0 + 0 * L + 0] = 1.0;       // W0[0,0]
            p[o + OWf + 0 * Hidden + 0] = 1.0;  // Wf[0,0]
            for (int i = 0; i < L; i++) p[o + OVb + i * L + i] = 1.0;
            for (int i = 0; i < H; i++) p[o + OVf + i * H + i] = 1.0;
        }
        p[0 * BlockSize + OWb + 0 * Hidden + 0] = 0.5; // block 0 backcasts half of x0

        var model = CreateModel();
        model.SetParameters(new Vector<double>(p));

        foreach (double x0 in new[] { 4.0, 0.75, 2.5 })
        {
            var x = new Vector<double>(new[] { x0, -3.0, 7.0 });
            Assert.Equal(1.5 * x0, model.PredictSingle(x), Tol);
            var f = model.ForecastHorizon(x);
            Assert.Equal(1.5 * x0, f[0], Tol);
            Assert.Equal(0.0, f[1], Tol);
        }

        // Negative x0: block 0 is clipped by ReLU (no backcast), block 1 sees x0 unchanged and is clipped too.
        Assert.Equal(0.0, model.PredictSingle(new Vector<double>(new[] { -2.0, 1.0, 1.0 })), Tol);
    }

    [Fact]
    public void TwoBlocks_DenseParameters_MatchHandForward()
    {
        // Every parameter non-zero: v(k) = ((3k) mod 13 - 6) / 8 (exact in binary), first-layer biases 1.0.
        var p = new double[2 * BlockSize];
        for (int k = 0; k < p.Length; k++) p[k] = ((3 * k) % 13 - 6) / 8.0;
        for (int b = 0; b < 2; b++)
            for (int i = 0; i < Hidden; i++) p[b * BlockSize + Ob0 + i] = 1.0;

        var model = CreateModel();
        model.SetParameters(new Vector<double>(p));

        double[] x = { 0.5, -1.25, 2.0 };
        double[] residual = (double[])x.Clone();
        double[] forecast = new double[H];
        for (int b = 0; b < 2; b++)
        {
            int o = b * BlockSize;
            var hidden = new double[Hidden];
            for (int i = 0; i < Hidden; i++)
            {
                double s = p[o + Ob0 + i];
                for (int j = 0; j < L; j++) s += p[o + OW0 + i * L + j] * residual[j];
                hidden[i] = Math.Max(0.0, s);
            }
            var thetaB = new double[L];
            for (int i = 0; i < L; i++)
            {
                double s = p[o + Obb + i];
                for (int j = 0; j < Hidden; j++) s += p[o + OWb + i * Hidden + j] * hidden[j];
                thetaB[i] = s;
            }
            var thetaF = new double[H];
            for (int i = 0; i < H; i++)
            {
                double s = p[o + Obf + i];
                for (int j = 0; j < Hidden; j++) s += p[o + OWf + i * Hidden + j] * hidden[j];
                thetaF[i] = s;
            }
            var backcast = new double[L];
            for (int t = 0; t < L; t++)
                for (int k = 0; k < L; k++) backcast[t] += p[o + OVb + t * L + k] * thetaB[k];
            for (int t = 0; t < H; t++)
                for (int k = 0; k < H; k++) forecast[t] += p[o + OVf + t * H + k] * thetaF[k];
            for (int t = 0; t < L; t++) residual[t] -= backcast[t];
        }

        // Independent cross-check of the loops above (same arithmetic in Python): [0.3781394958496094, 1.8173789978027344].
        Assert.Equal(0.3781394958496094, forecast[0], 1e-12);
        Assert.Equal(1.8173789978027344, forecast[1], 1e-12);

        var actual = model.ForecastHorizon(new Vector<double>(x));
        Assert.Equal(forecast[0], actual[0], Tol);
        Assert.Equal(forecast[1], actual[1], Tol);
        Assert.Equal(forecast[0], model.PredictSingle(new Vector<double>(x)), Tol);
    }
}
