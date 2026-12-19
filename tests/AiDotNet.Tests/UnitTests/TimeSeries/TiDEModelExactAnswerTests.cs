using System;
using System.Linq;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TimeSeries;
using Xunit;

namespace AiDotNet.Tests.UnitTests.TimeSeries;

/// <summary>
/// Issue #3078, bug 2: TiDE (Das et al. 2023) with the Darts reference layout: a dense residual encoder and decoder
/// (Dense-ReLU-Dense-Dropout plus a linear skip), a temporal decoder shared by the H horizon steps, and a global linear
/// residual from the lookback window to the H outputs. Reference values: a torch 2 float64 replica of that module with
/// the same weights, one torch.optim.Adam step (lr 0.01) on the MSE of the normalized windows' first-step targets.
/// </summary>
/// <remarks>
/// Weights are written and read at the offsets the model's ParameterLayout gives for their fields; each is stored
/// [in, out] (torch.nn.Linear's weight transposed), row-major.
/// </remarks>
public class TiDEModelExactAnswerTests
{
    private const int L = 4, Hidden = 3, Horizon = 2, P = 2, TemporalHidden = 3, Rows = 6;
    private const double G = 0.7548776662466927;

    private static readonly string[] Fields =
    {
        "_encW1", "_encB1", "_encW2", "_encB2", "_encWs", "_encBs",
        "_decW1", "_decB1", "_decW2", "_decB2", "_decWs", "_decBs",
        "_tmpW1", "_tmpB1", "_tmpW2", "_tmpB2", "_tmpWs", "_tmpBs",
        "_skipW", "_skipB",
    };

    private static readonly int[] Sizes =
    {
        L * Hidden, Hidden, Hidden * Hidden, Hidden, L * Hidden, Hidden,
        Hidden * Hidden, Hidden, Hidden * Horizon * P, Horizon * P, Hidden * Horizon * P, Horizon * P,
        P * TemporalHidden, TemporalHidden, TemporalHidden, 1, P, 1,
        L * Horizon, Horizon,
    };

    // The weights after one Adam step, in Fields order (torch reference, float64).
    private static readonly double[] AfterOneStep =
    {
        0.10682553609213347, 0.2844236317754878, 0.2829303938433513, 0.1477240600669115,
        -0.09230621676134435, -0.25762047138206007, -0.2829722843763025, -0.17915535227441406,
        0.046561813621375826, 0.24698245078616213, 0.288653114461668, 0.1980687025673995,
        -0.02012420656548357, -0.2028168991066598, -0.2998883202009751, -0.23403354089596823,
        -0.016464129531722806, 0.17548369188698804, 0.28665975592986226, 0.256663521499351,
        0.0526587271771351, -0.15538885580890616, -0.2890148614297206, -0.265622197819489,
        -0.08791985371862127, 0.11298131162061292, 0.2870680197057558, 0.2906266740760118,
        0.12172386838179952, -0.07874312139887586, -0.2709969034786559, -0.281453892211014,
        -0.173567091984385, 0.04318393670935995, 0.25104070421219127, 0.2879426636496782,
        0.18297556234028634, -0.00683308916124669, -0.22749648904339992, -0.28999640262174203,
        -0.2295114701869125, -0.009768346165124868, 0.18071479006804203, 0.3075844802491064,
        0.232779920206409, 0.06607545287741816, -0.17109405401411296, -0.28074302259790734,
        -0.2524343493759083, -0.10154791313407568, 0.139075458814577, 0.2895735626166792,
        0.2681823449979677, 0.13565763130449726, -0.10513442881964466, -0.274242551746221,
        -0.2897894614378674, -0.15789686419466104, 0.04978044390442365, 0.23497816843148692,
        0.2970829186266601, 0.18778571641150996, -0.033531345191981546, -0.2320671317134312,
        -0.2999541449591915, -0.21487928240551393, -0.023062597308024912, 0.18585054173289722,
        0.29836040076620746, 0.23877426061999224, 0.05946201271730764, -0.15671861694159467,
        -0.2923254097433681, -0.2591149621097219, -0.09512843797975994, 0.12510498276257295,
        0.28193900581192893, 0.2755986051524113, 0.10952925081452596, -0.1114802335050979,
        -0.2673557958949803, -0.28797982230914976, -0.16214728819351312, 0.05634491819009693,
        0.2487928585144907, 0.29607431284396324, 0.19250174489528935, -0.04022201103203309,
        -0.23652650824802088, -0.30976156728527265, -0.20013941518098116, 0.0036492465205791597,
        0.19088820822170732, 0.3089867541053288, 0.24464901412802093, 0.03282898747168719,
        -0.18225957068338275, -0.3037613531764248, -0.2656657485570057, -0.06866969024791908,
        0.13106676840523154, 0.27416316509089855, 0.2628767676982742, 0.1133393540249338,
        -0.09777411304105622, -0.2703350621628919, -0.2760258765407571, -0.14632190491527444,
        0.0828771854694375, 0.2524828840672082, 0.28491734436202526, 0.1771263795774247,
    };

    private static TiDEModel<double> NewModel(int horizon = Horizon, int epochs = 1) => new(new TiDEOptions<double>
    {
        LookbackWindow = L, HiddenSize = Hidden, ForecastHorizon = horizon, DecoderOutputDim = P,
        TemporalDecoderHiddenSize = TemporalHidden, DropoutRate = 0.0, LearningRate = 0.01, Epochs = epochs,
        BatchSize = 64, Seed = 3,
    });

    private static int Offset(TiDEModel<double> model, string field) => checked((int)(model.ParameterLayout.Slots
        .First(s => s.StableId.EndsWith("::" + field, StringComparison.Ordinal)).Offset
        ?? throw new InvalidOperationException($"{field} has no offset in the parameter layout.")));

    [Fact]
    public void OneAdamStep_AndHorizonForecast_MatchTorchReference()
    {
        var model = NewModel();
        var parameters = model.GetParameters().Clone();
        int k = 0;
        for (int f = 0; f < Fields.Length; f++)
        {
            int offset = Offset(model, Fields[f]);
            for (int i = 0; i < Sizes[f]; i++, k++) parameters[offset + i] = 0.3 * Math.Sin(0.4 + G * k);
        }

        model.SetParameters(parameters);

        var x = new Matrix<double>(Rows, L);
        var y = new Vector<double>(Rows);
        for (int i = 0; i < Rows; i++)
        {
            for (int j = 0; j < L; j++) x[i, j] = 2 * Math.Sin(0.3 + G * (L * i + j)) + 0.5;
            y[i] = 0.5 * Math.Sin(0.9 + G * i) + 0.1;
        }

        // A matrix of windows has one target per row, so only the first horizon step is in the loss.
        model.Train(x, y);

        var after = model.GetParameters();
        k = 0;
        for (int f = 0; f < Fields.Length; f++)
        {
            int offset = Offset(model, Fields[f]);
            for (int i = 0; i < Sizes[f]; i++, k++)
                Assert.True(Math.Abs(after[offset + i] - AfterOneStep[k]) < 1e-10,
                    $"{Fields[f]}[{i}]: {after[offset + i]} vs torch {AfterOneStep[k]}");
        }

        // Both horizon steps come out of one decoder pass.
        var forecast = model.Forecast(new Vector<double>(new[] { 0.2, -0.1, 0.4, 0.3 }), Horizon);
        Assert.Equal(0.15347107508474134, forecast[0], 10);
        Assert.Equal(0.2178915660258398, forecast[1], 10);
    }

    [Fact]
    public void ForecastHorizon_SizesTheDecoderAndTheLookbackResidual()
    {
        // Each extra horizon step adds a decoder output block (2 (Hidden P + P) weights) and a lookback-residual
        // column (L + 1); before the fix the trainable parameters were the same for every horizon.
        int one = NewModel(horizon: 1).GetParameters().Length;
        int three = NewModel(horizon: 3).GetParameters().Length;
        Assert.Equal(2 * (2 * (Hidden * P + P) + L + 1), three - one);
    }
    /// <summary>
    /// Times past training, asked as a time index through Predict(Matrix), use the H-step decoder output as Forecast
    /// does; they used to repeat the first step's output H times.
    /// </summary>
    [Fact]
    public void TimeIndexPredict_PastTraining_UsesTheHorizonBlock_LikeForecast()
    {
        const int n = 40;
        var x = new Matrix<double>(n, 1);
        var y = new Vector<double>(n);
        for (int t = 0; t < n; t++)
        {
            x[t, 0] = t;
            y[t] = Math.Sin(0.4 * t) + 0.01 * t;
        }

        var model = NewModel(epochs: 2);
        model.Train(x, y);

        var future = new Matrix<double>(Horizon, 1);
        for (int h = 0; h < Horizon; h++) future[h, 0] = n + h;
        var viaIndex = model.Predict(future);
        var viaForecast = model.Forecast(y, Horizon);
        for (int h = 0; h < Horizon; h++)
            Assert.True(Math.Abs(viaIndex[h] - viaForecast[h]) < 1e-9, $"step {h}: Predict {viaIndex[h]} vs Forecast {viaForecast[h]}");
    }

    /// <summary>
    /// In Half, (1 - beta2) g^2 and eps underflow for |g| below about 0.005; with the moments in double the first
    /// Adam step is still lr * sign(g), as in torch, instead of no step.
    /// </summary>
    [Fact]
    public void HalfPrecision_FirstAdamStep_OnASmallGradient_IsTheLearningRate()
    {
        var model = new TiDEModel<Half>(new TiDEOptions<Half> { LearningRate = 0.01 });
        var step = typeof(TiDEModel<Half>).GetMethod("AdamStep", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)
            ?? throw new InvalidOperationException("TiDEModel has no AdamStep.");
        var weight = new Tensor<Half>(new[] { 2 });
        var grad = new Tensor<Half>(new[] { 2 });
        grad[0] = (Half)0.001;
        grad[1] = (Half)(-0.002);
        var m = new[] { new Tensor<double>(new[] { 2 }) };
        var v = new[] { new Tensor<double>(new[] { 2 }) };

        step.Invoke(model, new object[] { new[] { weight }, new[] { grad }, m, v, 1 });

        Assert.Equal(-0.01, (double)weight[0], 4);
        Assert.Equal(0.01, (double)weight[1], 4);
    }
}
