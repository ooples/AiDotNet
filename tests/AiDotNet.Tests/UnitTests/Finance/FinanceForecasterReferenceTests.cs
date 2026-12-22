using System;
using System.Collections;
using System.Linq;
using System.Reflection;
using System.Runtime.CompilerServices;
using AiDotNet.Enums;
using AiDotNet.Finance.Forecasting.Foundation;
using AiDotNet.Finance.Forecasting.Neural;
using AiDotNet.Finance.Graph;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Finance;

/// <summary>
/// Regression tests for #3027. Expected values come from the references the issue cites: the CSDI reference schedule
/// (numpy, matching diffusers' DDPMScheduler scaled_linear), diffusers' squaredcos_cap_v2, statsmodels' KalmanFilter,
/// ElementAI's N-BEATS TrendBasis and SeasonalityBasis, the MTGNN graph_constructor (run in torch), STGCN's
/// renormalized and Chebyshev graph convolutions, and RevIN.
/// </summary>
public class FinanceForecasterReferenceTests
{
    private const BindingFlags Private = BindingFlags.Instance | BindingFlags.NonPublic;

    private static NeuralNetworkArchitecture<double> Arch(int input, int output) =>
        new NeuralNetworkArchitecture<double>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            inputSize: input,
            outputSize: output);

    private static Tensor<double> T(int[] shape, params double[] values) => new Tensor<double>(shape, new Vector<double>(values));

    private static object? Field(object owner, string name) => owner.GetType().GetField(name, Private)?.GetValue(owner);

    private static void SetField(object owner, string name, object? value)
    {
        var field = owner.GetType().GetField(name, Private);
        Assert.NotNull(field);
        field?.SetValue(owner, value);
    }

    private static object? Call(object owner, string name, params object?[] args)
    {
        var method = owner.GetType().GetMethod(name, Private);
        Assert.NotNull(method);
        return method?.Invoke(owner, args);
    }

    private static void AssertClose(double[] expected, double[] actual, double tolerance)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) <= tolerance, $"index {i}: expected {expected[i]}, got {actual[i]}");
    }

    // ---------- 1. CSDI quad schedule ----------

    [Fact]
    public void Csdi_default_quad_schedule_matches_the_csdi_reference()
    {
        // CSDI diff_models: np.linspace(beta_start ** 0.5, beta_end ** 0.5, num_steps) ** 2 (diffusers scaled_linear).
        var model = new CSDI<double>(Arch(16, 16), new CSDIOptions<double> { SequenceLength = 16, NumDiffusionSteps = 50 });
        Assert.Equal(BetaSchedule.ScaledLinear, new CSDIOptions<double>().BetaSchedule);
        var betas = Field(model, "_betas") as Vector<double>;
        var alphaBar = Field(model, "_alphasCumprod") as Vector<double>;
        Assert.NotNull(betas);
        Assert.NotNull(alphaBar);
        if (betas is null || alphaBar is null) return;

        Assert.Equal(0.0005869314910200273, betas[1], 12);
        Assert.Equal(0.133712153841832, betas[25], 12);
        Assert.Equal(0.9090097609202438, alphaBar[10], 12);
        Assert.Equal(3.354078875408494e-05, alphaBar[49], 14);
    }

    // ---------- 2. TSDiff cosine schedule ----------

    [Fact]
    public void Tsdiff_cosine_schedule_matches_diffusers_squaredcos_cap_v2()
    {
        var model = new TSDiff<double>(Arch(192, 24), new TSDiffOptions<double> { BetaSchedule = BetaSchedule.SquaredCosine });
        var betas = Field(model, "_betas") as Vector<double>;
        var alphaBar = Field(model, "_alphasCumprod") as Vector<double>;
        Assert.NotNull(betas);
        Assert.NotNull(alphaBar);
        if (betas is null || alphaBar is null) return;

        Assert.Equal(100, betas.Length);
        Assert.Equal(0.0006312815983416931, betas[0], 12);
        Assert.Equal(0.03154633936072582, betas[50], 12);
        Assert.Equal(0.999, betas[99], 12);
        Assert.Equal(0.3261152489519777, alphaBar[60], 12);
    }

    // ---------- 3. DeepState Kalman filter ----------

    private static DeepState<double> SmallDeepState(int[] periods, bool trend = true, bool seasonality = true) =>
        new DeepState<double>(Arch(1, 3), new DeepStateOptions<double>
        {
            LookbackWindow = 8, ForecastHorizon = 3, HiddenDimension = 4, NumRnnLayers = 1, DropoutRate = 0,
            SeasonalPeriods = periods, UseTrend = trend, UseSeasonality = seasonality, Seed = 42,
        });

    [Fact]
    public void DeepState_kalman_filter_matches_statsmodels()
    {
        // Level + trend + one seasonal pair of period 4: d = 4.
        var model = SmallDeepState(new[] { 4 });
        Assert.Equal(4, model.StateDimension);
        var structure = Call(model, "StructureMatrices") as ITuple;
        Assert.NotNull(structure);
        if (structure is null) return;
        var transitionT = (Tensor<double>?)structure[0];
        var emission = (Tensor<double>?)structure[1];
        Assert.NotNull(transitionT);
        Assert.NotNull(emission);

        const int rows = 2, d = 4;
        var g = new[] { 0.3, 0.1, 0.2, -0.15 };
        var mu0 = new[] { 1.0, 0.1, 0.5, -0.2 };
        var s0 = new[] { 1.0, 0.5, 0.8, 0.8 };
        var innovation = T(new[] { rows, 1, d }, g.Concat(g).ToArray());
        var noise = T(new[] { rows, 1, 1 }, 0.5, 0.5);
        var residual = T(new[] { rows, 1, 1 }, 0.2, 0.2);
        var priorMean = T(new[] { rows, d }, mu0.Concat(mu0).ToArray());
        var priorScale = T(new[] { rows, d }, s0.Concat(s0).ToArray());
        var parametersType = typeof(DeepState<double>).GetNestedType("StateSpaceParameters", BindingFlags.NonPublic);
        Assert.NotNull(parametersType);
        if (parametersType is null) return;
        var closed = parametersType.IsGenericTypeDefinition ? parametersType.MakeGenericType(typeof(double)) : parametersType;
        var parameters = Activator.CreateInstance(closed, innovation, noise, residual, priorMean, priorScale);

        var observations = T(new[] { rows, 8 },
            1.2, 1.9, 1.1, 0.4, 1.6, 2.3, 1.5, 0.9,
            0.3, -0.4, 0.8, 1.1, 0.2, -0.6, 0.9, 1.4);
        var result = Call(model, "Filter", observations, parameters, 1, transitionT, emission) as ITuple;
        Assert.NotNull(result);
        if (result is null) return;
        var nll = ((Tensor<double>?)result[0])?.ToArray() ?? Array.Empty<double>();
        var mean = ((Tensor<double>?)result[1])?.ToArray() ?? Array.Empty<double>();

        // statsmodels KalmanFilter(design = a, obs_intercept = b, obs_cov = sigma^2, transition = F, selection = g,
        // state_cov = 1, initialize_known(mu0, diag(s0^2))): -llf_obs.sum() and predicted_state[:, -1].
        AssertClose(new[] { 10.073483538910457, 10.343648347617332 }, nll, 1e-9);
        AssertClose(new[]
        {
            1.5161911774292351, 0.09015321491481482, 0.24273415782170465, 0.7821787676715778,
            0.33293393955255574, 0.016166920715206357, -0.3621363392722376, -0.8031906132712843,
        }, mean, 1e-9);
    }

    [Fact]
    public void DeepState_structure_options_change_the_forecast_with_identical_weights()
    {
        var x = T(new[] { 1, 8, 1 }, 1.0, 2.0, 1.5, 0.5, 1.2, 2.2, 1.4, 0.6);
        var a = SmallDeepState(new[] { 4 });
        var b = SmallDeepState(new[] { 6 });   // same state dimension, different seasonal rotation
        b.SetParameters(a.GetParameters());
        var fa = a.Predict(x).ToArray();
        var fb = b.Predict(x).ToArray();
        Assert.Equal(3, fa.Length);
        Assert.All(fa, v => Assert.False(double.IsNaN(v) || double.IsInfinity(v)));
        Assert.True(fa.Zip(fb, (p, q) => Math.Abs(p - q)).Max() > 1e-9, "SeasonalPeriods must shape the transition.");

        var levelOnly = SmallDeepState(new[] { 4 }, trend: false, seasonality: false);
        Assert.Equal(1, levelOnly.StateDimension);
        Assert.Equal(6, SmallDeepState(new[] { 24, 168 }).StateDimension);
    }

    [Fact]
    public void DeepState_trains_on_the_kalman_likelihood()
    {
        var model = SmallDeepState(new[] { 4 });
        var x = T(new[] { 2, 8, 1 }, 1.0, 2.0, 1.5, 0.5, 1.2, 2.2, 1.4, 0.6, 3.0, 3.5, 2.8, 2.4, 3.1, 3.6, 2.9, 2.5);
        var y = T(new[] { 2, 3, 1 }, 1.1, 2.1, 1.6, 3.2, 3.7, 3.0);
        model.Train(x, y);
        double loss = Convert.ToDouble(model.GetFinancialMetrics()["LastLoss"]);
        Assert.False(double.IsNaN(loss) || double.IsInfinity(loss));
        var forecast = model.Predict(x);
        Assert.Equal(3, forecast.Rank);
        Assert.Equal(2, forecast.Shape[0]);
        Assert.Equal(3, forecast.Shape[1]);
        Assert.Equal(1, forecast.Shape[2]);
    }

    // ---------- 4. N-BEATS-I bases ----------

    private static NBEATSFinance<double> SmallNBeats(bool interpretable, int stacks) =>
        new NBEATSFinance<double>(Arch(6, 5), new NBEATSModelOptions<double>
        {
            LookbackWindow = 6, ForecastHorizon = 5, NumStacks = stacks, NumBlocksPerStack = 1,
            HiddenLayerSize = 8, NumHiddenLayers = 2, PolynomialDegree = 2, UseInterpretableBasis = interpretable, Seed = 3,
        });

    private static (double[] Backcast, double[] Forecast, int Rows) Basis(NBEATSFinance<double> model, int block)
    {
        var bases = Field(model, "_blockBases") as IList;
        Assert.NotNull(bases);
        var entry = bases?[block] as ITuple;
        Assert.NotNull(entry);
        var back = (Tensor<double>?)entry?[0];
        var fore = (Tensor<double>?)entry?[1];
        Assert.NotNull(back);
        Assert.NotNull(fore);
        return (back?.ToArray() ?? Array.Empty<double>(), fore?.ToArray() ?? Array.Empty<double>(), back?.Shape[0] ?? 0);
    }

    // The reference backcast runs on the time-reversed input: our column t is its column L - 1 - t.
    private static double[] ReverseColumns(double[] reference, int rows, int columns)
    {
        var result = new double[reference.Length];
        for (int r = 0; r < rows; r++)
            for (int t = 0; t < columns; t++)
                result[r * columns + t] = reference[r * columns + (columns - 1 - t)];
        return result;
    }

    [Fact]
    public void NBeatsFinance_interpretable_bases_match_the_elementai_reference()
    {
        var model = SmallNBeats(interpretable: true, stacks: 2);

        var trend = Basis(model, 0);
        Assert.Equal(3, trend.Rows);
        AssertClose(new[] { 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.2, 0.4, 0.6, 0.8, 0.0, 0.04000000000000001, 0.16000000000000003, 0.36, 0.6400000000000001 },
            trend.Forecast, 1e-12);
        AssertClose(ReverseColumns(new[] { 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.16666666666666666, 0.3333333333333333, 0.5, 0.6666666666666666, 0.8333333333333334, 0.0, 0.027777777777777776, 0.1111111111111111, 0.25, 0.4444444444444444, 0.6944444444444445 }, 3, 6),
            trend.Backcast, 1e-12);

        var season = Basis(model, 1);
        Assert.Equal(6, season.Rows);
        AssertClose(new[]
        {
            1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.30901699437494745, -0.8090169943749473, -0.8090169943749475, 0.30901699437494723,
            1.0, -0.8090169943749473, 0.30901699437494723, 0.30901699437494773, -0.8090169943749477, 0.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.9510565162951535, 0.5877852522924732, -0.587785252292473, -0.9510565162951536,
            0.0, 0.5877852522924732, -0.9510565162951536, 0.9510565162951535, -0.5877852522924728,
        }, season.Forecast, 1e-12);
        AssertClose(ReverseColumns(new[]
        {
            1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.30901699437494745, -0.8090169943749473, -0.8090169943749475, 0.30901699437494723, 1.0,
            1.0, -0.8090169943749473, 0.30901699437494723, 0.30901699437494773, -0.8090169943749477, 1.0,
            -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.9510565162951535, -0.5877852522924732, 0.587785252292473, 0.9510565162951536, 2.4492935982947064e-16,
            -0.0, -0.5877852522924732, 0.9510565162951536, -0.9510565162951535, 0.5877852522924728, 4.898587196589413e-16,
        }, 6, 6), season.Backcast, 1e-12);
    }

    [Fact]
    public void NBeatsFinance_trend_stack_forecasts_a_polynomial_of_the_configured_degree()
    {
        var model = SmallNBeats(interpretable: true, stacks: 1);
        var forecast = model.Predict(T(new[] { 1, 6, 1 }, 0.3, 0.9, 0.4, 1.2, 0.8, 1.5)).ToArray();
        Assert.Equal(5, forecast.Length);
        // A degree-2 polynomial in t has zero third differences.
        for (int i = 0; i + 3 < forecast.Length; i++)
        {
            double third = forecast[i + 3] - 3 * forecast[i + 2] + 3 * forecast[i + 1] - forecast[i];
            Assert.True(Math.Abs(third) < 1e-10, $"third difference {third}");
        }

        Assert.NotEqual(SmallNBeats(interpretable: true, stacks: 2).GetParameterCount(),
            SmallNBeats(interpretable: false, stacks: 2).GetParameterCount());
    }

    // ---------- 5. MTGNN graph learner ----------

    [Fact]
    public void Mtgnn_graph_learner_matches_the_reference_graph_constructor()
    {
        var model = new MTGNN<double>(Arch(12, 12), new MTGNNOptions<double>
        {
            NumNodes = 6, NodeEmbeddingDim = 4, SubgraphSize = 3, GraphTanhAlpha = 3, HiddenDimension = 4, Seed = 1,
        });
        const double gold = 0.7548776662466927;
        SetField(model, "_nodeEmbedding1", T(new[] { 6, 4 }, Enumerable.Range(0, 24).Select(k => 0.8 * Math.Sin(0.3 + gold * k)).ToArray()));
        SetField(model, "_nodeEmbedding2", T(new[] { 6, 4 }, Enumerable.Range(0, 24).Select(k => 0.8 * Math.Sin(1.6 + gold * k)).ToArray()));
        var identity = Enumerable.Range(0, 16).Select(i => i % 5 == 0 ? 1.0 : 0.0).ToArray();
        SetField(model, "_graphTheta1", T(new[] { 4, 4 }, identity));
        SetField(model, "_graphTheta2", T(new[] { 4, 4 }, identity));
        SetField(model, "_graphBias1", T(new[] { 4 }, 0, 0, 0, 0));
        SetField(model, "_graphBias2", T(new[] { 4 }, 0, 0, 0, 0));

        var adjacency = model.LearnedAdjacency?.ToArray() ?? Array.Empty<double>();
        // MTGNN graph_constructor in torch with lin1 = lin2 = identity, alpha = 3, k = 3.
        AssertClose(new[]
        {
            0.0, 0.0, 0.9984076628622196, 0.0, 0.9999985091804326, 0.0,
            0.9434372905110266, 0.0, 0.0, 0.9985128424870826, 0.0, 0.999998509794784,
            0.0, 0.9476336746619418, 0.0, 0.0, 0.9984101243307868, 0.0,
            0.9999541341886288, 0.0, 0.9470757036891899, 0.0, 0.0, 0.9982950595194621,
            0.0, 0.9999547102610918, 0.0, 0.9441468416663886, 0.0, 0.0,
            0.9999999459489473, 0.0, 0.9999508542231432, 0.0, 0.9433773099042378, 0.0,
        }, adjacency, 1e-12);
    }

    // ---------- 6. STGNN graph convolution ----------

    private static readonly double[] Adjacency01 = { 0, 1, 1, 1, 1, 0, 1, 0, 1, 1, 0, 0, 1, 0, 0, 0 };
    private static readonly double[] NodeFeatures = { 0.5, -1.0, 0.2, 1.5, 0.3, -0.7, -0.4, 0.8, 1.1, 2.0, -0.5, 0.4 };

    private static double[] StgnnConvolution(GraphConvolutionKind kind, double[]? theta = null)
    {
        var model = new STGNN<double>(Arch(12, 12),
            new STGNNOptions<double> { NumNodes = 4, GraphConvType = kind, ChebyshevOrder = 3, HiddenDimension = 4 },
            T(new[] { 4, 4 }, Adjacency01));
        if (theta is not null)
            SetField(model, "_chebyshevCoefficients", T(new[] { theta.Length }, theta));
        var result = Call(model, "ApplyGraphConvolution", T(new[] { 4, 3 }, NodeFeatures)) as Tensor<double>;
        Assert.NotNull(result);
        return result?.ToArray() ?? Array.Empty<double>();
    }

    [Fact]
    public void Stgnn_first_order_convolution_is_the_renormalized_stgcn_form()
    {
        // STGCN eq. 7: D~^-1/2 (A + I) D~^-1/2 H.
        AssertClose(new[]
        {
            1.1496494292408417, -0.10923404724234265, 0.3068914100752347, 0.5110042339640732, 0.07799153207185379, 0.19106836025229595,
            0.5110042339640732, 0.07799153207185379, 0.19106836025229595, 1.1767766952966368, -0.6035533905932737, 0.27071067811865474,
        }, StgnnConvolution(GraphConvolutionKind.FirstOrder), 1e-12);
    }

    [Fact]
    public void Stgnn_chebyshev_convolution_matches_the_stgcn_polynomial_filter()
    {
        // sum_k theta_k T_k(L~) H with L~ = -D^-1/2 A D^-1/2 (lambda_max = 2); default theta = [1/2, -1/2, 0], which is
        // (I + D^-1/2 A D^-1/2) H / 2.
        AssertClose(new[]
        {
            1.0518868289447505, -0.4198010075422818, 0.2971197119306978, 0.7520620726159658, 0.14587585476806847, -0.034175170953613665,
            0.27706207261596577, 0.27087585476806847, 0.4158248290463864, 1.1443375672974065, -0.5386751345948129, 0.2577350269189626,
        }, StgnnConvolution(GraphConvolutionKind.Chebyshev), 1e-12);
        AssertClose(new[]
        {
            0.9170506460486667, -0.6216244885461464, 0.31083427791316387, 1.3562647704386508, 0.03743678823014246, -0.06225214848443794,
            0.596264770438651, 0.2374367882301423, 0.6577478515155619, 1.3984863494003499, -0.19138539802320453, 0.3251854007608168,
        }, StgnnConvolution(GraphConvolutionKind.Chebyshev, new[] { 0.7, -0.2, 0.4 }), 1e-12);
    }

    // ---------- 7. Kronos / TOTO per-instance RevIN ----------

    private static readonly double[] RevInRow0 =
    {
        -0.10955488222020827, 1.1861381911019169, 0.7966557477381648, 1.3889188815099, 1.276661358495424, 0.9620066263333439,
        1.1047078110178694, 0.10618492986977868, 0.3616675455324893, -0.776039891451095, -0.6029959907785258, -1.2697437190189775,
        -1.3355864635045578, -1.14272992839359, -1.4915551262806557, -0.45473508995127726,
    };

    private static readonly double[] RevInRow1 =
    {
        1.1621140559883523, 1.6746308486342332, 1.0773150699571992, 1.1668917828500665, 0.8304929527332634, 0.6146798204478897,
        0.44369558894986033, 0.067322411403079, -0.048525564865934276, -0.42628663710219894, -0.6022018590020415, -0.8220546988567401,
        -1.1678750390903185, -1.084628991600732, -1.6950152046703808, -1.190554535775518,
    };

    private static double[] Window(int features, bool levelShifted)
    {
        var values = new double[8 * features];
        for (int t = 0; t < 8; t++)
            for (int f = 0; f < features; f++)
                values[t * features + f] = levelShifted ? 100 + Math.Cos(0.3 * t + f) : Math.Sin(0.7 * t + f);
        return values;
    }

    // (x - mean) / (std + 1e-5) per series and feature, the released Kronos normalization, computed in Python.
    private static readonly double[] KronosRow0 =
    {
        -0.10955442505044685, 1.186132987518682, 0.7966524233138147, 1.3889127883286325,
        1.2766560310197623, 0.9620024060143367, 1.104703201100026, 0.10618446403693982,
        0.36166603630294025, -0.7760364869673685, -0.6029934744914591, -1.2697381486586443,
        -1.3355808901359183, -1.14272491524222, -1.4915489020587187, -0.45473309503035797,
    };

    private static readonly double[] KronosRow1 =
    {
        1.1621129377359944, 1.6746286856668693, 1.0773140333032571, 1.166890275682773,
        0.8304921535856257, 0.6146790265222363, 0.44369516200068443, 0.06732232444888318,
        -0.048525518171870945, -0.42628608650677396, -0.6022012795291014, -0.8220536370839403,
        -1.1678739152944144, -1.0846275906847553, -1.6950135736301748, -1.190552998045213,
    };

    [Fact]
    public void Kronos_revin_normalizes_each_instance_by_its_own_statistics()
    {
        var model = new Kronos<double>(Arch(16, 4), new KronosOptions<double>
        {
            ContextLength = 8, ForecastHorizon = 2, HiddenDimension = 8, NumLayers = 1, NumHeads = 2,
            IntermediateSize = 8, NumCandlestickFeatures = 2,
        });
        var batch = T(new[] { 2, 8, 2 }, Window(2, false).Concat(Window(2, true)).ToArray());
        var normalized = model.ApplyInstanceNormalization(batch).ToArray();
        AssertClose(KronosRow0.Concat(KronosRow1).ToArray(), normalized, 1e-9);
    }

    [Fact]
    public void Toto_revin_normalizes_each_instance_by_its_own_statistics()
    {
        var model = new TOTO<double>(Arch(8, 2), new TOTOOptions<double>
        {
            ContextLength = 8, ForecastHorizon = 2, PatchLength = 4, HiddenDimension = 8, NumLayers = 1, NumHeads = 2,
            IntermediateSize = 8,
        });
        var row0 = Window(2, false).Where((_, i) => i % 2 == 0).ToArray();
        var row1 = Window(2, true).Where((_, i) => i % 2 == 0).ToArray();
        var normalized = model.ApplyInstanceNormalization(T(new[] { 2, 8, 1 }, row0.Concat(row1).ToArray())).ToArray();
        var expected = RevInRow0.Where((_, i) => i % 2 == 0).Concat(RevInRow1.Where((_, i) => i % 2 == 0)).ToArray();
        AssertClose(expected, normalized, 1e-9);
    }
}
