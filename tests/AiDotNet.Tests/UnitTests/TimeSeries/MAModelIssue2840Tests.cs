using System;
using System.Linq;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TimeSeries;
using Xunit;

namespace AiDotNet.Tests.UnitTests.TimeSeries;

/// <summary>
/// Issue #2840: MAModel's hand-written BFGS used the inverse-Hessian update as the Hessian and drove theta to the
/// -0.99 clamp, and Forecast ignored its history. The model now fits by exact maximum likelihood and forecasts from
/// the exact filter over the history it is given. Checked on the issue's series against statsmodels.
/// </summary>
public class MAModelIssue2840Tests
{
    // y_t = 50 + e_t + 0.5 e_(t-1), e ~ N(0, 1), n = 400, numpy.random.default_rng(7):
    // e = rng.normal(0, 1, 401); y = 50 + e[1:] + 0.5 * e[:-1]
    private static readonly double[] Series =
    {
        50.29936061418721, 49.87523491339201, 48.97233923356162, 49.10003329544964, 48.78101805241767, 49.5643203250992,
        51.37028704685325, 50.17790110422594, 49.1334218409044, 50.179604600275226, 50.60180803325266, 50.283857753077925,
        49.122239079790745, 49.505514155182624, 50.68067728322665, 49.00343704994406, 48.870276965317245, 47.86996937967905,
        47.7598508903146, 47.513496092315776, 48.84404135002945, 48.61500795301895, 49.637541118099854, 50.292383266035074,
        49.891444598682156, 47.38977481686451, 48.20292724874311, 49.68215260667561, 50.089058513302774, 48.52651872749626,
        48.757178841213374, 48.78260428392639, 48.70190322154608, 50.65648000367328, 49.722914636361146, 49.56371095738853,
        50.868129014910416, 49.858594500948286, 49.59649783404419, 50.0546131684574, 50.119013845879806, 48.80683506070984,
        49.46361231716816, 51.396893536930044, 49.132267032742284, 50.08581034895736, 50.54904536970738, 49.41820661874107,
        51.67968134928881, 51.762467985255924, 49.18184095393713, 49.47487177771885, 50.61394769805592, 50.099562666484346,
        50.58851920451983, 50.27493781344819, 50.63398890075962, 51.772146372073315, 50.04359904482242, 49.865307484886785,
        49.638261728656396, 49.89561462295662, 48.876439677762775, 48.82710113957226, 49.51415322894417, 50.80066588569816,
        51.59460394350433, 49.24908321124281, 48.54359373777082, 50.2495822395799, 48.331031927112214, 48.54062024296038,
        49.67112814185373, 51.20837151445178, 51.31791138921416, 50.017488530063176, 49.46781739578894, 49.565516652432095,
        51.3984317001972, 50.33373975765521, 49.48230714034884, 50.2007488731029, 50.055524088556176, 49.74233054949105,
        48.787290742866084, 49.431444960385925, 49.55065804300631, 50.944337164703015, 51.23615239079628, 50.30240063834065,
        50.65630921676238, 49.99432095992052, 50.88219158257037, 50.520663618541846, 50.580682573844605, 49.00079793176672,
        49.70123342621669, 48.485135907072674, 47.1205689963768, 48.677858649818596, 48.94783395354569, 49.714088991912924,
        52.32678302434216, 50.290655131830945, 48.96019482285005, 49.89343215284275, 50.5957152644447, 50.07010057980042,
        49.70586663679391, 50.59949778999394, 50.871139114594165, 49.22627798644326, 49.40398076534731, 49.99569618935355,
        48.963158802281626, 49.732596789649804, 49.27196307316064, 50.54308846932877, 50.67877926656359, 50.18567944207159,
        49.453624890028244, 49.585875999694174, 47.9429487951541, 47.869719383023416, 49.797136063927226, 48.05285285777223,
        49.78232500057009, 48.67720778536667, 49.88369026497732, 49.53287221845281, 50.3562425679028, 50.52044674975603,
        48.52864066350091, 50.480731279412716, 52.06628153030184, 50.655048671761094, 49.69318127482757, 49.70317489794321,
        48.944914194235935, 50.61101059836755, 50.00640144814827, 49.677363621443234, 49.181108390451115, 48.97727869867828,
        48.40923829848873, 50.61820673788881, 50.474447083651185, 50.8888778321258, 50.496285406277664, 49.312258770753736,
        49.326112976146305, 49.276426319495975, 49.72784357393347, 49.628712709915504, 49.512444864219724, 48.47146445789319,
        48.503866730310925, 51.25063458498987, 50.1557955581485, 48.610289604250646, 49.81027943876329, 51.575935365844046,
        49.24961179729706, 49.064466000508126, 49.26368652193946, 47.92295424870514, 49.85441697209469, 50.34401943607435,
        50.059719885015184, 49.28340944970071, 50.078628426774124, 49.68809473201114, 49.587448116759575, 48.82028760357011,
        48.22976684370105, 50.727480475195925, 50.16066122311153, 50.038128004086566, 50.11204974341052, 49.54195957985413,
        49.271466428281684, 50.376102106276974, 50.01317369118888, 49.69762254956175, 49.94649973310883, 51.18761909884925,
        51.268765134759136, 50.72285575504456, 49.627728740510754, 48.33624558331692, 50.258545571732064, 51.44121210008853,
        50.342515167987095, 50.47152964204185, 51.052384974687165, 51.22190597960769, 51.336975699578964, 50.0050740859621,
        51.287164157334146, 49.51089343304665, 50.23842654785079, 50.924793617527584, 51.12058515303988, 52.31581786385899,
        52.42394962692702, 49.5970458295, 47.73873996613748, 49.972553268919874, 49.393432113650974, 49.48008840341452,
        50.83352478268144, 48.776066387317016, 47.06812087009773, 49.204308793182484, 50.17403539978191, 49.776389873424726,
        49.91563322807925, 49.158751774517825, 48.05624778904426, 49.07659794548363, 48.94496388351045, 47.8706643320642,
        49.683940410187724, 50.191441907274466, 50.37582922242172, 49.21396932689047, 48.84729373745037, 48.671927576861506,
        48.61383661933187, 49.75208698422038, 49.314729342539756, 49.9645789806528, 50.51778906982835, 52.19503894958921,
        49.61979144757325, 50.191507854901644, 50.35446322702911, 49.94122628892479, 48.54312131302789, 48.81487427632204,
        50.513100357081626, 50.289120259704674, 50.03981518440261, 49.749810504605094, 51.00921140668602, 50.555812306449646,
        47.7888480439962, 48.207719613284475, 47.68516711768251, 45.764163280963345, 47.84416544247942, 51.068502175216565,
        50.713899831181955, 48.851014245660316, 48.47302727809509, 50.6602632961488, 50.72293323852347, 50.126812553261296,
        49.97053783194297, 50.011669367136314, 50.82460577772147, 50.955270120827976, 50.491988348702534, 49.064983992422235,
        49.989674586114724, 49.571307304462366, 50.751722136904235, 49.27587201622612, 49.22685361286234, 49.923831225570936,
        48.67167530621023, 51.05964886853441, 52.32139258918779, 50.2666196220207, 50.53992928475998, 50.76453665245248,
        47.57577857148984, 48.943618284604966, 50.063854928305545, 50.05254531355791, 48.964733756910086, 49.19221549386601,
        49.6870677135075, 51.098964835521166, 50.92847416899718, 50.16165849999284, 51.52619248280961, 50.20923706919182,
        49.33294573024279, 47.98852983622324, 50.660728340614085, 51.74888529133623, 51.39901422860893, 51.12732246870279,
        50.44459781088712, 50.27056323301416, 49.855737879323854, 49.6703962791434, 49.95250339885222, 51.53898131742062,
        51.311602657589965, 50.21938382514518, 49.391377886677176, 49.07530548736664, 51.28520576746666, 51.30803980981335,
        50.32089421042421, 49.687593437002604, 48.71785566722311, 49.37861173667984, 50.84022725573526, 50.04429177039761,
        49.576488793580694, 49.66534435706074, 49.99907719227868, 48.461786305253476, 48.96809620866211, 49.027905305863385,
        50.457387273485566, 49.67169383971645, 50.19174740901827, 51.81296082637711, 50.448622465081755, 49.24162561723572,
        49.89064413306436, 50.09368710195402, 49.00536913885578, 49.96411124204352, 52.2459757613321, 50.74964603147198,
        49.668067806302474, 48.85362987839858, 49.796622439902, 48.91256800113565, 48.269580863294706, 50.72620175966805,
        49.73438057652725, 50.628631039634016, 52.06503678844848, 51.02150545936815, 50.683054631589194, 52.22894664511219,
        50.77939706977767, 49.308630002025524, 48.350266036746255, 49.365091547954876, 51.49999775109148, 51.69916748686002,
        49.537706449282474, 48.67357899545843, 49.06814107874274, 50.040182467824856, 49.94082261414399, 50.11179823189124,
        50.403966350766986, 49.84959610234427, 49.81043926505783, 50.18650540641456, 50.01932648507484, 50.461536013227466,
        52.122636205825025, 51.52741017143484, 50.35179668879397, 48.34178664984236, 49.54489777433424, 48.247300131240394,
        47.61762670796028, 50.1501222093907, 51.13355468637105, 50.203178531719445, 48.21501939467334, 48.77364593003304,
        49.13558742333855, 50.2974715870222, 52.57615090549263, 51.34579575416842, 49.32915411594521, 48.43979290568072,
        49.35862995408012, 49.79515966610227, 48.76008424371573, 49.54059565592845, 48.90726409653523, 50.53665051107387,
        51.61870424165281, 51.61607656819049, 50.068325162039685, 50.27749532801382, 50.12519077643969, 49.545153185987836,
        49.46644831215669, 48.53071189839481, 47.906278667587806, 50.072382942928485, 50.2059219915185, 50.12080714916786,
        51.109922814017935, 48.767722699210985, 48.349303678676065, 49.78326980655713,
    };

    // statsmodels 0.15.0 ARIMA(y, order=(0,0,1), trend="c").fit(): const 49.84252996 (se 0.07109),
    // ma.L1 0.53692023 (se 0.04187); forecast(5) = 49.98513748 then 49.84252996.
    private const double Theta = 0.53692023, ThetaSe = 0.04186997, Mean = 49.84252996;
    private static readonly double[] Forecast5 = { 49.98513748, 49.84252996, 49.84252996, 49.84252996, 49.84252996 };

    // Tolerances, as the time-series reference fixture states them: a coefficient within 0.05 standard errors and a
    // forecast within 1e-3 training standard deviations (sd 1.0422), the room two optimisers stopping at their
    // tolerances on the same likelihood leave.
    private const double SeriesSd = 1.0422428420582164;

    private static MAModel<double> Trained()
    {
        var model = new MAModel<double>(new MAModelOptions<double> { MAOrder = 1 });
        var x = new Matrix<double>(Series.Length, 1);
        for (int t = 0; t < Series.Length; t++) x[t, 0] = t;
        model.Train(x, new Vector<double>(Series));
        return model;
    }

    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task Fits_theta_at_the_likelihood_optimum_and_forecasts_as_statsmodels()
    {
        await System.Threading.Tasks.Task.Yield();
        var model = Trained();
        double theta = ((double[])model.GetModelMetadata().AdditionalInfo["MACoefficients"])[0];
        Assert.True(Math.Abs(theta - Theta) <= 0.05 * ThetaSe, $"theta {theta} vs statsmodels {Theta}");

        var forecast = model.Forecast(new Vector<double>(Series), 5);
        for (int h = 0; h < 5; h++)
            Assert.True(Math.Abs(forecast[h] - Forecast5[h]) <= 1e-3 * SeriesSd, $"step {h + 1}: {forecast[h]} vs {Forecast5[h]}");
    }

    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task Forecast_reads_its_history_and_reaches_the_mean_after_q_steps()
    {
        await System.Threading.Tasks.Task.Yield();
        var model = Trained();
        double mean = (double)model.GetModelMetadata().AdditionalInfo["Mean"];
        Assert.True(Math.Abs(mean - Mean) <= 0.05 * 0.07109217, $"mean {mean} vs statsmodels {Mean}");

        var full = model.Forecast(new Vector<double>(Series), 5);
        var shifted = model.Forecast(new Vector<double>(Series.Select(v => v + 100.0).ToArray()), 5);
        var shorter = model.Forecast(new Vector<double>(Series.Take(Series.Length - 12).ToArray()), 5);

        // statsmodels' fitted model applied to these histories (res.apply): 84.91995194 and 50.1945197 one step
        // ahead, the mean after that. The one-step values depend on theta times the last innovation (about 65 for
        // the shifted history), so they are compared with the model's own theta's room, 0.05 se x |innovation|.
        Assert.True(Math.Abs(shifted[0] - 84.91995194) <= 0.05 * ThetaSe * 66 + 1e-3 * SeriesSd, $"shifted step 1: {shifted[0]}");
        Assert.True(Math.Abs(shorter[0] - 50.1945197) <= 1e-3 * SeriesSd + 0.05 * ThetaSe * 1.0, $"shorter step 1: {shorter[0]}");
        Assert.NotEqual(full[0], shifted[0]);
        Assert.NotEqual(full[0], shorter[0]);
        for (int h = 1; h < 5; h++)
        {
            Assert.Equal(mean, full[h], 9);
            Assert.Equal(mean, shifted[h], 9);
            Assert.Equal(mean, shorter[h], 9);
        }
    }

    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task The_default_forecast_is_flat_at_the_fitted_mean_even_on_a_trending_series()
    {
        await System.Threading.Tasks.Task.Yield();
        // MA(0) on 10 + t, t = 0..19. Under Trend = Auto the default used to fit the line and project it at every
        // future step; the MA default is a constant level, so every step is the mean, 10 + 9.5.
        var options = new MAModelOptions<double> { MAOrder = 0 };
        Assert.Equal(AiDotNet.Enums.AutoRegressiveTrend.Constant, options.Trend);
        var model = new MAModel<double>(options);
        var series = Enumerable.Range(0, 20).Select(t => 10.0 + t).ToArray();
        var x = new Matrix<double>(series.Length, 1);
        for (int t = 0; t < series.Length; t++) x[t, 0] = t;
        model.Train(x, new Vector<double>(series));

        Assert.Equal(19.5, (double)model.GetModelMetadata().AdditionalInfo["Mean"], 9);
        var forecast = model.Forecast(new Vector<double>(series), 5);
        for (int h = 0; h < 5; h++) Assert.Equal(19.5, forecast[h], 9);
    }

    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task NoiseVariance_is_the_variance_the_exact_likelihood_concentrated_out()
    {
        await System.Threading.Tasks.Task.Yield();
        var model = Trained();
        double reported = (double)model.GetModelMetadata().AdditionalInfo["NoiseVariance"];

        // The same fit the model makes: the level (a column of ones) and MA(1) errors by exact likelihood, with
        // MAModelOptions' default MaxIterations and Tolerance.
        var ones = Enumerable.Repeat(1.0, Series.Length).ToArray();
        var fit = ArimaMaximumLikelihood.FitRegression(Series, new[] { ones }, 0, 1, 1000, 1e-6);
        Assert.NotNull(fit);
        Assert.Equal(fit!.Variance, reported, 12);

        // It is not the unweighted mean square of the zero-started conditional innovations, which the first
        // innovation's prediction variance (1 + theta^2, not 1) separates from it.
        double[] deviations = Series.Select(v => v - fit.Beta[0]).ToArray();
        double[] innovations = ArimaEstimation.InnovationsOf(
            new ArmaFit { ArLags = Array.Empty<int>(), Ar = Array.Empty<double>(), MaLags = new[] { 1 }, Ma = fit.Ma }, deviations);
        double conditional = innovations.Sum(e => e * e) / innovations.Length;
        Assert.NotEqual(conditional, reported);
        Assert.True(Math.Abs(reported - 1.0) < 0.2, $"sigma2 {reported} for unit-variance shocks");
    }

    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task A_trained_checkpoint_without_the_training_series_is_refused_with_a_retrain_message()
    {
        await System.Threading.Tasks.Task.Yield();
        // A checkpoint from before the training series was kept: trained, but with no series to forecast from.
        var model = Trained();
        typeof(MAModel<double>)
            .GetField("_trainedSeries", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)!
            .SetValue(model, Vector<double>.Empty());
        byte[] legacy = model.Serialize();

        var loaded = new MAModel<double>(new MAModelOptions<double> { MAOrder = 1 });
        var error = Assert.Throws<InvalidOperationException>(() => loaded.Deserialize(legacy));
        Assert.Contains("Retrain", error.Message);
        Assert.Contains("training series", error.Message);
        Assert.Throws<InvalidOperationException>(() => loaded.PredictSingle(new Vector<double>(1)));

        // A complete checkpoint still loads and forecasts as the model it was saved from.
        var trained = Trained();
        var restored = new MAModel<double>(new MAModelOptions<double> { MAOrder = 1 });
        restored.Deserialize(trained.Serialize());
        Assert.Equal(trained.PredictSingle(new Vector<double>(1)), restored.PredictSingle(new Vector<double>(1)), 12);
    }

    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task A_likelihood_fit_stopped_by_cancellation_reports_why()
    {
        await System.Threading.Tasks.Task.Yield();
        using var source = new System.Threading.CancellationTokenSource();
        var model = new CancelledWhileTraining(source);
        var x = new Matrix<double>(Series.Length, 1);
        for (int t = 0; t < Series.Length; t++) x[t, 0] = t;
        model.Train(x, new Vector<double>(Series), source.Token);

        // The search stops at once and training falls back to the conditional fit: a usable model, but not one that
        // ran to completion, so the reason is recorded.
        Assert.NotNull(model.TrainingStopReason);
        Assert.Contains("cancellation requested", model.TrainingStopReason);
        Assert.False(double.IsNaN(model.PredictSingle(new Vector<double>(1))));

        // A later run that completes clears it.
        var complete = new MAModel<double>(new MAModelOptions<double> { MAOrder = 1 });
        complete.Train(x, new Vector<double>(Series));
        Assert.Null(complete.TrainingStopReason);
    }

    // Cancels the caller's token as training starts, so the likelihood search sees it before its first evaluation.
    private sealed class CancelledWhileTraining : MAModel<double>
    {
        private readonly System.Threading.CancellationTokenSource _source;

        public CancelledWhileTraining(System.Threading.CancellationTokenSource source)
            : base(new MAModelOptions<double> { MAOrder = 1 })
        {
            _source = source;
        }

        protected override void TrainCore(Matrix<double> x, Vector<double> y)
        {
            _source.Cancel();
            base.TrainCore(x, y);
        }
    }
}
