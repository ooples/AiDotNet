using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Reflection;
using AiDotNet.Data.Structures;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.MetaLearning.Algorithms;
using AiDotNet.MetaLearning.Models;
using AiDotNet.MetaLearning.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.MetaLearning;

/// <summary>
/// Regression tests for #3034 on the issue's shared episode: <c>LinearEmbeddingModel(3, 3)</c> with weights
/// <c>0.5 sin(0.7548776662466927 k + 0.3)</c> and a 3-way 2-shot episode with one-hot labels. Expected values come
/// from torch autograd replicas of each update rule and from diffusers' DDPMScheduler.
/// </summary>
public class MetaLearnerReferenceFixTests
{
    private const BindingFlags Private = BindingFlags.Instance | BindingFlags.NonPublic;

    private static readonly double[,] SupportX = { { 3, .2, 0 }, { 2.8, -.1, .3 }, { .1, 3, .2 }, { -.2, 3.1, 0 }, { 0, .3, 2.9 }, { .2, 0, 3.2 } };
    private static readonly double[,] QueryX = { { 2.9, .1, .1 }, { .1, 2.7, -.1 }, { .2, .1, 3 }, { 3.1, .3, -.2 }, { -.1, 3.2, .2 }, { .1, -.2, 2.8 } };
    private static readonly int[] SupportLabels = { 0, 0, 1, 1, 2, 2 };
    private static readonly int[] QueryLabels = { 0, 1, 2, 0, 1, 2 };

    // Plain gradient descent, 2 steps of 0.1 on the support MSE, then the query scores (torch).
    private static readonly double[] GradientDescentQueryScores =
    {
        0.7513753334889652, 0.8551130496380788, -0.6378632725115777, 0.8180525731130978, 0.5869395770145207, -0.2643010647303793,
        1.0437506877098075, -0.41882528172905364, 0.6826846196766325, 0.7524509111620333, 0.978957174586264, -0.7946495826767773,
        0.972081346828647, 0.47118451944388207, -0.28134599450016595, 0.910221373477191, -0.3714369120136334, 0.7725252525708138,
    };

    private static LinearEmbeddingModel Model()
    {
        var model = new LinearEmbeddingModel(3, 3);
        model.SetParameters(new Vector<double>(Enumerable.Range(0, 12).Select(k => 0.5 * Math.Sin(0.7548776662466927 * k + 0.3)).ToArray()));
        return model;
    }

    private static Matrix<double> Rows(double[,] values)
    {
        var m = new Matrix<double>(values.GetLength(0), values.GetLength(1));
        for (int r = 0; r < m.Rows; r++)
            for (int c = 0; c < m.Columns; c++) m[r, c] = values[r, c];
        return m;
    }

    private static Tensor<double> OneHot(int[] labels, int[]? relabel = null)
    {
        var y = new Tensor<double>(new[] { labels.Length, 3 });
        for (int i = 0; i < labels.Length; i++) y[i * 3 + (relabel is null ? labels[i] : relabel[labels[i]])] = 1.0;
        return y;
    }

    private static MetaLearningTask<double, Matrix<double>, Tensor<double>> Episode(int[]? relabel = null, int[]? queryLabels = null) => new()
    {
        SupportSetX = Rows(SupportX), SupportSetY = OneHot(SupportLabels, relabel),
        QuerySetX = Rows(QueryX), QuerySetY = OneHot(queryLabels ?? QueryLabels, relabel),
        NumWays = 3, NumShots = 2, NumQueryPerClass = 2, Name = "issue-3034",
    };

    // The relabeled copy of the MetaTrain batch: 0 -> 2, 1 -> 0, 2 -> 1.
    private static TaskBatch<double, Matrix<double>, Tensor<double>> Batch()
        => new(new IMetaLearningTask<double, Matrix<double>, Tensor<double>>[] { Episode(), Episode(new[] { 2, 0, 1 }) });

    private static double SupportMse(Tensor<double> predictions)
    {
        var target = OneHot(SupportLabels);
        return Enumerable.Range(0, target.Length).Select(i => Math.Pow(predictions[i] - target[i], 2)).Average();
    }

    private static void AssertClose(double[] expected, double[] actual, double tolerance)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) <= tolerance, $"index {i}: expected {expected[i]}, got {actual[i]}");
    }

    private static void SetField(object owner, string name, object value)
    {
        var field = owner.GetType().GetField(name, Private);
        Assert.NotNull(field);
        field?.SetValue(owner, value);
    }

    private static T Field<T>(object owner, string name) where T : class
    {
        var value = owner.GetType().GetField(name, Private)?.GetValue(owner) as T;
        Assert.NotNull(value);
        return value ?? throw new InvalidOperationException(name);
    }

    // ---------- 1. CNAP ----------

    [Fact]
    public void Cnap_adapts_with_the_class_mean_head_over_the_whole_support_set()
    {
        var algorithm = new CNAPAlgorithm<double, Matrix<double>, Tensor<double>>(
            new CNAPOptions<double, Matrix<double>, Tensor<double>>(Model())
            {
                RepresentationDimension = 3, HiddenDimension = 3, FastWeightMode = FastWeightApplicationMode.Additive,
                NormalizeFastWeights = false, GradientClipThreshold = null, RandomSeed = 7,
                LossFunction = new MeanSquaredErrorLoss<double>(),
            });
        // No fast weights, so the adapted features are the base model's and the head alone is checked.
        var adaptation = Field<Vector<double>>(algorithm, "_adaptationNetworkWeights");
        SetField(algorithm, "_adaptationNetworkWeights", new Vector<double>(adaptation.Length));

        var adapted = algorithm.Adapt(Episode());

        // softmax(-||f_q - mu_c||^2) with mu_c the class means of the support features (torch).
        AssertClose(new[]
        {
            0.8919919433827517, 0.10721016673220445, 0.0007978898850439383, 0.1795904601350554, 0.7232373935100221, 0.09717214635492237,
            0.0011920013409880783, 0.17626729363002588, 0.822540705028986, 0.9349807223670908, 0.06475852900983431, 0.0002607486230748475,
            0.07243152536328777, 0.7702878978794744, 0.15728057675723778, 0.0017992407041271868, 0.17195472673072956, 0.8262460325651432,
        }, adapted.Predict(Rows(QueryX)).ToArray(), 1e-10);

        // The support MSE falls from the base model's 1.2624 to the class-mean head's 0.0177 (the issue's 0.018).
        Assert.Equal(1.2624335505879893, SupportMse(Model().Predict(Rows(SupportX))), 10);
        Assert.Equal(0.017721472680227272, SupportMse(adapted.Predict(Rows(SupportX))), 10);
    }

    [Fact]
    public void Cnap_task_representation_pools_every_support_example()
    {
        var algorithm = new CNAPAlgorithm<double, Matrix<double>, Tensor<double>>(
            new CNAPOptions<double, Matrix<double>, Tensor<double>>(Model()) { RepresentationDimension = 3, HiddenDimension = 3, RandomSeed = 7 });
        var encode = typeof(CNAPAlgorithm<double, Matrix<double>, Tensor<double>>).GetMethod("EncodeTask", Private);
        Assert.NotNull(encode);
        double[] Encode(double[,] x, int[] labels) =>
            ((Vector<double>?)encode?.Invoke(algorithm, new object[] { Rows(x), OneHot(labels) }))?.ToArray() ?? Array.Empty<double>();

        var reference = Encode(SupportX, SupportLabels);

        // Reordering the support set leaves a pooled representation unchanged.
        var reversedX = new double[6, 3];
        for (int r = 0; r < 6; r++) for (int c = 0; c < 3; c++) reversedX[r, c] = SupportX[5 - r, c];
        AssertClose(reference, Encode(reversedX, Enumerable.Reverse(SupportLabels).ToArray()), 1e-12);

        // Changing the last support example (never read before the fix) changes it.
        var changedX = (double[,])SupportX.Clone();
        changedX[5, 2] = -1.0;
        Assert.True(reference.Zip(Encode(changedX, SupportLabels), (a, b) => Math.Abs(a - b)).Max() > 1e-6);
    }

    // ---------- 2. ETPN ----------

    [Fact]
    public void Etpn_inner_loop_never_reads_the_query_labels()
    {
        var algorithm = new ETPNAlgorithm<double, Matrix<double>, Tensor<double>>(
            new ETPNOptions<double, Matrix<double>, Tensor<double>>(Model())
            {
                InnerLearningRate = 0.1, OuterLearningRate = 0.05, AdaptationSteps = 2, GradientClipThreshold = null,
                RandomSeed = 7, LossFunction = new MeanSquaredErrorLoss<double>(), TransformDim = 3,
            });
        var init = algorithm.BaseModel.GetParameters();

        var original = algorithm.AdaptParameters(Episode(), init).ToArray();
        var relabeledQuery = algorithm.AdaptParameters(Episode(queryLabels: new[] { 2, 2, 0, 1, 0, 1 }), init).ToArray();
        AssertClose(original, relabeledQuery, 0.0);

        // MetaTrain and Adapt share the inner loop, and Adapt predicts with its result.
        var adapted = algorithm.Adapt(Episode());
        var model = Model();
        model.SetParameters(new Vector<double>(original));
        AssertClose(model.Predict(Rows(QueryX)).ToArray(), adapted.Predict(Rows(QueryX)).ToArray(), 1e-12);
        AssertClose(init.ToArray(), algorithm.BaseModel.GetParameters().ToArray(), 0.0);
    }

    // ---------- 3. AutoLoRA ----------

    [Fact]
    public void AutoLoRA_adapt_works_on_a_copy_and_is_repeatable()
    {
        var algorithm = new AutoLoRAAlgorithm<double, Matrix<double>, Tensor<double>>(
            new AutoLoRAOptions<double, Matrix<double>, Tensor<double>>(Model())
            {
                InnerLearningRate = 0.1, AdaptationSteps = 2, GradientClipThreshold = null, RandomSeed = 7,
                LossFunction = new MeanSquaredErrorLoss<double>(), NumRankGroups = 3, MaxRank = 3,
            });
        var components = Field<Vector<double>>(algorithm, "_rankComponents").ToArray();

        var first = algorithm.Adapt(Episode()).Predict(Rows(QueryX)).ToArray();
        var second = algorithm.Adapt(Episode()).Predict(Rows(QueryX)).ToArray();

        AssertClose(first, second, 0.0);
        AssertClose(components, Field<Vector<double>>(algorithm, "_rankComponents").ToArray(), 0.0);
    }

    // ---------- 4. InContextRL ----------

    [Fact]
    public void InContextRL_adapt_takes_support_gradient_steps()
    {
        var algorithm = new InContextRLAlgorithm<double, Matrix<double>, Tensor<double>>(
            new InContextRLOptions<double, Matrix<double>, Tensor<double>>(Model())
            {
                InnerLearningRate = 0.1, AdaptationSteps = 2, GradientClipThreshold = null, RandomSeed = 7,
                LossFunction = new MeanSquaredErrorLoss<double>(), ContextEmbeddingDim = 3,
            });
        // With the learned modulation at zero, the adapted weights are exactly the support-gradient descent.
        var modulation = Field<Vector<double>>(algorithm, "_modulationParams");
        SetField(algorithm, "_modulationParams", new Vector<double>(modulation.Length));

        var adapted = algorithm.Adapt(Episode());
        AssertClose(GradientDescentQueryScores, adapted.Predict(Rows(QueryX)).ToArray(), 1e-10);
        Assert.Equal(0.413283024215203, SupportMse(adapted.Predict(Rows(SupportX))), 10);
    }

    // ---------- 5. OpenMAMLPlus ----------

    private static OpenMAMLPlusAlgorithm<double, Matrix<double>, Tensor<double>> OpenMaml() =>
        new(new OpenMAMLPlusOptions<double, Matrix<double>, Tensor<double>>(Model())
        {
            InnerLearningRate = 0.1, OuterLearningRate = 0.05, AdaptationSteps = 2, GradientClipThreshold = null,
            RandomSeed = 7, LossFunction = new MeanSquaredErrorLoss<double>(), LearnPerParamLR = false,
        });

    [Fact]
    public void OpenMamlPlus_adapt_returns_the_plain_inner_loop_result()
    {
        var adapted = OpenMaml().Adapt(Episode());
        AssertClose(GradientDescentQueryScores, adapted.Predict(Rows(QueryX)).ToArray(), 1e-10);
    }

    [Fact]
    public void OpenMamlPlus_meta_gradient_includes_the_multi_step_and_entropy_terms()
    {
        var algorithm = OpenMaml();
        algorithm.MetaTrain(Batch());

        // theta_0 - 0.05 * mean_tasks[grad L_q(theta_2) + 0.5 grad L_q(theta_1) + 0.1 grad H(f(x_q; theta_2))], with H the
        // mean over query examples of each row's softmax entropy (an analytic replica of the update; the flattened
        // single-softmax entropy it used before coupled the examples).
        AssertClose(new[]
        {
            0.13907657729131076, 0.4037063533771381, 0.4337344365819033, 0.22658752277085997, -0.0845820890072667, -0.36335404641245617,
            -0.4404627721670866, -0.3025305901903964, 0.02488243901787461, 0.33214174499339316, 0.4993280062611283, 0.38898776182898903,
        }, algorithm.BaseModel.GetParameters().ToArray(), 1e-10);
    }

    // ---------- 6. PACOH / MetaPACOH ----------

    private static readonly double[][] AdaptedPosteriors =
    {
        new[] { 0.3, 0.1, 0.2, -0.4 }, new[] { 0.5, -0.3, 0.1, 0.2 }, new[] { -0.1, 0.0, 0.6, 0.3 },
    };

    [Fact]
    public void Pacoh_prior_mean_gradient_includes_the_kl_term()
    {
        var algorithm = new PACOHAlgorithm<double, Matrix<double>, Tensor<double>>(
            new PACOHOptions<double, Matrix<double>, Tensor<double>>(new LinearEmbeddingModel(1, 2)) { KLCoefficient = 0.7, Delta = 0.1 });
        SetField(algorithm, "_priorMean", new Vector<double>(new[] { 0.1, -0.2, 0.3, 0.05 }));
        SetField(algorithm, "_priorLogVar", new Vector<double>(new[] { 0.0, -0.5, 0.4, 1.0 }));

        var gradient = algorithm.BoundPenaltyMeanGradient(AdaptedPosteriors.Select(v => new Vector<double>(v)).ToList(), 3);

        // torch autograd of (0.7 / 3) (KL(N(mu_Q, var_Q) || N(mu_P, var_P)) + ln(2 sqrt(3) / 0.1)) with respect to mu_P.
        AssertClose(new[] { -0.031111111108, -0.051293550635547115, 0.0, 0.0014306422711696462 }, gradient.ToArray(), 1e-10);
    }

    [Fact]
    public void MetaPacoh_prior_mean_gradient_includes_the_kl_term()
    {
        var algorithm = new MetaPACOHAlgorithm<double, Matrix<double>, Tensor<double>>(
            new MetaPACOHOptions<double, Matrix<double>, Tensor<double>>(new LinearEmbeddingModel(1, 2))
            {
                KLCoefficient = 0.7, Delta = 0.1, NumPriorGroups = 2,
            });
        SetField(algorithm, "_priorMean", new Vector<double>(new[] { 0.1, -0.2, 0.3, 0.05 }));
        SetField(algorithm, "_groupLogVars", new Vector<double>(new[] { 0.2, -0.6 }));

        var gradient = algorithm.BoundPenaltyMeanGradient(AdaptedPosteriors.Select(v => new Vector<double>(v)).ToList(), 3);

        // Group variances exp(0.2) for parameters 0-1 and exp(-0.6) for 2-3 (torch autograd).
        AssertClose(new[] { -0.02547162342700733, -0.02547162342700733, 0.0, 0.007086017555783048 }, gradient.ToArray(), 1e-10);
    }

    // ---------- 7. MetaDiff / MetaDDPM strided sampling ----------

    private static Vector<double> LinearAlphasCumprod()
    {
        var values = new double[50];
        double product = 1.0;
        for (int i = 0; i < 50; i++)
        {
            product *= 1.0 - (1e-4 + (0.02 - 1e-4) * i / 49.0);
            values[i] = product;
        }
        return new Vector<double>(values);
    }

    private static readonly double[] Sample = { 0.7, -1.2, 0.3, 2.0 };
    private static readonly double[] Epsilon = { 0.5, -0.4, 1.1, -0.9 };
    private static readonly double[] Noise = { 0.2, -1.0, 0.6, 0.3 };

    private static double[] Jump(int t, bool posteriorVariance) =>
        RespacedDiffusion<double>.Step(new Vector<double>(Sample), new Vector<double>(Epsilon), LinearAlphasCumprod(), t, 5,
            posteriorVariance, _ => new Vector<double>(Noise)).ToArray();

    [Fact]
    public void Respaced_jumps_match_diffusers_ddpm_with_strided_timesteps()
    {
        // DDPMScheduler(50, linear 1e-4..0.02, clip_sample=False) with timesteps [49, 44, ..., 4], fed the same noise.
        AssertClose(new[] { 0.7137220893769518, -1.4774381753320842, 0.3133541027041864, 2.3214940879531736 }, Jump(49, true), 1e-9);
        AssertClose(new[] { 0.7186124912936062, -1.5018901849153559, 0.32802530845414934, 2.328829690828155 }, Jump(49, false), 1e-9);

        // The last jump (4 -> -1) adds no noise: both variances give diffusers' fixed_small result, the x_0 estimate.
        var last = new[] { 0.6677815091326755, -1.1756873975363544, 0.22628632669959658, 2.0654413146844615 };
        AssertClose(last, Jump(4, true), 1e-9);
        AssertClose(last, Jump(4, false), 1e-9);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void Respaced_sampling_with_a_perfect_noise_predictor_returns_the_clean_sample(bool posteriorVariance)
    {
        var alphasCumprod = LinearAlphasCumprod();
        var clean = new[] { 0.4, -0.8, 1.3, 0.05 };
        var random = new Random(3);
        Vector<double> Gaussian(int n) => new(Enumerable.Range(0, n).Select(_ =>
            Math.Sqrt(-2 * Math.Log(1 - random.NextDouble())) * Math.Cos(2 * Math.PI * random.NextDouble())).ToArray());

        var x = Gaussian(4);
        for (int t = 49; t >= 0; t -= 5)
        {
            double a = alphasCumprod[t];
            // The noise that takes the clean sample to x at timestep t.
            var eps = new Vector<double>(Enumerable.Range(0, 4).Select(i => (x[i] - Math.Sqrt(a) * clean[i]) / Math.Sqrt(1 - a)).ToArray());
            x = RespacedDiffusion<double>.Step(x, eps, alphasCumprod, t, 5, posteriorVariance, Gaussian);
        }

        AssertClose(clean, x.ToArray(), 1e-10);
    }

    // ---------- 8. LFT ----------

    [Fact]
    public void Lft_reports_the_head_cross_entropy()
    {
        var algorithm = new LFTAlgorithm<double, Matrix<double>, Tensor<double>>(
            new LFTOptions<double, Matrix<double>, Tensor<double>>(Model())
            {
                FeatureDimension = 3, OutputDimension = 3, InnerLearningRate = 0.1, OuterLearningRate = 0.05,
                AdaptationSteps = 2, GradientClipThreshold = null, RandomSeed = 7, LearnTransformationHyperparameters = false,
            });

        double loss = algorithm.MetaTrain(Batch());

        // A mean categorical cross-entropy over 3 classes from a small random head: near ln 3, never hundreds.
        Assert.False(double.IsNaN(loss) || double.IsInfinity(loss));
        Assert.InRange(loss, 0.0, 10.0);
    }

    // ---------- 9. NTM ----------

    [Fact(Timeout = 120000)]
    public async System.Threading.Tasks.Task Ntm_meta_train_finishes_quickly_on_a_small_episode()
    {
        await System.Threading.Tasks.Task.Yield();
        var algorithm = new NTMAlgorithm<double, Matrix<double>, Tensor<double>>(
            new NTMOptions<double, Matrix<double>, Tensor<double>>(Model())
            {
                NumClasses = 3, InnerLearningRate = 0.1, OuterLearningRate = 0.05, GradientClipThreshold = null, RandomSeed = 7,
            });

        // The controller reads one class index per example (Santoro et al. 2016).
        static Tensor<double> Indices(int[] labels) => new(new[] { labels.Length }, new Vector<double>(labels.Select(l => (double)l).ToArray()));
        var episode = new MetaLearningTask<double, Matrix<double>, Tensor<double>>
        {
            SupportSetX = Rows(SupportX), SupportSetY = Indices(SupportLabels), QuerySetX = Rows(QueryX), QuerySetY = Indices(QueryLabels),
            NumWays = 3, NumShots = 2, NumQueryPerClass = 2, Name = "issue-3034-ntm",
        };

        var watch = Stopwatch.StartNew();
        double loss = algorithm.MetaTrain(new TaskBatch<double, Matrix<double>, Tensor<double>>(
            new IMetaLearningTask<double, Matrix<double>, Tensor<double>>[] { episode }));
        watch.Stop();

        Assert.False(double.IsNaN(loss) || double.IsInfinity(loss));
        Assert.True(watch.Elapsed < TimeSpan.FromSeconds(30), $"MetaTrain took {watch.Elapsed}.");
    }
}
