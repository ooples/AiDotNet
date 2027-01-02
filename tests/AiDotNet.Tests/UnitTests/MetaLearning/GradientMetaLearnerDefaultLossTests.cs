using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using AiDotNet.ActivationFunctions;
using AiDotNet.Data.Structures;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.MetaLearning;
using AiDotNet.MetaLearning.Algorithms;
using AiDotNet.MetaLearning.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.IntegrationTests.MetaLearning;
using Xunit;

namespace AiDotNet.Tests.UnitTests.MetaLearning;

/// <summary>
/// Issue #2979: gradient-based classification meta-learners defaulted to categorical cross-entropy, which reads the
/// model's outputs as probabilities and clamps them at epsilon. On a network that outputs raw scores, every score at
/// or below zero got no gradient, so the inner loop could not follow the support labels (see
/// <see cref="GradientMetaLearnerRelabelTests"/> for OpenMAML and BayProNet on the relabeled episode). Every one of
/// these learners, built with only a raw-score meta-model, must default to softmax cross-entropy on its scores.
/// </summary>
public class GradientMetaLearnerDefaultLossTests
{
    public static TheoryData<string> Algorithms() => new()
    {
        "ACL",
        "ActiveTransFSL",
        "AutoLoRA",
        "BMAML",
        "BayTransProto",
        "DiscoRL",
        "DynamicTaskSampling",
        "ETPN",
        "FreqPrior",
        "FreqPrompt",
        "HyperCLIP",
        "HyperMAML",
        "ICMFusion",
        "JMP",
        "LFT",
        "LoRARecycle",
        "MAMLPlusPlus",
        "MCL",
        "MOCA",
        "MPTS",
        "MetaCollaborative",
        "MetaDiff",
        "MetaFDMixup",
        "MetaLoRA",
        "MetaLoRABank",
        "MetaPACOH",
        "MetaTask",
        "OML",
        "OpenMAMLPlus",
        "PACOH",
        "RecurrentHyperNet",
        "SDCL",
        "SImPa",
        "SparseMAML",
        "TaskCondHyperNet",
        "UnsupervisedMetaLearn",
        "WarpGrad",
        "iTAML",
    };

    private static NeuralNetwork<double> RawScoreNetwork()
    {
        var net = new NeuralNetwork<double>(new NeuralNetworkArchitecture<double>(InputType.OneDimensional,
            NeuralNetworkTaskType.Regression, inputSize: 3, outputSize: 3,
            layers: new List<ILayer<double>> { new DenseLayer<double>(3) }) { RandomSeed = 3 });
        net.Predict(new Tensor<double>(new[] { 1, 3 }));
        return net;
    }

    private static readonly Assembly Library = typeof(MAMLAlgorithm<,,>).Assembly;

    /// <summary>
    /// Builds the algorithm from its options' defaults over a raw-score model, trying the model shapes it accepts, and
    /// returns it with the model's output type.
    /// </summary>
    private static (object Algorithm, Type Output) Create(string name)
    {
        var algorithmType = Library.GetTypes().Single(t => t.Name == name + "Algorithm`3");
        var optionsType = Library.GetTypes().Single(t => t.Name == name + "Options`3");
        var candidates = new (Type[] Args, Func<object> Model)[]
        {
            (new[] { typeof(double), typeof(Tensor<double>), typeof(Tensor<double>) }, RawScoreNetwork),
            (new[] { typeof(double), typeof(Matrix<double>), typeof(Tensor<double>) }, () => new TensorEmbeddingModel(3, 3)),
            (new[] { typeof(double), typeof(Matrix<double>), typeof(Vector<double>) }, () => new LinearVectorModel(3)),
        };
        Exception? last = null;
        foreach (var (args, model) in candidates)
        {
            try
            {
                var options = Activator.CreateInstance(optionsType.MakeGenericType(args), model())!;
                return (Activator.CreateInstance(algorithmType.MakeGenericType(args), options)!, args[2]);
            }
            catch (Exception e)
            {
                last = e is TargetInvocationException { InnerException: not null } t ? t.InnerException : e;
            }
        }

        throw new InvalidOperationException($"{name} could not be built over a raw-score model: {last?.Message}", last);
    }

    internal static object? Loss(object algorithm)
    {
        for (var type = algorithm.GetType(); type is not null; type = type.BaseType)
        {
            if (type.IsGenericType && type.GetGenericTypeDefinition() == typeof(MetaLearnerBase<,,>))
            {
                return type.GetField("LossFunction", BindingFlags.Instance | BindingFlags.NonPublic)!.GetValue(algorithm);
            }
        }

        throw new InvalidOperationException("Not a MetaLearnerBase.");
    }

    [Theory]
    [Trait("category", "unit")]
    [MemberData(nameof(Algorithms))]
    public void Default_loss_is_softmax_cross_entropy_on_raw_scores(string name)
    {
        // A Vector output is one raw score per example, so its classifier is binary: logistic loss on the score.
        var (algorithm, output) = Create(name);
        var loss = Loss(algorithm);
        if (output == typeof(Vector<double>))
        {
            Assert.True(loss is BinaryCrossEntropyWithLogitsLoss<double>,
                $"{name} defaults to {loss?.GetType().Name} on one raw score per example.");
        }
        else
        {
            Assert.True(loss is CrossEntropyWithLogitsLoss<double>,
                $"{name} defaults to {loss?.GetType().Name}, which reads raw scores as probabilities.");
        }
    }

    private static NeuralNetwork<double> Network(int outputs, ILayer<double> head)
    {
        var net = new NeuralNetwork<double>(new NeuralNetworkArchitecture<double>(InputType.OneDimensional,
            NeuralNetworkTaskType.Regression, inputSize: 3, outputSize: outputs,
            layers: new List<ILayer<double>> { head }) { RandomSeed = 3 });
        net.Predict(new Tensor<double>(new[] { 1, 3 }));
        return net;
    }

    private static object? OmlLoss(NeuralNetwork<double> net)
        => Loss(new OMLAlgorithm<double, Tensor<double>, Tensor<double>>(new OMLOptions<double, Tensor<double>, Tensor<double>>(net)));

    /// <summary>
    /// The default is read from the network's output layer, not its training loss (here mean squared error): a softmax
    /// layer outputs probabilities, a one-unit sigmoid layer one probability, and a one-unit layer without either one raw
    /// score. Softmax over a single score is always 1, so softmax cross-entropy would give that classifier no gradient.
    /// </summary>
    [Fact]
    [Trait("category", "unit")]
    public void Default_loss_follows_the_output_layer()
    {
        Assert.IsType<CategoricalCrossEntropyLoss<double>>(
            OmlLoss(Network(3, new DenseLayer<double>(3, (IVectorActivationFunction<double>)new SoftmaxActivation<double>()))));
        Assert.IsType<BinaryCrossEntropyLoss<double>>(
            OmlLoss(Network(1, new DenseLayer<double>(1, (IActivationFunction<double>)new SigmoidActivation<double>()))));
        Assert.IsType<BinaryCrossEntropyWithLogitsLoss<double>>(
            OmlLoss(Network(1, new DenseLayer<double>(1, (IActivationFunction<double>)new IdentityActivation<double>()))));
        Assert.IsType<CrossEntropyWithLogitsLoss<double>>(
            OmlLoss(Network(3, new DenseLayer<double>(3, (IActivationFunction<double>)new IdentityActivation<double>()))));
    }

    /// <summary>
    /// A default loss is chosen again when SetMetaModel replaces the meta-model, so a probability-output replacement is
    /// not scored with a second softmax; a loss the caller set is kept.
    /// </summary>
    [Fact]
    [Trait("category", "unit")]
    public void SetMetaModel_chooses_the_default_loss_again_and_keeps_a_supplied_one()
    {
        var softmax = Network(3, new DenseLayer<double>(3, (IVectorActivationFunction<double>)new SoftmaxActivation<double>()));
        var learner = new LoRARecycleAlgorithm<double, Tensor<double>, Tensor<double>>(
            new LoRARecycleOptions<double, Tensor<double>, Tensor<double>>(RawScoreNetwork()));
        Assert.IsType<CrossEntropyWithLogitsLoss<double>>(Loss(learner));
        learner.SetMetaModel(softmax);
        Assert.IsType<CategoricalCrossEntropyLoss<double>>(Loss(learner));

        var supplied = new MeanSquaredErrorLoss<double>();
        var configured = new LoRARecycleAlgorithm<double, Tensor<double>, Tensor<double>>(
            new LoRARecycleOptions<double, Tensor<double>, Tensor<double>>(RawScoreNetwork()) { LossFunction = supplied });
        configured.SetMetaModel(softmax);
        Assert.Same(supplied, Loss(configured));
    }
}

/// <summary>
/// Issue #2979: gradient-based learners that adapt by inner-loop steps on the support set must follow relabeled support
/// labels. The episode is the issue's 3-way 2-shot episode; the network is one Dense(3) layer set to the identity, so
/// its outputs are raw scores (no softmax). Relabeling 0 -> 2, 1 -> 0, 2 -> 1 makes the reference answer (numpy
/// nearest centroid, and MAML with the same 10 steps at rate 0.5) [2, 0, 1, 2, 0, 1]. OpenMAML and BayProNet scored
/// those raw outputs with categorical cross-entropy, which clamps every score at or below zero to epsilon: those
/// scores got no gradient and both predicted [0, 0, 2, 0, 0, 2].
/// </summary>
public class GradientMetaLearnerRelabelTests
{
    private static readonly double[,] SupportX = { { 3, 0.2, 0 }, { 2.8, -0.1, 0.3 }, { 0.1, 3, 0.2 }, { -0.2, 3.1, 0 }, { 0, 0.3, 2.9 }, { 0.2, 0, 3.2 } };
    private static readonly int[] SupportY = { 0, 0, 1, 1, 2, 2 };
    private static readonly double[,] QueryX = { { 2.9, 0.1, 0.1 }, { 0.1, 2.7, -0.1 }, { 0.2, 0.1, 3.0 }, { 3.1, 0.3, -0.2 }, { -0.1, 3.2, 0.2 }, { 0.1, -0.2, 2.8 } };
    private static readonly int[] QueryY = { 0, 1, 2, 0, 1, 2 };

    private static Tensor<double> T(double[,] a) { var t = new Tensor<double>(new[] { a.GetLength(0), a.GetLength(1) }); for (int i = 0; i < a.GetLength(0); i++) for (int j = 0; j < a.GetLength(1); j++) t[i, j] = a[i, j]; return t; }

    private static Tensor<double> L(int[] y, int[] r, bool oneHot)
    {
        if (!oneHot) return new Tensor<double>(new[] { y.Length }, new Vector<double>(y.Select(v => (double)r[v]).ToArray()));
        var t = new Tensor<double>(new[] { y.Length, 3 }); for (int i = 0; i < y.Length; i++) t[i, r[y[i]]] = 1; return t;
    }

    private static NeuralNetwork<double> Net()
    {
        var net = new NeuralNetwork<double>(new NeuralNetworkArchitecture<double>(InputType.OneDimensional,
            NeuralNetworkTaskType.Regression, inputSize: 3, outputSize: 3,
            layers: new List<ILayer<double>> { new DenseLayer<double>(3) }) { RandomSeed = 3 });
        net.Predict(new Tensor<double>(new[] { 1, 3 }));
        net.SetParameters(new Vector<double>(new double[] { 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0 }));
        return net;
    }

    private static MetaLearningTask<double, Tensor<double>, Tensor<double>> Task(int[] r, bool oneHot) => new()
    {
        SupportSetX = T(SupportX), QuerySetX = T(QueryX), SupportSetY = L(SupportY, r, oneHot), QuerySetY = L(QueryY, r, oneHot),
        NumWays = 3, NumShots = 2, NumQueryPerClass = 2
    };

    private static readonly int[] Relabel = { 2, 0, 1 };
    private static readonly int[] Expected = { 2, 0, 1, 2, 0, 1 };

    private static int[] Argmax(IModel<Tensor<double>, Tensor<double>, AiDotNet.Models.ModelMetadata<double>> adapted)
    {
        var p = adapted.Predict(T(QueryX)).ToArray();
        Assert.Equal(18, p.Length);
        return Enumerable.Range(0, 6).Select(i => Enumerable.Range(0, 3).OrderByDescending(k => p[i * 3 + k]).First()).ToArray();
    }

    [Theory]
    [Trait("category", "unit")]
    [InlineData(true)]
    [InlineData(false)]
    public void OpenMAML_follows_relabeled_support_labels(bool oneHot)
    {
        var learner = new OpenMAMLAlgorithm<double, Tensor<double>, Tensor<double>>(
            new OpenMAMLOptions<double, Tensor<double>, Tensor<double>>(Net()) { InnerLearningRate = 0.5, AdaptationSteps = 10, Seed = 7 });
        Assert.Equal(Expected, Argmax(learner.Adapt(Task(Relabel, oneHot))));
    }

    [Theory]
    [Trait("category", "unit")]
    [InlineData(true)]
    [InlineData(false)]
    public void BayProNet_follows_relabeled_support_labels(bool oneHot)
    {
        var learner = new BayProNetAlgorithm<double, Tensor<double>, Tensor<double>>(
            new BayProNetOptions<double, Tensor<double>, Tensor<double>>(Net()) { InnerLearningRate = 0.5, AdaptationSteps = 10, Seed = 7 });
        Assert.Equal(Expected, Argmax(learner.Adapt(Task(Relabel, oneHot))));
    }

    /// <summary>
    /// MAML with a raw-score network uses that network's loss (mean squared error). Class-index labels [n] against
    /// scores [n, 3] threw "Tensor shapes must match"; they are now one-hot encoded for that loss, so index labels give
    /// the same adaptation as one-hot labels and follow the relabeled support set.
    /// </summary>
    [Fact]
    [Trait("category", "unit")]
    public void MAML_with_class_index_labels_adapts_like_one_hot_labels()
    {
        MAMLAlgorithm<double, Tensor<double>, Tensor<double>> Learner() => new(
            new MAMLOptions<double, Tensor<double>, Tensor<double>>(Net()) { InnerLearningRate = 0.5, AdaptationSteps = 10, Seed = 7 });
        var indexScores = Learner().Adapt(Task(Relabel, oneHot: false)).Predict(T(QueryX)).ToArray();
        var oneHotScores = Learner().Adapt(Task(Relabel, oneHot: true)).Predict(T(QueryX)).ToArray();
        Assert.Equal(oneHotScores.Length, indexScores.Length);
        for (int i = 0; i < indexScores.Length; i++) Assert.Equal(oneHotScores[i], indexScores[i], 10);
        Assert.Equal(Expected, Argmax(Learner().Adapt(Task(Relabel, oneHot: false))));
    }

    private static double QueryLoss(object learner, Tensor<double> predictions, Tensor<double> targets)
    {
        for (var type = learner.GetType(); type is not null; type = type.BaseType)
        {
            var method = type.GetMethod("ComputeLossFromOutput", BindingFlags.Instance | BindingFlags.NonPublic, null,
                new[] { typeof(Tensor<double>), typeof(Tensor<double>) }, null);
            if (method is not null) return (double)method.Invoke(learner, new object[] { predictions, targets })!;
        }

        throw new InvalidOperationException("No ComputeLossFromOutput.");
    }

    /// <summary>
    /// Softmax cross-entropy on a batch of score rows is the mean of the rows' losses, for one-hot and class-index
    /// targets alike: two rows of three zero scores give log 3. Scoring the flattened batch took one softmax over all six
    /// scores (2 log 6 with one-hot targets) and threw on class-index targets.
    /// </summary>
    [Fact]
    [Trait("category", "unit")]
    public void Query_loss_is_the_mean_over_rows_for_one_hot_and_class_index_targets()
    {
        var learner = new OpenMAMLAlgorithm<double, Tensor<double>, Tensor<double>>(
            new OpenMAMLOptions<double, Tensor<double>, Tensor<double>>(Net()));
        var zeros = new Tensor<double>(new[] { 2, 3 });
        Assert.Equal(Math.Log(3), QueryLoss(learner, zeros, L(new[] { 0, 2 }, new[] { 0, 1, 2 }, oneHot: true)), 12);
        Assert.Equal(Math.Log(3), QueryLoss(learner, zeros, L(new[] { 0, 2 }, new[] { 0, 1, 2 }, oneHot: false)), 12);
    }

    /// <summary>The outer step descends the whole loss MetaTrain reports, the penalty for overconfident queries included.</summary>
    [Fact]
    [Trait("category", "unit")]
    public void OpenMAML_descends_the_penalty_it_reports()
    {
        const double Rate = 1e-3, Nudge = 1e-5;
        (double Loss, Vector<double> After) Step(Vector<double> start)
        {
            var net = Net();
            net.SetParameters(start);
            var loss = new OpenMAMLAlgorithm<double, Tensor<double>, Tensor<double>>(
                    new OpenMAMLOptions<double, Tensor<double>, Tensor<double>>(net)
                    {
                        AdaptationSteps = 0, OuterLearningRate = Rate, GradientClipThreshold = null, OpenSetTaskFraction = 1, OpenSetThreshold = 1, Seed = 7
                    })
                .MetaTrain(new TaskBatch<double, Tensor<double>, Tensor<double>>(new[] { Task(Relabel, oneHot: false) }));
            return (loss, net.GetParameters());
        }

        var start = Net().GetParameters();
        var after = Step(start).After;
        for (int i = 0; i < start.Length; i++)
        {
            Vector<double> up = start.Clone(), down = start.Clone();
            up[i] += Nudge;
            down[i] -= Nudge;
            Assert.Equal((Step(up).Loss - Step(down).Loss) / (2 * Nudge), (start[i] - after[i]) / Rate, 5);
        }
    }

    /// <summary>A new task has no query labels, so the transductive steps give the same result whatever these labels say.</summary>
    [Fact]
    [Trait("category", "unit")]
    public void Transductive_steps_do_not_read_the_query_labels()
    {
        var told = Task(Relabel, oneHot: false);
        var misled = Task(Relabel, oneHot: false);
        misled.QuerySetY = L(QueryY, new[] { 1, 2, 0 }, oneHot: false);

        double[] Active(MetaLearningTask<double, Tensor<double>, Tensor<double>> task, int steps)
        {
            var net = Net();
            return new ActiveTransFSLAlgorithm<double, Tensor<double>, Tensor<double>>(
                    new ActiveTransFSLOptions<double, Tensor<double>, Tensor<double>>(net) { TransductiveRefinementSteps = steps, Seed = 7 })
                .Refine(task, net.GetParameters()).ToArray();
        }

        double[] Bayesian(MetaLearningTask<double, Tensor<double>, Tensor<double>> task, int steps)
        {
            var net = Net();
            return new BayTransProtoAlgorithm<double, Tensor<double>, Tensor<double>>(
                    new BayTransProtoOptions<double, Tensor<double>, Tensor<double>>(net) { TransductiveSteps = steps, Seed = 7 })
                .AdaptPosteriorMean(task, net.GetParameters(), 0.01).ToArray();
        }

        Assert.Equal(Active(told, 3), Active(misled, 3));
        Assert.NotEqual(Active(told, 0), Active(told, 3));
        Assert.Equal(Bayesian(told, 3), Bayesian(misled, 3));
        Assert.NotEqual(Bayesian(told, 0), Bayesian(told, 3));

        // The queries' inputs do drive the refinement: with the support set unchanged, other queries give other
        // parameters. A refinement that used only the support gradient would give the same ones.
        var moved = Task(Relabel, oneHot: false);
        var otherQueries = (double[,])QueryX.Clone();
        for (int r = 0; r < otherQueries.GetLength(0); r++)
            for (int c = 0; c < otherQueries.GetLength(1); c++)
                otherQueries[r, c] = otherQueries[r, (c + 1) % otherQueries.GetLength(1)] * 0.5 + 0.3 * r;
        moved.QuerySetX = T(otherQueries);
        Assert.NotEqual(Active(told, 3), Active(moved, 3));
        Assert.NotEqual(Bayesian(told, 3), Bayesian(moved, 3));
    }

    /// <summary>
    /// TIM's transductive term (Boudiaf et al. 2020, eq. 3) over several queries: 0.1 times the mean entropy of each
    /// query's prediction, minus the entropy of their mean prediction. Its value and its gradient with respect to the
    /// scores are checked against a direct computation and finite differences.
    /// </summary>
    [Fact]
    [Trait("category", "unit")]
    public void The_transductive_entropy_is_that_of_TIM_and_its_gradient_matches_finite_differences()
    {
        const int Rows = 3, Classes = 3;
        const double Conditional = 0.1, Marginal = -1.0, Nudge = 1e-6;
        double[] scores = { 1.2, -0.4, 0.3, 0.1, 0.9, -1.1, -0.5, 0.2, 1.4 };
        var loss = new WeightedEntropyLoss<double>(Rows, probabilities: false, Conditional, Marginal);

        double Expected(double[] z)
        {
            var p = new double[Rows, Classes];
            var mean = new double[Classes];
            double conditional = 0;
            for (int r = 0; r < Rows; r++)
            {
                double max = Enumerable.Range(0, Classes).Max(c => z[r * Classes + c]);
                double sum = Enumerable.Range(0, Classes).Sum(c => Math.Exp(z[r * Classes + c] - max));
                for (int c = 0; c < Classes; c++)
                {
                    p[r, c] = Math.Exp(z[r * Classes + c] - max) / sum;
                    conditional -= p[r, c] * Math.Log(p[r, c]) / Rows;
                    mean[c] += p[r, c] / Rows;
                }
            }

            double marginal = -mean.Sum(m => m * Math.Log(m));
            return (Conditional * conditional) + (Marginal * marginal);
        }

        var predicted = new Tensor<double>(new[] { Rows, Classes }, new Vector<double>(scores));
        var blank = new Tensor<double>(new[] { Rows, 1 });
        Assert.Equal(Expected(scores), loss.CalculateLoss(predicted.ToVector(), blank.ToVector()), 12);

        var gradient = loss.CalculateLossAndGradientGpu(predicted, blank).Gradient.ToArray();
        Assert.Equal(scores.Length, gradient.Length);
        for (int i = 0; i < scores.Length; i++)
        {
            double[] up = (double[])scores.Clone(), down = (double[])scores.Clone();
            up[i] += Nudge;
            down[i] -= Nudge;
            Assert.Equal((Expected(up) - Expected(down)) / (2 * Nudge), gradient[i], 6);
        }
    }

    /// <summary>MetaTrain reports the same query loss for class-index labels as for the equivalent one-hot labels.</summary>
    [Fact]
    [Trait("category", "unit")]
    public void MetaTrain_scores_class_index_labels_like_one_hot_labels()
    {
        double Train(bool oneHot) => new OpenMAMLAlgorithm<double, Tensor<double>, Tensor<double>>(
                new OpenMAMLOptions<double, Tensor<double>, Tensor<double>>(Net()) { InnerLearningRate = 0.5, AdaptationSteps = 3, Seed = 7 })
            .MetaTrain(new TaskBatch<double, Tensor<double>, Tensor<double>>(new[] { Task(Relabel, oneHot) }));
        double oneHotLoss = Train(oneHot: true);
        Assert.True(oneHotLoss > 0 && !double.IsInfinity(oneHotLoss), $"query loss {oneHotLoss}");
        Assert.Equal(oneHotLoss, Train(oneHot: false), 9);
    }

    /// <summary>
    /// BayProNet's posterior averages the draws' class probabilities and returns their logarithms, so its softmax
    /// cross-entropy scores the averaged distribution itself rather than a softmax of probabilities.
    /// </summary>
    [Fact]
    [Trait("category", "unit")]
    public void BayProNet_posterior_returns_log_probabilities_of_the_average()
    {
        var learner = new BayProNetAlgorithm<double, Tensor<double>, Tensor<double>>(
            new BayProNetOptions<double, Tensor<double>, Tensor<double>>(Net()) { InnerLearningRate = 0.5, AdaptationSteps = 10, Seed = 7 });
        var output = learner.Adapt(Task(Relabel, oneHot: true)).Predict(T(QueryX));
        for (int i = 0; i < 6; i++)
        {
            double mass = Math.Exp(output[i, 0]) + Math.Exp(output[i, 1]) + Math.Exp(output[i, 2]);
            Assert.Equal(1.0, mass, 9);
        }
    }
}
