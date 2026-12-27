using System;
using System.Linq;
using AiDotNet.ActivationFunctions;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.SelfSupervisedLearning;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ModelFamilyTests.Base;
using Xunit;

namespace AiDotNet.Tests.SelfSupervisedLearning;

/// <summary>
/// What a self-supervised training step promises beyond moving the weights: it runs at the configured schedule's rate,
/// applies the configured weight decay for every optimizer, rejects configurations it cannot honour, and its heads are
/// written in place and keep running statistics for evaluation.
/// </summary>
public class SelfSupervisedTrainingContractTests
{
    private static Tensor<double> Batch(int seed, params int[] shape)
    {
        var t = new Tensor<double>(shape.Length == 0 ? new[] { 8, 5 } : shape);
        var rng = RandomHelper.CreateSeededRandom(seed);
        for (int i = 0; i < t.Length; i++) t[i] = rng.NextDouble() * 2 - 1;
        return t;
    }

    private static SimCLR<double> SimClr(SelfSupervisedLearningConfig<double> config) =>
        new(SslFixtureParts.Encoder(), SslFixtureParts.Mlp(1), config);

    [Fact]
    public void A_step_runs_at_the_rate_it_reports()
    {
        var config = new SelfSupervisedLearningConfig<double>
        {
            Seed = 1, LearningRate = 0.4, BatchSize = 64, WarmupEpochs = 4, UseCosineDecay = true, PretrainingEpochs = 20,
        };
        var method = SimClr(config);

        // Epoch 0 of a 4-epoch warmup: a quarter of 0.4 x 64 / 256.
        var first = method.TrainStep(Batch(1));
        Assert.Equal(0.4 * 64 / 256 / 4, first.CurrentLearningRate ?? double.NaN, 12);
        Assert.Equal(first.CurrentLearningRate ?? double.NaN, method.TrainingOptimizerLearningRate, 12);

        // Halfway through the cosine decay after warmup: half the rate.
        method.OnEpochStart(12);
        var later = method.TrainStep(Batch(2));
        Assert.Equal(0.4 * 64 / 256 * 0.5, later.CurrentLearningRate ?? double.NaN, 12);
        Assert.Equal(later.CurrentLearningRate ?? double.NaN, method.TrainingOptimizerLearningRate, 12);
    }

    /// <summary>
    /// LARS and LAMB step at the rate the trainer set for this step, not at the one they were created with (the first
    /// warmup rate of a self-supervised run).
    /// </summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Layerwise_optimizers_step_at_the_scheduled_rate(bool lamb)
    {
        double[] Move(double rate)
        {
            AiDotNet.Optimizers.GradientBasedOptimizerBase<double, Tensor<double>, Tensor<double>> optimizer = lamb
                ? new AiDotNet.Optimizers.LAMBOptimizer<double, Tensor<double>, Tensor<double>>(null,
                    new AiDotNet.Models.Options.LAMBOptimizerOptions<double, Tensor<double>, Tensor<double>>
                    { InitialLearningRate = 0.01, EnableGradientClipping = false })
                : Lars(excludeBias: true);
            optimizer.SetScheduledLearningRate(rate);
            var weight = Batch(1, 2, 3);
            var before = weight.ToArray();
            Step(optimizer, weight, Batch(2, 2, 3));
            return weight.ToArray().Zip(before, (after, start) => after - start).ToArray();
        }

        var slow = Move(0.1);
        var fast = Move(0.3);

        for (int i = 0; i < slow.Length; i++)
        {
            Assert.NotEqual(0.0, slow[i]);
            Assert.Equal(3 * slow[i], fast[i], 10);
        }
    }

    /// <summary>
    /// With ExcludeBiasFromLARS a bias moves by -rate * gradient: no trust ratio and no weight decay (BYOL,
    /// arXiv:2006.07733, Sec. 3.3). A weight matrix is always adapted.
    /// </summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void LARS_adapts_biases_only_when_they_are_not_excluded(bool exclude)
    {
        const double rate = 0.01, trust = 0.001, decay = 0.1;
        foreach (var shape in new[] { new[] { 4 }, new[] { 2, 2 } })
        {
            var parameter = Batch(3, shape);
            var gradient = Batch(4, shape);
            var before = parameter.ToArray();
            var g = gradient.ToArray();
            double Norm(double[] values) => Math.Sqrt(values.Sum(v => v * v));

            Step(Lars(exclude), parameter, gradient);

            bool adapted = shape.Length > 1 || !exclude;
            double ratio = adapted ? trust * Norm(before) / (Norm(g) + decay * Norm(before)) : 1.0;
            for (int i = 0; i < before.Length; i++)
            {
                double expected = before[i] - rate * ratio * (g[i] + (adapted ? decay * before[i] : 0.0));
                Assert.Equal(expected, parameter.ToArray()[i], 9);
            }
        }
    }

    private static AiDotNet.Optimizers.LARSOptimizer<double, Tensor<double>, Tensor<double>> Lars(bool excludeBias) => new(null,
        new AiDotNet.Models.Options.LARSOptimizerOptions<double, Tensor<double>, Tensor<double>>
        {
            InitialLearningRate = 0.01, TrustCoefficient = 0.001, WeightDecay = 0.1, ExcludeBiasFromLARS = excludeBias,
            EnableGradientClipping = false,
        });

    private static void Step(
        AiDotNet.Optimizers.GradientBasedOptimizerBase<double, Tensor<double>, Tensor<double>> optimizer,
        Tensor<double> parameter, Tensor<double> gradient) =>
        optimizer.Step(new AiDotNet.Tensors.Engines.Autodiff.TapeStepContext<double>(new[] { parameter },
            new System.Collections.Generic.Dictionary<Tensor<double>, Tensor<double>> { [parameter] = gradient }, 0.0));

    [Fact]
    public void SGD_applies_the_configured_weight_decay()
    {
        SelfSupervisedLearningConfig<double> Config(double wd) => new()
        {
            Seed = 1, LearningRate = 0.5, WarmupEpochs = 0, UseCosineDecay = false,
            OptimizerType = SelfSupervisedLearningOptimizerType.SGD, WeightDecay = wd,
        };
        const double learningRate = 0.5, weightDecay = 0.1;
        var plain = SimClr(Config(0.0));
        var decayed = SimClr(Config(weightDecay));
        var initial = plain.GetParameters().ToArray();
        Assert.Equal(initial, decayed.GetParameters().ToArray());
        var batch = Batch(3);
        var context = new SelfSupervisedLearningAugmentationContext<double> { PrecomputedView = Batch(4) };

        var plainStep = plain.TrainStep(batch, context);
        var decayedStep = decayed.TrainStep(batch, context);

        // The same objective from the same weights; the decay changes only the update.
        Assert.Equal(plainStep.Loss, decayedStep.Loss, 10);
        // On the first step the velocity is zero, so SGD moves by -lr * gradient, and the coupled L2 term adds
        // wd * w0 to the gradient: the decayed weights differ from the plain ones by exactly -lr * wd * w0.
        var plainAfter = plain.GetParameters().ToArray();
        var decayedAfter = decayed.GetParameters().ToArray();
        for (int i = 0; i < initial.Length; i++)
        {
            double expected = -learningRate * weightDecay * initial[i];
            Assert.True(Math.Abs(decayedAfter[i] - plainAfter[i] - expected) <= 1e-10 + 1e-9 * Math.Abs(expected),
                $"parameter {i}: the decay moved it {decayedAfter[i] - plainAfter[i]:R}; -lr * wd * w0 is {expected:R}.");
        }
    }

    [Fact]
    public void MAE_refuses_an_image_of_one_patch()
    {
        var ex = Assert.Throws<ArgumentException>(() =>
            new MAE<double>(SslFixtureParts.Encoder(4, 4), null, patchSize: 4, imageSize: 4, maskRatio: 0.75,
                config: SslFixtureParts.Config()));
        Assert.Contains("at least 2", ex.Message);
    }

    [Fact]
    public void MoCo_refuses_a_momentum_projector_of_another_size()
    {
        var ex = Assert.Throws<ArgumentException>(() => new MoCoV3<double>(SslFixtureParts.Encoder(),
            SslFixtureParts.Momentum(), SslFixtureParts.Mlp(1), new MLPProjector<double>(8, 32, 8, seed: 2),
            config: SslFixtureParts.Config()));
        Assert.Contains("momentum projector", ex.Message);
        Assert.Throws<ArgumentException>(() => new MoCo<double>(SslFixtureParts.Encoder(), SslFixtureParts.Momentum(),
            SslFixtureParts.Mlp(1), new MLPProjector<double>(8, 32, 8, seed: 2), embeddingDim: 8,
            config: SslFixtureParts.Config()));
    }

    [Fact]
    public void DINO_trains_its_student_on_the_configured_local_crops()
    {
        DINO<double> Build(int localCrops) => new(SslFixtureParts.Encoder(), SslFixtureParts.Momentum(),
            SslFixtureParts.Mlp(1), SslFixtureParts.Mlp(2), outputDim: 8,
            config: new SelfSupervisedLearningConfig<double> { Seed = 1, DINO = new DINOConfig { NumLocalCrops = localCrops } });
        var images = Batch(5);
        var globalOnly = Build(0);
        var multiCrop = Build(2);

        var a = globalOnly.TrainStep(images);
        var b = multiCrop.TrainStep(images);

        Assert.False(double.IsNaN(a.Loss) || double.IsInfinity(a.Loss) || double.IsNaN(b.Loss) || double.IsInfinity(b.Loss));
        // The local crops add student terms to the objective, so the same batch gives another loss.
        Assert.NotEqual(a.Loss, b.Loss);
        Assert.Throws<ArgumentException>(() => new DINO<double>(SslFixtureParts.Encoder(), SslFixtureParts.Momentum(),
            SslFixtureParts.Mlp(1), SslFixtureParts.Mlp(2), outputDim: 8,
            config: new SelfSupervisedLearningConfig<double> { Seed = 1, DINO = new DINOConfig { NumGlobalCrops = 3 } }));
    }

    [Fact]
    public void Projector_parameters_are_written_into_the_live_tensors()
    {
        IProjectorHead<double>[] heads =
        {
            new MLPProjector<double>(8, 16, 8, useBatchNormOnOutput: true, seed: 1),
            new LinearProjector<double>(8, 4, seed: 1),
            new SymmetricProjector<double>(8, 16, 8, 16, seed: 1),
        };
        foreach (var head in heads)
        {
            var live = head.GetTrainableTensors().ToArray();
            var values = new Vector<double>((int)head.ParameterCount);
            for (int i = 0; i < values.Length; i++) values[i] = i * 1e-3;

            head.SetParameters(values);

            // The same tensor objects, now holding the new values: an optimizer keyed by reference keeps its state.
            Assert.Equal(live, head.GetTrainableTensors().ToArray());
            Assert.Equal(values.ToArray(), head.GetParameters().ToArray());
            Assert.Throws<ArgumentException>(() => head.SetParameters(new Vector<double>(values.Length - 1)));
            Assert.Throws<NotSupportedException>(() => head.GetParameterGradients());
        }
    }

    [Fact]
    public void The_symmetric_projector_evaluates_with_its_running_statistics()
    {
        var head = new SymmetricProjector<double>(8, 16, 8, 16, seed: 1);
        var batch = Batch(6, 16, 8);
        for (int i = 0; i < 20; i++) head.Project(batch);
        head.SetTrainingMode(false);

        // With running statistics, a sample's projection no longer depends on the rest of its batch.
        var whole = head.Project(batch);
        var first = head.Project(FirstRow(batch));
        for (int j = 0; j < 8; j++) Assert.Equal(whole[0, j], first[0, j], 10);

        static Tensor<double> FirstRow(Tensor<double> b)
        {
            var row = new Tensor<double>(new[] { 1, 8 });
            for (int j = 0; j < 8; j++) row[0, j] = b[0, j];
            return row;
        }
    }

    // ---- One training step, compared with PyTorch. ----

    // Value k of the tensor with this number; the reference script fills its tensors with the same formula.
    private static double Reference(int tensor, int k) => 0.6 * Math.Sin(1.3 * k * k + 0.7 * tensor + 0.2);

    private static Vector<double> ReferenceWeights(int firstTensor, params int[] lengths) => new(
        lengths.SelectMany((length, i) => Enumerable.Range(0, length).Select(k => Reference(firstTensor + i, k))).ToArray());

    // One or two layers with batch normalization (weight, bias, scale, shift), then a linear one. Scales start around 1.
    private static Vector<double> ReferenceHead(int firstTensor, int inputs, int hidden, int outputs, int hiddenLayers)
    {
        var lengths = new System.Collections.Generic.List<int>();
        for (int layer = 0; layer < hiddenLayers; layer++)
            lengths.AddRange(new[] { (layer == 0 ? inputs : hidden) * hidden, hidden, hidden, hidden });
        lengths.AddRange(new[] { hidden * outputs, outputs });
        return new Vector<double>(lengths.SelectMany((length, i) => Enumerable.Range(0, length).Select(k =>
            Reference(firstTensor + i, k) + (i < 4 * hiddenLayers && i % 4 == 2 ? 1 : 0))).ToArray());
    }

    private static Vector<double> Joined(Vector<double> a, Vector<double> b) => new(a.ToArray().Concat(b.ToArray()).ToArray());

    /// <summary>
    /// One step of a method does what PyTorch does with the same weights and views: the loss, the gradient of encoder and
    /// heads, the target network after its momentum update, and the loss of the next step, which also depends on the new
    /// weights, DINO's centre and MoCo's queue.
    /// </summary>
    /// <remarks>
    /// The expected numbers come from PyTorch 2.11 (autograd, double precision): six rows of six inputs, encoder 6-5-4 with
    /// ReLU, three outputs, SGD with momentum 0.9 at rate 0.01, target momentum 0.9, each method's own temperatures. Of a
    /// gradient or a target network the length is given and the sum of value k times cos(k + 1). PyTorch's GELU was set
    /// to the tanh approximation, which this library computes; the authors' DINO uses the exact one.
    /// </remarks>
    [Theory]
    [InlineData("BYOL", 1.1996774393, 1.0939289368,
        1.2247226693, 0.8061287862, 2.2832691477, 1.7714582114, 3.5163347959, 3.2645745526, 3.7084342153, -0.7871451763)]
    [InlineData("SimSiam", 2.0234000001, 1.9935167639,
        0.9861595601, -0.1554806242, 0.9464065912, 0.9665155254, 0.0, 0.0, 0.0, 0.0)]
    [InlineData("DINO", 10.1552887760, 7.1739059560,
        4.3932639265, -1.1406645575, 10.9617365115, -3.2091179248, 3.5157594027, 3.2665213459, 3.7414904740, -5.2273448448)]
    [InlineData("MoCo", 7.9271064091, 3.4799484522,
        12.2454491164, -6.6762546462, 16.2818632904, -7.6404761695, 3.5157926073, 3.2720569360, 1.5738812360, -1.5083358475)]
    [InlineData("MoCoV2", 2.0983623814, 1.8890057027,
        0.3065321117, -0.0337569482, 0.6281558958, -0.2929981606, 3.5162291195, 3.2654144383, 2.7779437128, -1.1104535562)]
    [InlineData("MoCoV3", 3.5040734180, 2.9231048867,
        2.8753959094, -2.8618920358, 4.7963654485, 7.0699203509, 3.5160970730, 3.2682425734, 5.5854631629, -2.0214299597)]
    [InlineData("BarlowTwins", 0.7718917258, 0.3695347077,
        5.8443810866, -0.4824056259, 4.4890930670, 4.7089657203, 0.0, 0.0, 0.0, 0.0)]
    public void A_step_equals_the_reference(string name, double loss, double nextLoss,
        double encoderLength, double encoderSum, double headLength, double headSum,
        double targetLength, double targetSum, double targetHeadLength, double targetHeadSum)
    {
        const int Inputs = 6, Features = 4, Hidden = 6, Outputs = 3;
        const double Rate = 0.01;
        NeuralNetwork<double> Encoder(int firstTensor)
        {
            var encoder = new NeuralNetwork<double>(new NeuralNetworkArchitecture<double>(
                InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: Inputs, outputSize: Features,
                layers: new System.Collections.Generic.List<ILayer<double>>
                {
                    new DenseLayer<double>(5, activationFunction: new ReLUActivation<double>()),
                    new DenseLayer<double>(Features, activationFunction: new IdentityActivation<double>()),
                }));
            _ = encoder.Predict(new Tensor<double>(new[] { 1, Inputs }));
            encoder.SetParameters(ReferenceWeights(firstTensor, Inputs * 5, 5, 5 * Features, Features));
            return encoder;
        }

        SymmetricProjector<double> Normalized(
            int inputs, int hiddenLayers, int predictorHidden, bool normalizedOutput, Vector<double> weights)
        {
            var head = new SymmetricProjector<double>(inputs, Hidden, Outputs, predictorHidden, seed: 1, hiddenLayers,
                normalizedOutput
                    ? SymmetricProjector<double>.ProjectionNormalization.Fixed
                    : SymmetricProjector<double>.ProjectionNormalization.None);
            head.SetParameters(weights);
            return head;
        }

        UnnormalizedProjector<double> Plain(int firstTensor)
        {
            var head = name == "DINO"
                ? UnnormalizedProjector<double>.Dino(Features, Hidden, 2, Outputs, seed: 1)
                : UnnormalizedProjector<double>.MoCoV2(Features, Hidden, Outputs, seed: 1);
            head.SetParameters(name == "DINO"
                ? ReferenceWeights(firstTensor, Features * Hidden, Hidden, Hidden * Hidden, Hidden, Hidden * 2, 2, Outputs * 2)
                : ReferenceWeights(firstTensor, Features * Hidden, Hidden, Hidden * Outputs, Outputs));
            return head;
        }

        LinearProjector<double> Linear(int firstTensor)
        {
            var head = new LinearProjector<double>(Features, Outputs, seed: 1);
            head.SetParameters(ReferenceWeights(firstTensor, Features * Outputs, Outputs));
            return head;
        }

        var config = new SelfSupervisedLearningConfig<double>
        {
            Seed = 1, OptimizerType = SelfSupervisedLearningOptimizerType.SGD, LearningRate = Rate, BatchSize = 256,
            WarmupEpochs = 0, UseCosineDecay = false, WeightDecay = 0, MoCo = new MoCoConfig { QueueSize = 16 },
        };
        var encoder = Encoder(1);
        var targetEncoder = Encoder(11);
        var momentum = new MomentumEncoder<double>(targetEncoder, 0.9);
        var predictorWeights = ReferenceHead(31, Outputs, 5, Outputs, 1);
        SelfSupervisedLearningMethodBase<double> method;
        IProjectorHead<double> head;
        IProjectorHead<double>? targetHead = null, predictor = null;
        switch (name)
        {
            case "BYOL":
            {
                var online = Normalized(Features, 1, 5, false, Joined(ReferenceHead(21, Features, Hidden, Outputs, 1), predictorWeights));
                var target = Normalized(Features, 1, 0, false, ReferenceHead(41, Features, Hidden, Outputs, 1));
                method = new BYOL<double>(encoder, momentum, online, target, config);
                (head, targetHead) = (online, target);
                break;
            }
            case "SimSiam":
            {
                var online = Normalized(Features, 2, 5, true, Joined(ReferenceHead(21, Features, Hidden, Outputs, 2), predictorWeights));
                method = new SimSiam<double>(encoder, online, config);
                head = online;
                break;
            }
            case "BarlowTwins":
                head = Normalized(Features, 2, 0, true, ReferenceHead(21, Features, Hidden, Outputs, 2));
                method = new BarlowTwins<double>(encoder, head, config);
                break;
            case "MoCoV3":
                head = Normalized(Features, 2, 0, true, ReferenceHead(21, Features, Hidden, Outputs, 2));
                targetHead = Normalized(Features, 2, 0, true, ReferenceHead(41, Features, Hidden, Outputs, 2));
                predictor = Normalized(Outputs, 1, 0, true, ReferenceHead(31, Outputs, Hidden, Outputs, 1));
                method = new MoCoV3<double>(encoder, momentum, head, targetHead, predictor, config);
                break;
            case "MoCo":
                (head, targetHead) = (Linear(21), Linear(41));
                method = new MoCo<double>(encoder, momentum, head, targetHead, Outputs, config);
                break;
            case "MoCoV2":
                (head, targetHead) = (Plain(21), Plain(41));
                method = new MoCoV2<double>(encoder, momentum, head, targetHead, Outputs, config);
                break;
            case "DINO":
                (head, targetHead) = (Plain(21), Plain(41));
                method = new DINO<double>(encoder, momentum, head, targetHead, Outputs, config);
                break;
            default:
                throw new ArgumentOutOfRangeException(nameof(name), name, "No reference for this method.");
        }

        Tensor<double> View(int tensor) => new(
            Enumerable.Range(0, 6 * Inputs).Select(k => 2 * Reference(tensor, k)).ToArray(), new[] { 6, Inputs });
        double[] Heads() => predictor is null
            ? head.GetParameters().ToArray()
            : head.GetParameters().ToArray().Concat(predictor.GetParameters().ToArray()).ToArray();
        // The first step of SGD with momentum moves a weight by the rate times its gradient.
        double[] Gradient(double[] before, double[] after) => before.Zip(after, (b, a) => (b - a) / Rate).ToArray();
        void Same(double length, double sum, double[] values, string what)
        {
            double actualLength = Math.Sqrt(values.Sum(v => v * v));
            double actualSum = values.Select((v, k) => v * Math.Cos(k + 1.0)).Sum();
            Assert.True(Math.Abs(length - actualLength) < 1e-6 && Math.Abs(sum - actualSum) < 1e-6,
                $"{name}, {what}: length {actualLength} and sum {actualSum}; expected {length} and {sum}.");
        }

        Tensor<double> first = View(101), second = View(102);
        SelfSupervisedLearningStepResult<double> Step() => method.TrainStep(
            first, new SelfSupervisedLearningAugmentationContext<double> { PrecomputedView = second });
        double[] encoderBefore = encoder.GetParameters().ToArray(), headsBefore = Heads();

        Assert.Equal(loss, Step().Loss, 8);
        Same(encoderLength, encoderSum, Gradient(encoderBefore, encoder.GetParameters().ToArray()), "gradient of the encoder");
        Same(headLength, headSum, Gradient(headsBefore, Heads()), "gradient of the heads");
        if (targetHead is not null)
        {
            Same(targetLength, targetSum, targetEncoder.GetParameters().ToArray(), "target encoder");
            Same(targetHeadLength, targetHeadSum, targetHead.GetParameters().ToArray(), "target head");
        }

        Assert.Equal(nextLoss, Step().Loss, 8);
    }
}
