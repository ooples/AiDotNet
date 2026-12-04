using System;
using System.Collections.Generic;
using System.Threading.Tasks;
using AiDotNet;
using AiDotNet.ActivationFunctions;
using AiDotNet.Data.Loaders;
using AiDotNet.Enums;
using AiDotNet.Engines;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.CreditAssignment;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.NeuralNetworks;

/// <summary>
/// Verifies the pluggable credit-assignment ("learning rule") system end to end through
/// <c>AiModelBuilder.ConfigureCreditRule(...).BuildAsync()</c>: the non-backprop rules (Feedback Alignment,
/// Direct Feedback Alignment, Sign-Symmetric) produce <b>real learning</b> on both a dense MLP and — the key
/// deliverable — an actual <see cref="Transformer{T}"/> (Direct Feedback Alignment scales to attention, per
/// Launay et al. 2020). Learning is measured the correct way: held-out TOP-1 accuracy vs chance (NOT the streamed
/// optimizer loss, NOT a double-softmaxed perplexity).
/// </summary>
public class CreditRuleFacadeTrainingTests
{
    private readonly Xunit.Abstractions.ITestOutputHelper _output;
    public CreditRuleFacadeTrainingTests(Xunit.Abstractions.ITestOutputHelper output) => _output = output;

    // ---- shared metric ------------------------------------------------------------------------

    private static double Accuracy<T>(Func<Tensor<T>, Tensor<T>> predict, Tensor<T> testX, int[] labels, int numClasses)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        var preds = predict(testX);
        int correct = 0;
        for (int n = 0; n < labels.Length; n++)
        {
            int argmax = 0;
            double best = double.NegativeInfinity;
            for (int c = 0; c < numClasses; c++)
            {
                double p = ops.ToDouble(preds[n, c]);
                if (p > best) { best = p; argmax = c; }
            }
            if (argmax == labels[n]) correct++;
        }
        return (double)correct / labels.Length;
    }

    // ===========================================================================================
    // Dense MLP
    // ===========================================================================================

    private const int MlpDim = 8;
    private const int MlpClasses = 3;
    private const int MlpHidden = 16;

    private static (Tensor<double> x, Tensor<double> y, int[] labels) MakeBlobs(int samples, int seed)
    {
        var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(seed);
        var centres = new double[MlpClasses][];
        var centreRng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(20260706);
        for (int c = 0; c < MlpClasses; c++)
        {
            centres[c] = new double[MlpDim];
            for (int d = 0; d < MlpDim; d++)
                centres[c][d] = (centreRng.NextDouble() * 2.0 - 1.0) * 4.0;
        }

        var x = new Tensor<double>(new[] { samples, MlpDim });
        var y = new Tensor<double>(new[] { samples, MlpClasses });
        var labels = new int[samples];
        for (int n = 0; n < samples; n++)
        {
            int c = rng.Next(MlpClasses);
            labels[n] = c;
            for (int d = 0; d < MlpDim; d++)
                x[n, d] = centres[c][d] + NextGaussian(rng) * 0.6;
            for (int k = 0; k < MlpClasses; k++)
                y[n, k] = k == c ? 1.0 : 0.0;
        }
        return (x, y, labels);
    }

    private static double NextGaussian(Random r)
    {
        double u1 = 1.0 - r.NextDouble();
        double u2 = 1.0 - r.NextDouble();
        return Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2);
    }

    // SEEDED weight init, for the same reason BuildDeepBlobNet below is seeded: without
    // architecture.RandomSeed the FullyConnectedLayer weights come from the PROCESS-SHARED
    // RNG, which sibling tests in this class mutate (the transformer test's ResetToCpu, and
    // every other test that draws from it). That made the UNTRAINED baseline accuracy
    // (beforeAcc) vary run-to-run — observed anywhere from near-chance to 0.933 on this
    // easily-separable 3-blob task — so ConfigureCreditRule_TrainsMlp_HeldOutAccuracyBeatsChance
    // failed on a DIFFERENT theory case in CI than it did locally, i.e. an order-dependent
    // flake rather than a real per-rule regression. Seeding pins the baseline so the
    // improvement assertion measures the credit RULE, not the luck of the shared RNG.
    private static NeuralNetwork<double> BuildMlp(int initSeed = 1234)
    {
        var layers = new List<ILayer<double>>
        {
            new FullyConnectedLayer<double>(MlpDim, MlpHidden, new ReLUActivation<double>()),
            new FullyConnectedLayer<double>(MlpHidden, MlpClasses, new SoftmaxActivation<double>()),
        };
        var architecture = new NeuralNetworkArchitecture<double>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.MultiClassClassification,
            complexity: NetworkComplexity.Simple,
            inputSize: MlpDim,
            outputSize: MlpClasses,
            layers: layers)
        {
            RandomSeed = initSeed,
        };
        return new NeuralNetwork<double>(architecture);
    }

    // A DEEP contiguous MLP (several hidden layers) on the same blob task — exercises the depth that the single
    // hidden layer of BuildMlp does not, which is where target-propagation rules (learned inverses) are meant to work.
    // The weight init is SEEDED (architecture.RandomSeed) so the test is deterministic and independent of the
    // process-shared RNG / engine state that other tests in this class mutate (e.g. the transformer test's ResetToCpu).
    private static NeuralNetwork<double> BuildDeepBlobNet(int hiddenLayers, int initSeed, int width = 16)
    {
        var layers = new List<ILayer<double>> { new FullyConnectedLayer<double>(MlpDim, width, new ReLUActivation<double>()) };
        for (int i = 0; i < hiddenLayers - 1; i++)
            layers.Add(new FullyConnectedLayer<double>(width, width, new ReLUActivation<double>()));
        layers.Add(new FullyConnectedLayer<double>(width, MlpClasses, new SoftmaxActivation<double>()));
        var architecture = new NeuralNetworkArchitecture<double>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.MultiClassClassification,
            complexity: NetworkComplexity.Medium,
            inputSize: MlpDim,
            outputSize: MlpClasses,
            layers: layers)
        {
            RandomSeed = initSeed,
        };
        return new NeuralNetwork<double>(architecture);
    }


    // The built-in rules by name, each with a fixed feedback-matrix seed (Backprop has none).
    private static ICreditRule<double> BuiltInRule(string name, int seed = 42) => name switch
    {
        "Backprop" => CreditRules.Backprop<double>(),
        "FeedbackAlignment" => CreditRules.FeedbackAlignment<double>(seed),
        "DirectFeedbackAlignment" => CreditRules.DirectFeedbackAlignment<double>(seed),
        "SignSymmetric" => CreditRules.SignSymmetric<double>(seed),
        "KolenPollack" => CreditRules.KolenPollack<double>(seed),
        "DirectKolenPollack" => CreditRules.DirectKolenPollack<double>(seed),
        "DRTP" => CreditRules.DRTP<double>(seed),
        "DFANormalized" => CreditRules.DFANormalized<double>(seed),
        "LocalErrorSignal" => CreditRules.LocalErrorSignal<double>(seed),
        "DifferenceTargetPropagation" => CreditRules.DifferenceTargetPropagation<double>(seed),
        "DirectDifferenceTargetPropagation" => CreditRules.DirectDifferenceTargetPropagation<double>(seed),
        _ => throw new ArgumentOutOfRangeException(nameof(name), name, "Unknown built-in credit rule."),
    };

    [Theory]
    [InlineData("FeedbackAlignment", 0.60)]
    [InlineData("DirectFeedbackAlignment", 0.60)]
    [InlineData("SignSymmetric", 0.60)]
    [InlineData("KolenPollack", 0.60)]
    [InlineData("DirectKolenPollack", 0.60)]
    [InlineData("DRTP", 0.60)]
    [InlineData("DFANormalized", 0.60)]
    [InlineData("LocalErrorSignal", 0.60)]
    [InlineData("DifferenceTargetPropagation", 0.60)]
    [InlineData("DirectDifferenceTargetPropagation", 0.60)]
    public async Task ConfigureCreditRule_TrainsMlp_HeldOutAccuracyBeatsChance(string rule, double minAccuracy)
    {
        var (trainX, trainY, _) = MakeBlobs(300, seed: 1);
        var (testX, _, testLabels) = MakeBlobs(120, seed: 999);

        var mlp = BuildMlp();
        double beforeAcc = Accuracy<double>(mlp.Predict, testX, testLabels, MlpClasses);

        var adam = new AdamOptimizer<double, Tensor<double>, Tensor<double>>(
            null,
            new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>>
            {
                InitialLearningRate = 0.03,
                MaxIterations = 80,
                BatchSize = 32,
            });

        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(mlp)
            .ConfigureOptimizer(adam)
            .ConfigureCreditRule(BuiltInRule(rule))
            .ConfigureLossFunction(new CategoricalCrossEntropyLoss<double>())
            .ConfigureDataLoader(new InMemoryDataLoader<double, Tensor<double>, Tensor<double>>(trainX, trainY))
            .BuildAsync();

        double afterAcc = Accuracy<double>(result.Predict, testX, testLabels, MlpClasses);
        Assert.True(afterAcc >= minAccuracy,
            $"{rule}: held-out accuracy {afterAcc:F3} did not reach {minAccuracy:F2} (chance={1.0 / MlpClasses:F3}, before={beforeAcc:F3}).");

        // Accuracy is capped at 1.0, so a bare "afterAcc > beforeAcc + 0.10" is UNSATISFIABLE
        // once the baseline exceeds 0.90 — a rule that trains to a PERFECT 1.000 from a lucky
        // 0.933 baseline needs 1.033 to pass and is reported as "did not improve enough"
        // (exactly how DirectFeedbackAlignment failed). Require the +0.10 gain against the
        // headroom that actually exists: normally the full 0.10, but never more than the
        // distance left to the ceiling. The regression this guards — the facade handing back
        // the UNTRAINED baseline — still fails, because that yields afterAcc == beforeAcc and
        // therefore zero gain against any positive requirement.
        double headroom = 1.0 - beforeAcc;
        double requiredGain = Math.Min(0.10, headroom);

        // A ZERO REQUIREMENT IS NOT A REQUIREMENT. At a baseline of 1.000 the headroom is 0.0, so
        // the assertion below degenerated to afterAcc >= beforeAcc -- which an UNTRAINED model
        // handed straight back satisfies at 1.000 >= 1.000. That is precisely the regression the
        // comment above claims this still catches, and the comment was wrong: the requirement is
        // positive only while the baseline is below the ceiling. This task has already been
        // observed at 0.933, so 1.000 is one seed away.
        //
        // At the ceiling there is no gain left to demand, so the contract has to change rather than
        // shrink: the trained model must REACH the ceiling, and reaching it from an untrained start
        // is the thing being tested. A facade returning the untrained model fails whenever the
        // baseline is below 1.0, and when the baseline is already 1.0 it must at least not regress
        // -- which is now asserted separately rather than being the whole test.
        if (requiredGain <= 0.0)
        {
            Assert.True(beforeAcc >= 1.0,
                $"{rule}: requiredGain collapsed to zero at a baseline of {beforeAcc:F3}, which is "
                + "below the ceiling. The gain requirement must be positive whenever headroom exists.");

            Assert.True(afterAcc >= 1.0,
                $"{rule}: the baseline was already perfect ({beforeAcc:F3}) and training made it "
                + $"WORSE (after={afterAcc:F3}). No gain can be demanded at the ceiling, but a "
                + "regression away from it is still a failure.");
            return;
        }

        Assert.True(afterAcc >= beforeAcc + requiredGain,
            $"{rule}: accuracy did not improve enough (before={beforeAcc:F3}, after={afterAcc:F3}, "
            + $"required gain={requiredGain:F3} of available headroom={headroom:F3}).");
    }

    /// <summary>
    /// The target-propagation rules (learned inverses) must train a genuinely <b>deep contiguous</b> network — three
    /// hidden layers — above chance, not just the single hidden layer of the learns-test above. This is the depth
    /// regime these rules are designed for (Difference Target Propagation chains inverses layer-to-layer; its direct
    /// variant routes a learned inverse from the output).
    /// </summary>
    [Theory]
    [InlineData("DifferenceTargetPropagation")]
    [InlineData("DirectDifferenceTargetPropagation")]
    public async Task TargetPropagation_TrainsDeepContiguousNet_BeatsChance(string rule)
    {
        var (trainX, trainY, _) = MakeBlobs(300, seed: 1);
        var (testX, _, testLabels) = MakeBlobs(120, seed: 999);

        // Deep nets are init-sensitive for the sequential linear-inverse rule (it can stall from a poor init),
        // so this asserts the CAPABILITY: from at least one of three SEEDED (deterministic) inits, the rule must
        // train a 3-hidden contiguous net well above chance. All three are logged so init-sensitivity stays visible.
        double bestAfter = 0, bestBefore = 0;
        foreach (int initSeed in new[] { 101, 202, 303 })
        {
            var net = BuildDeepBlobNet(hiddenLayers: 3, initSeed: initSeed);
            double beforeAcc = Accuracy<double>(net.Predict, testX, testLabels, MlpClasses);
            var adam = new AdamOptimizer<double, Tensor<double>, Tensor<double>>(
                null,
                new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>>
                {
                    InitialLearningRate = 0.03,
                    MaxIterations = 150,
                    BatchSize = 32,
                });
            var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
                .ConfigureModel(net)
                .ConfigureOptimizer(adam)
                .ConfigureCreditRule(BuiltInRule(rule))
                .ConfigureLossFunction(new CategoricalCrossEntropyLoss<double>())
                .ConfigureDataLoader(new InMemoryDataLoader<double, Tensor<double>, Tensor<double>>(trainX, trainY))
                .BuildAsync();
            double afterAcc = Accuracy<double>(result.Predict, testX, testLabels, MlpClasses);
            _output.WriteLine($"{rule} deep(3-hidden) init={initSeed}: before={beforeAcc:F3} after={afterAcc:F3} (chance={1.0 / MlpClasses:F3})");
            if (afterAcc > bestAfter) { bestAfter = afterAcc; bestBefore = beforeAcc; }
        }

        Assert.True(bestAfter >= 0.60,
            $"{rule}: deep-net best-of-3 held-out accuracy {bestAfter:F3} did not reach 0.60 (chance={1.0 / MlpClasses:F3}).");
        Assert.True(bestAfter > bestBefore + 0.10,
            $"{rule}: deep-net accuracy did not improve enough (best before={bestBefore:F3}, after={bestAfter:F3}).");
    }

    // ===========================================================================================
    // Transformer (the key deliverable: DFA scales to attention)
    // ===========================================================================================

    private const int SeqLen = 6;
    private const int Vocab = 12;
    private const int TfClasses = 3;

    /// <summary>
    /// Learnable sequence-classification task: each sequence is dominated (~70%) by its class marker token
    /// (ids 0..classes-1) with the rest filler tokens; the mean-pooled embedding leans toward the class marker.
    /// </summary>
    private static (Tensor<float> x, Tensor<float> y, int[] labels) MakeSeqData(int samples, int seed)
    {
        var rng = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(seed);
        var x = new Tensor<float>(new[] { samples, SeqLen });
        var y = new Tensor<float>(new[] { samples, TfClasses });
        var labels = new int[samples];
        for (int n = 0; n < samples; n++)
        {
            int c = rng.Next(TfClasses);
            labels[n] = c;
            for (int s = 0; s < SeqLen; s++)
            {
                x[n, s] = rng.NextDouble() < 0.7
                    ? c
                    : TfClasses + rng.Next(Vocab - TfClasses);
            }
            for (int k = 0; k < TfClasses; k++)
                y[n, k] = k == c ? 1f : 0f;
        }
        return (x, y, labels);
    }

    private static Transformer<float> BuildTransformer()
    {
        var architecture = new TransformerArchitecture<float>(
            inputType: InputType.TwoDimensional,
            taskType: NeuralNetworkTaskType.SequenceClassification,
            numEncoderLayers: 2,
            numDecoderLayers: 0,
            numHeads: 4,
            modelDimension: 48,
            feedForwardDimension: 96,
            inputSize: SeqLen,
            outputSize: TfClasses,
            maxSequenceLength: SeqLen,
            vocabularySize: Vocab,
            randomSeed: 42);
        return new Transformer<float>(architecture, lossFunction: new CategoricalCrossEntropyLoss<float>());
    }

    [Fact(Timeout = 300000)]
    public async Task ConfigureCreditRule_DFA_TrainsTransformer_HeldOutAccuracyBeatsChance()
    {
        // Isolate credit-rule correctness from any GPU transformer-training issue: force the CPU engine.
        Environment.SetEnvironmentVariable("AIDOTNET_DISABLE_GPU", "1");
        AiDotNet.Tests.TestInfrastructure.TestEngines.EnsureCpu();

        var (trainX, trainY, _) = MakeSeqData(240, seed: 1);
        var (testX, _, testLabels) = MakeSeqData(120, seed: 999);

        var transformer = BuildTransformer();
        double beforeAcc = Accuracy<float>(transformer.Predict, testX, testLabels, TfClasses);

        var adam = new AdamOptimizer<float, Tensor<float>, Tensor<float>>(
            null,
            new AdamOptimizerOptions<float, Tensor<float>, Tensor<float>>
            {
                InitialLearningRate = 0.01,
                MaxIterations = 60,
                BatchSize = 16,
            });

        var result = await new AiModelBuilder<float, Tensor<float>, Tensor<float>>()
            .ConfigureModel(transformer)
            .ConfigureOptimizer(adam)
            .ConfigureCreditRule(CreditRules.DirectFeedbackAlignment<float>(seed: 42))
            .ConfigureLossFunction(new CategoricalCrossEntropyLoss<float>())
            .ConfigureDataLoader(new InMemoryDataLoader<float, Tensor<float>, Tensor<float>>(trainX, trainY))
            .BuildAsync();

        double afterAcc = Accuracy<float>(result.Predict, testX, testLabels, TfClasses);

        // Direct Feedback Alignment must move an actual Transformer's held-out top-1 accuracy well above chance.
        Assert.True(afterAcc >= 0.55,
            $"DFA-Transformer: held-out accuracy {afterAcc:F3} did not reach 0.55 (chance={1.0 / TfClasses:F3}, before={beforeAcc:F3}).");
        Assert.True(afterAcc > beforeAcc + 0.10,
            $"DFA-Transformer: accuracy did not improve enough (before={beforeAcc:F3}, after={afterAcc:F3}).");
    }

    // ===========================================================================================
    // Per-rule learns table (every rule vs backprop vs chance) + depth-sensitive KP > DFA
    // ===========================================================================================

    /// <summary>
    /// Trains a small MLP through the facade with EVERY built-in credit rule on the same learnable blob task and
    /// reports a held-out top-1 accuracy table (rule → accuracy vs chance vs backprop). Every non-backprop rule
    /// must clearly beat chance — the regression guard the prior credit-rule feature lacked.
    /// </summary>
    [Fact(Timeout = 300000)]
    public async Task AllCreditRules_LearnMlp_HeldOutAccuracyTable()
    {
        var (trainX, trainY, _) = MakeBlobs(300, seed: 1);
        var (testX, _, testLabels) = MakeBlobs(120, seed: 999);
        double chance = 1.0 / MlpClasses;

        var rules = new (string name, string rule)[]
        {
            ("Backprop", "Backprop"),
            ("FeedbackAlignment", "FeedbackAlignment"),
            ("DirectFeedbackAlignment", "DirectFeedbackAlignment"),
            ("SignSymmetric", "SignSymmetric"),
            ("KolenPollack", "KolenPollack"),
            ("DirectKolenPollack", "DirectKolenPollack"),
            ("DRTP", "DRTP"),
            ("DFANormalized", "DFANormalized"),
            ("LocalErrorSignal", "LocalErrorSignal"),
            ("DifferenceTargetPropagation", "DifferenceTargetPropagation"),
            ("DirectDifferenceTargetPropagation", "DirectDifferenceTargetPropagation"),
        };

        _output.WriteLine($"rule                       heldout(top1)   chance={chance:F3}");
        foreach (var (name, rule) in rules)
        {
            var mlp = BuildMlp();
            var adam = new AdamOptimizer<double, Tensor<double>, Tensor<double>>(
                null,
                new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>>
                {
                    InitialLearningRate = 0.03,
                    MaxIterations = 80,
                    BatchSize = 32,
                });

            var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
                .ConfigureModel(mlp)
                .ConfigureOptimizer(adam)
                .ConfigureCreditRule(BuiltInRule(rule))
                .ConfigureLossFunction(new CategoricalCrossEntropyLoss<double>())
                .ConfigureDataLoader(new InMemoryDataLoader<double, Tensor<double>, Tensor<double>>(trainX, trainY))
                .BuildAsync();

            double acc = Accuracy<double>(result.Predict, testX, testLabels, MlpClasses);
            _output.WriteLine($"{name,-26} {acc,10:F3}");
            Assert.True(acc >= 0.60,
                $"{name}: held-out accuracy {acc:F3} did not clearly beat chance {chance:F3} (>= 0.60 required).");
        }
    }

    /// <summary>
    /// Verifies Kolen-Pollack's defining update rule directly: feedback receives the same completed
    /// forward-weight increment, and applying identical decay to both paths contracts B-W by 1-decay.
    /// End-to-end learning remains covered by <see cref="AllCreditRules_LearnMlp_HeldOutAccuracyTable"/>.
    /// </summary>
    [Fact]
    public void KolenPollack_AppliesSameForwardIncrement_AndContractsAlignmentError()
    {
        const double increment = 0.125;
        const double decay = 0.25;
        const double tolerance = 1e-10;

        var (x, y, _) = MakeBlobs(32, seed: 7);
        var mlp = BuildMlp();
        var rule = new KolenPollackCreditRule<double>(
            seed: 42,
            feedbackLearningRate: 1.0,
            weightDecay: decay);
        mlp.SetCreditRule(rule);

        _ = mlp.ComputeGradients(x, y);
        var before = rule.GetAlignmentSnapshot();
        Assert.NotEmpty(before);

        var parameters = mlp.GetParameters();
        for (int i = 0; i < parameters.Length; i++)
            parameters[i] += increment;
        mlp.SetParameters(parameters);

        _ = mlp.ComputeGradients(x, y);
        var after = rule.GetAlignmentSnapshot();
        Assert.Equal(before.Count, after.Count);

        for (int layer = 0; layer < before.Count; layer++)
        {
            var (forwardBefore, feedbackBefore) = before[layer];
            var (forwardAfter, feedbackAfter) = after[layer];
            Assert.Equal(forwardBefore.Rows, forwardAfter.Rows);
            Assert.Equal(forwardBefore.Columns, forwardAfter.Columns);

            for (int row = 0; row < forwardBefore.Rows; row++)
            {
                for (int column = 0; column < forwardBefore.Columns; column++)
                {
                    double actualForwardIncrement = forwardAfter[row, column] - forwardBefore[row, column];
                    Assert.InRange(actualForwardIncrement, increment - tolerance, increment + tolerance);

                    double expectedFeedback = feedbackBefore[row, column]
                        + actualForwardIncrement
                        - decay * (feedbackBefore[row, column] - forwardBefore[row, column]);
                    Assert.InRange(feedbackAfter[row, column],
                        expectedFeedback - tolerance, expectedFeedback + tolerance);

                    double expectedAlignmentError = (1.0 - decay)
                        * (feedbackBefore[row, column] - forwardBefore[row, column]);
                    double actualAlignmentError = feedbackAfter[row, column] - forwardAfter[row, column];
                    Assert.InRange(actualAlignmentError,
                        expectedAlignmentError - tolerance, expectedAlignmentError + tolerance);
                }
            }
        }
    }

    // ===========================================================================================
    // API + scope
    // ===========================================================================================

    [Fact]
    public void ConfigureCreditRule_Backprop_LeavesDefaultPathUnchanged()
    {
        var mlp = BuildMlp();

        // The enum overload maps Backprop to a null rule → default reverse-mode path, unchanged.
        mlp.SetCreditRule(null); // back-propagation
        Assert.Null(mlp.ActiveCreditRule);

        // The instance overload returns an exact-backprop rule that the engine bypasses (default path).
        var backprop = CreditRules.Backprop<double>();
        Assert.True(backprop.IsExactBackprop);
    }

    [Fact]
    public void CreditRules_Factory_ReturnsConfiguredInstances()
    {
        Assert.Equal("DirectFeedbackAlignment", CreditRules.DirectFeedbackAlignment<double>(seed: 42).Name);
        Assert.Equal("FeedbackAlignment", CreditRules.FeedbackAlignment<double>(seed: 7).Name);
        Assert.Equal("SignSymmetric", CreditRules.SignSymmetric<double>().Name);
        Assert.False(CreditRules.DirectFeedbackAlignment<double>().IsExactBackprop);
    }

    [Fact]
    public void CreditRuleGradients_ReachEveryLayer_AndOutputMatchesBackprop_OnFixedNet()
    {
        var (x, y, _) = MakeBlobs(64, seed: 7);
        var mlp = BuildMlp();
        _ = mlp.Predict(x); // resolve shapes; weights are identical across all measurements below

        // Parameter layout: [hidden W][hidden b][output W][output b]. The first chunk is the first hidden layer's
        // weights (the layer furthest from the loss); the last two chunks are the output layer.
        var chunkLens = new List<int>();
        foreach (var c in mlp.GetParameterChunks()) chunkLens.Add(c.Length);
        int firstLen = chunkLens[0];
        int outputLen = chunkLens[chunkLens.Count - 1] + chunkLens[chunkLens.Count - 2];
        int total = 0; foreach (var l in chunkLens) total += l;
        int outputStart = total - outputLen;

        mlp.SetCreditRule(null);
        var backpropGrad = mlp.ComputeGradients(x, y);

        foreach (var rule in new[] { "DirectFeedbackAlignment", "FeedbackAlignment", "SignSymmetric" })
        {
            mlp.SetCreditRule(BuiltInRule(rule, seed: 123));
            var g = mlp.ComputeGradients(x, y);
            mlp.SetCreditRule(null);

            // Regression guard: credit must actually REACH the earliest hidden layer (a prior bug zeroed every
            // hidden layer's gradient — only the output layer trained, and only linearly-separable tasks "passed").
            double firstNorm = 0;
            for (int i = 0; i < firstLen; i++) firstNorm += g[i] * g[i];
            Assert.True(Math.Sqrt(firstNorm) > 1e-8,
                $"{rule}: first hidden layer received a zero gradient — credit did not reach it.");

            // The output layer is trained with the exact loss gradient, so its portion must match back-prop.
            double dot = 0, na = 0, nb = 0;
            for (int i = outputStart; i < total; i++) { dot += backpropGrad[i] * g[i]; na += backpropGrad[i] * backpropGrad[i]; nb += g[i] * g[i]; }
            double outCos = (na == 0 || nb == 0) ? 0 : dot / (Math.Sqrt(na) * Math.Sqrt(nb));
            Assert.True(outCos > 0.99,
                $"{rule}: output-layer gradient should equal the exact back-prop loss gradient (cosine={outCos:F4}).");
        }
    }

    [Fact]
    public void SignSymmetric_OnTransformer_ThrowsClearly_ButDFADoesNot()
    {
        Environment.SetEnvironmentVariable("AIDOTNET_DISABLE_GPU", "1");
        AiDotNet.Tests.TestInfrastructure.TestEngines.EnsureCpu();

        var (x, y, _) = MakeSeqData(4, seed: 3);
        var transformer = BuildTransformer();
        _ = transformer.Predict(x); // resolve shapes

        transformer.SetCreditRule(CreditRules.SignSymmetric<float>());
        Assert.Throws<NotSupportedException>(() => transformer.ComputeGradients(x, y));

        // DFA generalizes to attention and must NOT throw.
        transformer.SetCreditRule(CreditRules.DirectFeedbackAlignment<float>(seed: 1));
        var grad = transformer.ComputeGradients(x, y);
        Assert.True(grad.Length > 0);
    }

    private static double Cosine(Vector<double> a, Vector<double> b)
    {
        double dot = 0, na = 0, nb = 0;
        int n = Math.Min(a.Length, b.Length);
        for (int i = 0; i < n; i++)
        {
            dot += a[i] * b[i];
            na += a[i] * a[i];
            nb += b[i] * b[i];
        }
        if (na == 0 || nb == 0) return 0;
        return dot / (Math.Sqrt(na) * Math.Sqrt(nb));
    }

    // ===========================================================================================
    // Public extensible base class — a user-authored rule outside the library trains through the facade
    // ===========================================================================================

    /// <summary>
    /// A minimal custom credit rule authored "outside" the library by subclassing the public
    /// <see cref="CreditRuleBase{T}"/> and using only its protected helpers — proving the base is genuinely
    /// extensible and that <c>ConfigureCreditRule(ICreditRule&lt;T&gt;)</c> accepts it.
    /// </summary>
    private sealed class CustomDirectRule<T> : CreditRuleBase<T>
    {
        public CustomDirectRule(int? seed = null) : base(seed) { }
        public override string Name => "CustomDirectRule";

        public override void ComputeTeachingSignals(ICreditAssignmentContext<T> context)
        {
            int outputFeatures = context.OutputError.Shape[1];
            var feedback = EnsureFeedback(context, (layers, i) =>
                layers[i].IsOutputLayer ? null : (outputFeatures, layers[i].FlatFeatureSize));
            var error = ErrorMatrix(context);
            foreach (var layer in context.Layers)
            {
                if (layer.IsOutputLayer) continue;
                var projected = ProjectThrough(error, (feedback[layer.Index] ?? throw new InvalidOperationException("feedback[layer.Index] is null where it is required.")));
                layer.TeachingSignal = ToTeachingSignal(projected, layer.OutputShape);
            }
        }
    }

    [Fact(Timeout = 300000)]
    public async Task CustomCreditRuleBaseSubclass_TrainsMlp_ThroughFacade()
    {
        var (trainX, trainY, _) = MakeBlobs(300, seed: 1);
        var (testX, _, testLabels) = MakeBlobs(120, seed: 999);

        var mlp = BuildMlp();
        double before = Accuracy<double>(mlp.Predict, testX, testLabels, MlpClasses);

        var adam = new AdamOptimizer<double, Tensor<double>, Tensor<double>>(
            null,
            new AdamOptimizerOptions<double, Tensor<double>, Tensor<double>>
            {
                InitialLearningRate = 0.03,
                MaxIterations = 80,
                BatchSize = 32,
            });

        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(mlp)
            .ConfigureOptimizer(adam)
            .ConfigureCreditRule(new CustomDirectRule<double>(seed: 42)) // ICreditRule<T> overload
            .ConfigureLossFunction(new CategoricalCrossEntropyLoss<double>())
            .ConfigureDataLoader(new InMemoryDataLoader<double, Tensor<double>, Tensor<double>>(trainX, trainY))
            .BuildAsync();

        double after = Accuracy<double>(result.Predict, testX, testLabels, MlpClasses);
        Assert.True(after >= 0.60,
            $"Custom CreditRuleBase subclass should learn (held-out {after:F3} >= 0.60, chance {1.0 / MlpClasses:F3}, before {before:F3}).");
    }
}
