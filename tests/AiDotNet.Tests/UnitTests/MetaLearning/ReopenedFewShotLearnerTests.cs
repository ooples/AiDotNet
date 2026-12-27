using System;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.ActivationFunctions;
using AiDotNet.Data.Structures;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.MetaLearning;
using AiDotNet.MetaLearning.Algorithms;
using AiDotNet.MetaLearning.Options;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Helpers;
using Xunit;
using Rows = AiDotNet.Tensors.LinearAlgebra.Tensor<double>;

namespace AiDotNet.Tests.UnitTests.MetaLearning;

/// <summary>
/// A few-shot learner that is saved and reopened in a new learner adapts to a new table as the one that was trained:
/// its bytes hold everything it learned that an answer depends on.
/// </summary>
public class ReopenedFewShotLearnerTests
{
    private const int Columns = 4, Classes = 3, Shots = 3, Queries = 4, ContextInputs = 5;
    // LFT needs several tables in a round: it learns on tables the round did not practice on.
    private const int Tables = 4, Rounds = 3;
    private const int Width = 32, MemoryWidth = 40, OwnSteps = 5;
    private const double Rate = .003, LibraryRate = .001, OwnRate = .1;
    // Rounding may differ between two networks with the same weights. What training changes is far larger.
    private const double Rounding = 1e-9, Learned = 1e-6;

    private static readonly MetaLearningAlgorithmType[] Types =
    {
        MetaLearningAlgorithmType.MAML,
        MetaLearningAlgorithmType.Reptile,
        MetaLearningAlgorithmType.ANIL,
        MetaLearningAlgorithmType.BOIL,
        MetaLearningAlgorithmType.MetaSGD,
        MetaLearningAlgorithmType.iMAML,
        MetaLearningAlgorithmType.MAMLPlusPlus,
        MetaLearningAlgorithmType.SparseMAML,
        MetaLearningAlgorithmType.WarpGrad,
        MetaLearningAlgorithmType.MatchingNetworks,
        MetaLearningAlgorithmType.RelationNetwork,
        MetaLearningAlgorithmType.MetaBaseline,
        MetaLearningAlgorithmType.SimpleShot,
        MetaLearningAlgorithmType.R2D2,
        MetaLearningAlgorithmType.FRN,
        MetaLearningAlgorithmType.DKT,
        MetaLearningAlgorithmType.HyperShot,
        MetaLearningAlgorithmType.SetFeat,
        MetaLearningAlgorithmType.FEAT,
        MetaLearningAlgorithmType.SNAIL,
        MetaLearningAlgorithmType.TADAM,
        MetaLearningAlgorithmType.MetaOptNet,
        MetaLearningAlgorithmType.MCL,
        MetaLearningAlgorithmType.ATAML,
        MetaLearningAlgorithmType.CAVIA,
        MetaLearningAlgorithmType.OML,
        MetaLearningAlgorithmType.PACOH,
        MetaLearningAlgorithmType.LFT,
        MetaLearningAlgorithmType.MANN,
        MetaLearningAlgorithmType.VERSA,
        MetaLearningAlgorithmType.AWGIM,
        MetaLearningAlgorithmType.CNP,
        MetaLearningAlgorithmType.ANP,
        MetaLearningAlgorithmType.NP,
        MetaLearningAlgorithmType.TETNP
    };

    public static TheoryData<MetaLearningAlgorithmType> Learners()
    {
        var data = new TheoryData<MetaLearningAlgorithmType>();
        foreach (var type in Types) data.Add(type);
        return data;
    }

    [Theory(Timeout = 120000)]
    [MemberData(nameof(Learners))]
    public async Task AReopenedLearnerAdaptsLikeTheTrainedOne(MetaLearningAlgorithmType type)
    {
        await Task.Yield();
        var task = Table(type, 99);
        var untrained = Answers(Create(type, seed: 1), task);
        var trained = Create(type, seed: 1);
        Practice(trained, type);
        // Other starting values, so that anything the bytes leave out shows.
        var reopened = Reopen(trained, Create(type, seed: 2));

        var expected = Answers(trained, task);
        var actual = Answers(reopened, task);

        Assert.True(Difference(untrained, expected) > Learned, "Training changed no answer, so this shows nothing.");
        Assert.True(Difference(expected, actual) <= Rounding, $"The answers differ by up to {Difference(expected, actual):R}.");
    }

    [Fact(Timeout = 120000)]
    public async Task AReopenedMannKeepsItsMemoryAndWriteGate()
    {
        await Task.Yield();
        const MetaLearningAlgorithmType type = MetaLearningAlgorithmType.MANN;
        MANNAlgorithm<double, Rows, Rows> Keeping(int seed, int slots) => new(new(Network(type, seed))
        {
            NumClasses = Classes, MemoryKeySize = MemoryWidth, MemoryValueSize = Classes, MemorySize = slots, NumReadHeads = 4,
            ClearMemoryBetweenTasks = false, OuterLearningRate = .05, RandomSeed = seed
        });
        var trained = Keeping(1, 64);
        double gate = trained.GateLogitForTesting[0];
        Practice(trained, type);
        Assert.NotEqual(gate, trained.GateLogitForTesting[0]);
        var task = Table(type, 99);
        var expected = Answers(trained, task);

        // The new learner's memory has another size, which the file overrules.
        var actual = Answers(Reopen(trained, Keeping(2, 16)), task);

        Assert.True(Difference(expected, actual) <= Rounding, $"The answers differ by up to {Difference(expected, actual):R}.");
    }

    [Fact(Timeout = 120000)]
    public async Task AReopenedLftKeepsItsTransformation()
    {
        await Task.Yield();
        const MetaLearningAlgorithmType type = MetaLearningAlgorithmType.LFT;
        var trained = Assert.IsType<LFTAlgorithm<double, Rows, Rows>>(Create(type, seed: 1));
        var start = trained.Transformation.ScaleHyperparameters.ToArray();
        Practice(trained, type);
        var reopened = Assert.IsType<LFTAlgorithm<double, Rows, Rows>>(Reopen(trained, Create(type, seed: 2)));

        Assert.NotEqual(start, trained.Transformation.ScaleHyperparameters.ToArray());
        Assert.Equal(trained.Transformation.ScaleHyperparameters.ToArray(), reopened.Transformation.ScaleHyperparameters.ToArray());
        Assert.Equal(trained.Transformation.BiasHyperparameters.ToArray(), reopened.Transformation.BiasHyperparameters.ToArray());
    }

    private static void Practice(MetaLearnerBase<double, Rows, Rows> learner, MetaLearningAlgorithmType type)
    {
        for (int round = 0; round < Rounds; round++)
        {
            double loss = learner.MetaTrain(new TaskBatch<double, Rows, Rows>(
                Enumerable.Range(round * Tables, Tables).Select(seed => Table(type, seed)).ToArray()));
            Assert.False(double.IsNaN(loss) || double.IsInfinity(loss), $"The loss of round {round} is {loss}.");
        }
    }

    private static MetaLearnerBase<double, Rows, Rows> Reopen(
        MetaLearnerBase<double, Rows, Rows> trained, MetaLearnerBase<double, Rows, Rows> fresh)
    {
        using (AiDotNet.Helpers.ModelPersistenceGuard.InternalOperation())
        {
            fresh.Deserialize(trained.Serialize());
        }

        return fresh;
    }

    private static double[] Answers(MetaLearnerBase<double, Rows, Rows> learner, MetaLearningTask<double, Rows, Rows> task)
    {
        var answers = learner.Adapt(task).Predict(task.QuerySetX).ToArray();
        Assert.True(answers.Length >= Classes * Queries * Classes, $"It gave only {answers.Length} numbers.");
        Assert.DoesNotContain(answers, v => double.IsNaN(v) || double.IsInfinity(v));
        return answers;
    }

    private static double Difference(double[] left, double[] right)
    {
        Assert.Equal(left.Length, right.Length);
        return left.Zip(right, (a, b) => Math.Abs(a - b)).Max();
    }

    /// <summary>A small table whose classes lie around points of their own. The rows go class by class.</summary>
    private static MetaLearningTask<double, Rows, Rows> Table(MetaLearningAlgorithmType type, int seed)
    {
        var random = RandomHelper.CreateSeededRandom(1000 + seed);
        var middles = Enumerable.Range(0, Classes)
            .Select(_ => Enumerable.Range(0, Columns).Select(_ => random.NextDouble() * 4 - 2).ToArray()).ToArray();
        (Rows X, Rows Y) Draw(int each)
        {
            var x = new Rows(new[] { Classes * each, Columns });
            var y = new Rows(new[] { Classes * each });
            for (int row = 0; row < Classes * each; row++)
            {
                y[row] = row / each;
                for (int column = 0; column < Columns; column++)
                    x[row, column] = middles[row / each][column] + random.NextDouble() - .5;
            }

            return (x, y);
        }

        var support = Draw(Shots);
        var query = Draw(Queries);
        return new MetaLearningTask<double, Rows, Rows>
        {
            SupportSetX = support.X, SupportSetY = support.Y, QuerySetX = query.X, QuerySetY = query.Y,
            NumWays = Classes, NumShots = Shots, NumQueryPerClass = Queries, Name = $"{type}-{seed}"
        };
    }

    /// <summary>Whether the network itself scores the classes. For the others it describes a row in numbers.</summary>
    private static bool ScoresClasses(MetaLearningAlgorithmType type) => type is MetaLearningAlgorithmType.MAML
        or MetaLearningAlgorithmType.Reptile or MetaLearningAlgorithmType.MetaSGD or MetaLearningAlgorithmType.iMAML
        or MetaLearningAlgorithmType.MAMLPlusPlus or MetaLearningAlgorithmType.SparseMAML or MetaLearningAlgorithmType.WarpGrad
        or MetaLearningAlgorithmType.CAVIA or MetaLearningAlgorithmType.OML or MetaLearningAlgorithmType.PACOH;

    private static FeedForwardNeuralNetwork<double> Network(MetaLearningAlgorithmType type, int seed)
    {
        int inputs = Columns + (type == MetaLearningAlgorithmType.CAVIA ? ContextInputs : 0);
        int outputs = ScoresClasses(type) ? Classes : type == MetaLearningAlgorithmType.MANN ? MemoryWidth : Width;
        IActivationFunction<double> relu = new ReLUActivation<double>(), identity = new IdentityActivation<double>();
        var network = new FeedForwardNeuralNetwork<double>(new NeuralNetworkArchitecture<double>(InputType.OneDimensional,
            NeuralNetworkTaskType.Regression, inputSize: inputs, outputSize: outputs,
            layers: new() { new DenseLayer<double>(16, relu), new DenseLayer<double>(outputs, identity) }) { RandomSeed = seed });
        // One pass gives the layers their size.
        network.Predict(new Rows(new[] { 1, inputs }));
        return network;
    }

    /// <summary>The learners as Crowd Trainer sets them.</summary>
    private static MetaLearnerBase<double, Rows, Rows> Create(MetaLearningAlgorithmType type, int seed)
    {
        var net = Network(type, seed);
        AdamOptimizer<double, Rows, Rows> Adam(double rate = Rate)
            => new(net, new AdamOptimizerOptions<double, Rows, Rows> { InitialLearningRate = rate });
        var loss = new CrossEntropyWithLogitsLoss<double>();
        return type switch
        {
            MetaLearningAlgorithmType.MAML => new MAMLAlgorithm<double, Rows, Rows>(new(net)
            {
                LossFunction = loss, InnerLearningRate = OwnRate, AdaptationSteps = OwnSteps, OuterLearningRate = Rate, MetaOptimizer = Adam(),
                RandomSeed = seed, MetaBatchSize = Tables, NumMetaIterations = Rounds
            }),
            MetaLearningAlgorithmType.Reptile => new ReptileAlgorithm<double, Rows, Rows>(new(net)
            {
                LossFunction = loss, InnerLearningRate = OwnRate, AdaptationSteps = OwnSteps, OuterLearningRate = .2, FinalOuterLearningRate = null,
                RandomSeed = seed, MetaBatchSize = Tables, NumMetaIterations = Rounds
            }),
            MetaLearningAlgorithmType.ANIL => new ANILAlgorithm<double, Rows, Rows>(new(net)
            {
                LossFunction = loss, NumClasses = Classes, FeatureDimension = Width, InnerLearningRate = OwnRate, AdaptationSteps = OwnSteps,
                OuterLearningRate = Rate, MetaOptimizer = Adam(), RandomSeed = seed, MetaBatchSize = Tables, NumMetaIterations = Rounds
            }),
            MetaLearningAlgorithmType.BOIL => new BOILAlgorithm<double, Rows, Rows>(new(net)
            {
                LossFunction = loss, NumClasses = Classes, FeatureDimension = Width, InnerLearningRate = OwnRate, AdaptationSteps = OwnSteps,
                OuterLearningRate = Rate, MetaOptimizer = Adam(), RandomSeed = seed, MetaBatchSize = Tables, NumMetaIterations = Rounds
            }),
            MetaLearningAlgorithmType.MetaSGD => new MetaSGDAlgorithm<double, Rows, Rows>(new(net)
            {
                LossFunction = loss, InnerSteps = 3, AdaptationSteps = 3, OuterLearningRate = .05,
                RandomSeed = seed, MetaBatchSize = Tables, NumMetaIterations = Rounds
            }),
            MetaLearningAlgorithmType.iMAML => new iMAMLAlgorithm<double, Rows, Rows>(new(net)
            {
                LossFunction = loss, InnerLearningRate = OwnRate, AdaptationSteps = 10, OuterLearningRate = Rate, GradientClipThreshold = 10,
                MetaOptimizer = Adam(), RandomSeed = seed, MetaBatchSize = Tables, NumMetaIterations = Rounds
            }),
            MetaLearningAlgorithmType.MAMLPlusPlus => new MAMLPlusPlusAlgorithm<double, Rows, Rows>(new(net)
            {
                LossFunction = loss, InnerLearningRate = OwnRate, AdaptationSteps = OwnSteps, OuterLearningRate = Rate,
                MetaOptimizer = Adam(), RandomSeed = seed, MetaBatchSize = Tables, NumMetaIterations = Rounds
            }),
            MetaLearningAlgorithmType.SparseMAML => new SparseMAMLAlgorithm<double, Rows, Rows>(new(net)
            {
                LossFunction = loss, InnerLearningRate = OwnRate, AdaptationSteps = 10, OuterLearningRate = Rate, MetaOptimizer = Adam(),
                RandomSeed = seed, MetaBatchSize = Tables, NumMetaIterations = Rounds
            }),
            MetaLearningAlgorithmType.WarpGrad => new WarpGradAlgorithm<double, Rows, Rows>(new(net)
            {
                LossFunction = loss, InnerLearningRate = OwnRate, AdaptationSteps = OwnSteps, OuterLearningRate = Rate, UseDiagonalWarp = true,
                MetaOptimizer = Adam(), RandomSeed = seed, MetaBatchSize = Tables, NumMetaIterations = Rounds
            }),
            MetaLearningAlgorithmType.MatchingNetworks => new MatchingNetworksAlgorithm<double, Rows, Rows>(new(net)
            {
                NumClasses = Classes, Temperature = .1, OuterLearningRate = Rate, MetaOptimizer = Adam(),
                RandomSeed = seed, MetaBatchSize = Tables, NumMetaIterations = Rounds
            }),
            MetaLearningAlgorithmType.RelationNetwork => new RelationNetworkAlgorithm<double, Rows, Rows>(new(net)
            {
                NumClasses = Classes, RelationHiddenDimension = 32, AggregationMethod = RelationAggregationMethod.Mean, OuterLearningRate = Rate,
                MetaOptimizer = Adam(), RandomSeed = seed, MetaBatchSize = Tables, NumMetaIterations = Rounds
            }),
            MetaLearningAlgorithmType.MetaBaseline => new MetaBaselineAlgorithm<double, Rows, Rows>(new(net)
            {
                OuterLearningRate = Rate, MetaOptimizer = Adam(), RandomSeed = seed, MetaBatchSize = Tables, NumMetaIterations = Rounds
            }),
            MetaLearningAlgorithmType.SimpleShot => new SimpleShotAlgorithm<double, Rows, Rows>(new(net)
            {
                DistanceMetric = "euclidean", OuterLearningRate = Rate, MetaOptimizer = Adam(),
                RandomSeed = seed, MetaBatchSize = Tables, NumMetaIterations = Rounds
            }),
            MetaLearningAlgorithmType.R2D2 => new R2D2Algorithm<double, Rows, Rows>(new(net)
            {
                OuterLearningRate = Rate, MetaOptimizer = Adam(), RandomSeed = seed, MetaBatchSize = Tables, NumMetaIterations = Rounds
            }),
            MetaLearningAlgorithmType.FRN => new FRNAlgorithm<double, Rows, Rows>(new(net)
            {
                OuterLearningRate = Rate, MetaOptimizer = Adam(), RandomSeed = seed, MetaBatchSize = Tables, NumMetaIterations = Rounds
            }),
            MetaLearningAlgorithmType.DKT => new DKTAlgorithm<double, Rows, Rows>(new(net)
            {
                KernelLengthScale = 4, OuterLearningRate = Rate, MetaOptimizer = Adam(),
                RandomSeed = seed, MetaBatchSize = Tables, NumMetaIterations = Rounds
            }),
            MetaLearningAlgorithmType.HyperShot => new HyperShotAlgorithm<double, Rows, Rows>(new(net)
            {
                HypernetHiddenDim = 32, OuterLearningRate = Rate, MetaOptimizer = Adam(),
                RandomSeed = seed, MetaBatchSize = Tables, NumMetaIterations = Rounds
            }),
            MetaLearningAlgorithmType.SetFeat => new SetFeatAlgorithm<double, Rows, Rows>(new(net)
            {
                SetEncoderDim = 32, OuterLearningRate = Rate, MetaOptimizer = Adam(),
                RandomSeed = seed, MetaBatchSize = Tables, NumMetaIterations = Rounds
            }),
            MetaLearningAlgorithmType.FEAT => new FEATAlgorithm<double, Rows, Rows>(new(net)
            {
                TransformerDim = 32, Temperature = 1, OuterLearningRate = Rate, MetaOptimizer = Adam(),
                RandomSeed = seed, MetaBatchSize = Tables, NumMetaIterations = Rounds
            }),
            MetaLearningAlgorithmType.SNAIL => new SNAILAlgorithm<double, Rows, Rows>(new(net)
            {
                NumBlocks = 1, NumTCFilters = 16, AttentionKeyDim = 32, AttentionValueDim = 32, MaxSequenceLength = 64, OuterLearningRate = Rate,
                MetaOptimizer = Adam(), RandomSeed = seed, MetaBatchSize = Tables, NumMetaIterations = Rounds
            }),
            MetaLearningAlgorithmType.TADAM => new TADAMAlgorithm<double, Rows, Rows>(new(net)
            {
                NumClasses = Classes, EmbeddingDimension = Width, TaskEmbeddingDimension = 32, InitialTemperature = .1, OuterLearningRate = Rate,
                MetaOptimizer = Adam(), RandomSeed = seed, MetaBatchSize = Tables, NumMetaIterations = Rounds
            }),
            MetaLearningAlgorithmType.MetaOptNet => new MetaOptNetAlgorithm<double, Rows, Rows>(new(net)
            {
                NumClasses = Classes, EmbeddingDimension = Width, SolverType = ConvexSolverType.RidgeRegression, InitialTemperature = 10,
                OuterLearningRate = Rate, MetaOptimizer = Adam(), RandomSeed = seed, MetaBatchSize = Tables, NumMetaIterations = Rounds
            }),
            MetaLearningAlgorithmType.MCL => new MCLAlgorithm<double, Rows, Rows>(new(net)
            {
                NumWays = Classes, ProjectionDim = 32, OuterLearningRate = Rate, MetaOptimizer = Adam(),
                RandomSeed = seed, MetaBatchSize = Tables, NumMetaIterations = Rounds
            }),
            MetaLearningAlgorithmType.ATAML => new ATAMLAlgorithm<double, Rows, Rows>(new(net)
            {
                LossFunction = loss, NumClasses = Classes, AdaptationSteps = 5, GradientClipThreshold = 1, OuterLearningRate = LibraryRate,
                MetaOptimizer = Adam(LibraryRate), RandomSeed = seed, MetaBatchSize = Tables, NumMetaIterations = Rounds
            }),
            MetaLearningAlgorithmType.CAVIA => new CAVIAAlgorithm<double, Rows, Rows>(new(net)
            {
                LossFunction = loss, ContextDimension = ContextInputs, InnerLearningRate = 1, AdaptationSteps = 5, OuterLearningRate = LibraryRate,
                MetaOptimizer = Adam(LibraryRate), RandomSeed = seed, MetaBatchSize = Tables, NumMetaIterations = Rounds
            }),
            MetaLearningAlgorithmType.OML => new OMLAlgorithm<double, Rows, Rows>(new(net)
            {
                LossFunction = loss, OuterLearningRate = LibraryRate, MetaOptimizer = Adam(LibraryRate),
                RandomSeed = seed, MetaBatchSize = Tables, NumMetaIterations = Rounds
            }),
            MetaLearningAlgorithmType.PACOH => new PACOHAlgorithm<double, Rows, Rows>(new(net)
            {
                LossFunction = loss, OuterLearningRate = LibraryRate, MetaOptimizer = Adam(LibraryRate),
                RandomSeed = seed, MetaBatchSize = Tables, NumMetaIterations = Rounds
            }),
            MetaLearningAlgorithmType.LFT => new LFTAlgorithm<double, Rows, Rows>(new(net)
            {
                FeatureDimension = Width, OutputDimension = Classes, OuterLearningRate = LibraryRate, MetaOptimizer = Adam(LibraryRate),
                RandomSeed = seed, MetaBatchSize = Tables, NumMetaIterations = Rounds
            }),
            MetaLearningAlgorithmType.MANN => new MANNAlgorithm<double, Rows, Rows>(new(net)
            {
                NumClasses = Classes, MemoryKeySize = MemoryWidth, MemoryValueSize = Classes, MemorySize = 128,
                NumReadHeads = 4, UsageDecay = .99, OuterLearningRate = LibraryRate, MetaOptimizer = Adam(LibraryRate),
                RandomSeed = seed, MetaBatchSize = Tables, NumMetaIterations = Rounds
            }),
            MetaLearningAlgorithmType.VERSA => new VERSAAlgorithm<double, Rows, Rows>(new(net)
            {
                AmortizationHiddenDim = Width, AmortizationNumLayers = 3, AmortizationDropout = .1, OuterLearningRate = LibraryRate,
                MetaOptimizer = Adam(LibraryRate), RandomSeed = seed, MetaBatchSize = Tables, NumMetaIterations = Rounds
            }),
            MetaLearningAlgorithmType.AWGIM => new AWGIMAlgorithm<double, Rows, Rows>(new(net)
            {
                NumClasses = Classes, EmbeddingDimension = Width, OuterLearningRate = LibraryRate,
                RandomSeed = seed, MetaBatchSize = Tables, NumMetaIterations = Rounds
            }),
            MetaLearningAlgorithmType.CNP => new CNPAlgorithm<double, Rows, Rows>(new(net)
            {
                RepresentationDim = 128, OuterLearningRate = LibraryRate, MetaOptimizer = Adam(LibraryRate),
                RandomSeed = seed, MetaBatchSize = Tables, NumMetaIterations = Rounds
            }),
            MetaLearningAlgorithmType.ANP => new ANPAlgorithm<double, Rows, Rows>(new(net)
            {
                RepresentationDim = 128, LatentDim = 128, NumAttentionHeads = 8, OuterLearningRate = LibraryRate, MetaOptimizer = Adam(LibraryRate),
                RandomSeed = seed, MetaBatchSize = Tables, NumMetaIterations = Rounds
            }),
            MetaLearningAlgorithmType.NP => new NPAlgorithm<double, Rows, Rows>(new(net)
            {
                OuterLearningRate = LibraryRate, MetaOptimizer = Adam(LibraryRate),
                RandomSeed = seed, MetaBatchSize = Tables, NumMetaIterations = Rounds
            }),
            MetaLearningAlgorithmType.TETNP => new TETNPAlgorithm<double, Rows, Rows>(new(net)
            {
                RepresentationDim = 128, NumHeads = 8, OuterLearningRate = LibraryRate, MetaOptimizer = Adam(LibraryRate),
                RandomSeed = seed, MetaBatchSize = Tables, NumMetaIterations = Rounds
            }),
            _ => throw new ArgumentOutOfRangeException(nameof(type), type, "Not one of the few-shot learners tested here.")
        };
    }
}
