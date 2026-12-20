using System;
using System.Linq;
using System.Reflection;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.NeuralNetworks.Tabular;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

/// <summary>
/// Reference checks for the classic networks of issue #2982: echo state network spectral radius and seed,
/// Hopfield Hebbian storage, the entmoid activation, NEAT seeding and batched RBF prediction.
/// </summary>
public class ClassicNetworkReferenceTests
{
    private static NeuralNetworkArchitecture<double> Architecture(int inputs, int outputs, int? randomSeed = null)
        => new NeuralNetworkArchitecture<double>(
            inputType: AiDotNet.Enums.InputType.OneDimensional,
            taskType: AiDotNet.Enums.NeuralNetworkTaskType.Regression,
            inputSize: inputs,
            outputSize: outputs)
        {
            RandomSeed = randomSeed
        };

    private static TField Field<TField>(object owner, string name)
    {
        var field = owner.GetType().GetField(name, BindingFlags.Instance | BindingFlags.NonPublic);
        Assert.NotNull(field);
        var value = field?.GetValue(owner);
        Assert.NotNull(value);
        return (TField)(value ?? throw new InvalidOperationException(name));
    }

    private static EchoStateNetwork<double> Esn(int? seed, int? architectureSeed = null)
        => new EchoStateNetwork<double>(Architecture(1, 1, architectureSeed), 50, null,
            (AiDotNet.Interfaces.IActivationFunction<double>?)null, null, null, null,
            new EchoStateNetworkOptions { Seed = seed, Sparsity = 0.3 });

    private static double[] Values(Tensor<double> t) => Enumerable.Range(0, t.Length).Select(t.GetFlat).ToArray();

    private static double[] Flat(Matrix<double> m)
    {
        var values = new double[m.Rows * m.Columns];
        m.AsSpan().Slice(0, values.Length).CopyTo(values);
        return values;
    }

    // Item 6: numpy.linalg.eigvals of this matrix is 0.000267 +- 1.98802i, -0.40275, 0.50221, so the spectral radius is
    // 1.9880174124692416 (F:/refvenv numpy, scratch script ref2.py). A power-iteration Rayleigh quotient sees ~0 for the
    // dominant imaginary pair.
    [Fact]
    public void EchoStateNetwork_ScalesComplexDominantPairToExactRadius()
    {
        const double numpyRadius = 1.9880174124692416;
        var matrix = new Matrix<double>(new double[,]
        {
            { 0, -2, 0.1, 0 },
            { 2, 0, 0, 0.3 },
            { 0.2, 0, 0.5, 0 },
            { 0, 0.1, 0, -0.4 },
        });
        var esn = Esn(1);
        var scale = typeof(EchoStateNetwork<double>).GetMethod("ScaleToSpectralRadius", BindingFlags.Instance | BindingFlags.NonPublic);
        Assert.NotNull(scale);
        var scaled = (Matrix<double>)(scale?.Invoke(esn, new object[] { matrix, 0.9 }) ?? throw new InvalidOperationException());

        var before = Flat(matrix);
        var after = Flat(scaled);
        for (int i = 0; i < before.Length; i++)
            Assert.Equal(before[i] * 0.9 / numpyRadius, after[i], 12);
    }

    // Items 6 and 13: seeds 1 and 5 gave radii 4.649 and 1.519 (numpy eigvals) for the 0.9 target, and the reservoir
    // changed from run to run. ReservoirLayer.SpectralRadius is the numpy-verified routine (ReservoirSpectralRadiusTests).
    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    [InlineData(4)]
    [InlineData(5)]
    public void EchoStateNetwork_SeededReservoir_HasConfiguredRadiusAndIsReproducible(int seed)
    {
        var first = Field<Matrix<double>>(Esn(seed), "_reservoirWeights");
        var second = Field<Matrix<double>>(Esn(seed), "_reservoirWeights");

        Assert.Equal(Flat(first), Flat(second));
        double radius = ReservoirLayer<double>.SpectralRadius(
            AiDotNet.Tensors.Engines.AiDotNetEngine.Current, Tensor<double>.FromMatrix(first));
        Assert.Equal(0.9, radius, 10);
    }

    [Fact]
    public void EchoStateNetwork_FallsBackToArchitectureSeed()
    {
        var first = Field<Matrix<double>>(Esn(null, architectureSeed: 11), "_reservoirWeights");
        var second = Field<Matrix<double>>(Esn(null, architectureSeed: 11), "_reservoirWeights");
        Assert.Equal(Flat(first), Flat(second));
    }

    // Item 7: W = (1/P) sum_p p p^T with a zero diagonal, computed with numpy (np.outer, np.fill_diagonal; ref2.py).
    private static readonly double[] HebbianReference =
    {
        0, 0, 1, 0, 0, -1, 0, -1, 0, 0, 0, 1, -1, 0, -1, 0, 1, 0, 0, 0, 0, -1, 0, -1, 0, 1, 0, 0, -1, 0, -1, 0,
        0, -1, 0, -1, 0, 0, 1, 0, -1, 0, -1, 0, 0, 0, 0, 1, 0, -1, 0, -1, 1, 0, 0, 0, -1, 0, -1, 0, 0, 1, 0, 0,
    };

    [Fact]
    public void Hopfield_Train_StoresAveragedHebbianWeights_AndRetrainingDoesNotRedivide()
    {
        var hopfield = new HopfieldNetwork<double>(Architecture(8, 8), 8);
        var patterns = new System.Collections.Generic.List<Vector<double>>
        {
            new Vector<double>(new double[] { 1, -1, 1, -1, 1, -1, 1, -1 }),
            new Vector<double>(new double[] { 1, 1, 1, 1, -1, -1, -1, -1 }),
        };

        for (int call = 0; call < 2; call++)
        {
            hopfield.Train(patterns);
            var weights = Values(Field<Tensor<double>>(hopfield, "_weights"));
            Assert.Equal(HebbianReference.Length, weights.Length);
            for (int i = 0; i < weights.Length; i++)
                Assert.Equal(HebbianReference[i], weights[i], 12);
        }
    }

    [Fact]
    public void Hopfield_PatternsStoredOneCallAtATime_GiveTheSameMemoryAsStoredTogether()
    {
        // Hebbian storage is a sum over patterns: storing the two patterns in separate calls must give the same
        // W = (1/2)(p1 p1^T + p2 p2^T) as storing them together, not let the second call replace the first.
        var hopfield = new HopfieldNetwork<double>(Architecture(8, 8), 8);
        hopfield.Train(new System.Collections.Generic.List<Vector<double>> { new Vector<double>(new double[] { 1, -1, 1, -1, 1, -1, 1, -1 }) });
        hopfield.Train(new System.Collections.Generic.List<Vector<double>> { new Vector<double>(new double[] { 1, 1, 1, 1, -1, -1, -1, -1 }) });

        var weights = Values(Field<Tensor<double>>(hopfield, "_weights"));
        Assert.Equal(HebbianReference.Length, weights.Length);
        for (int i = 0; i < weights.Length; i++)
            Assert.Equal(HebbianReference[i], weights[i], 12);
    }

    [Fact]
    public void TabDpt_RejectsABackboneWithNoTokenMixing()
    {
        // NumLayers = 0 without feature attention leaves the [CLS] readout identical for every row.
        Assert.Throws<ArgumentException>(() => new TabDPTRegression<double>(6, 1,
            new AiDotNet.Models.Options.TabDPTOptions<double> { EmbeddingDimension = 8, NumHeads = 4, NumLayers = 0, UseFeatureAttention = false }));
        Assert.Throws<ArgumentException>(() => new TabDPTClassifier<double>(6, 3,
            new AiDotNet.Models.Options.TabDPTOptions<double> { EmbeddingDimension = 8, NumHeads = 4, NumLayers = 0, UseFeatureAttention = false }));
        // Feature attention alone still mixes the tokens.
        _ = new TabDPTRegression<double>(6, 1,
            new AiDotNet.Models.Options.TabDPTOptions<double> { EmbeddingDimension = 8, NumHeads = 4, NumLayers = 0, UseFeatureAttention = true });
    }

    [Fact]
    public void Pix2Pix_CallerOptimizer_StepsBothObjectiveOwners()
    {
        // An optimizer driving the model (TryTrainStepWithOptimizer, as Optimize does) takes every step, including
        // the objectives the generator and the discriminator own. A learning rate of 1e-300 leaves both networks
        // where they were; their own Adam optimizers would move them.
        NeuralNetworkArchitecture<double> Dense(AiDotNet.Enums.NeuralNetworkTaskType task, int input, int hidden, int output,
            AiDotNet.Interfaces.IActivationFunction<double> head) => new(
            inputType: AiDotNet.Enums.InputType.OneDimensional, taskType: task, inputSize: input, outputSize: output,
            layers: new System.Collections.Generic.List<AiDotNet.Interfaces.ILayer<double>>
            {
                new DenseLayer<double>(hidden, (AiDotNet.Interfaces.IActivationFunction<double>)new AiDotNet.ActivationFunctions.LeakyReLUActivation<double>()),
                new DenseLayer<double>(output, head),
            });
        Tensor<double> Rows(int rows, int columns, int seed)
        {
            var rng = new Random(seed);
            return new Tensor<double>(Enumerable.Range(0, rows * columns).Select(_ => rng.NextDouble() * 2 - 1).ToArray(), new[] { rows, columns });
        }

        double[] Snapshot(NeuralNetworkBase<double> network)
        {
            network.MaterializeParameters();
            var parameters = network.GetParameters();
            return Enumerable.Range(0, parameters.Length).Select(i => parameters[i]).ToArray();
        }

        var pix2pix = new Pix2Pix<double>(
            Dense(AiDotNet.Enums.NeuralNetworkTaskType.Generative, 16, 32, 4, new AiDotNet.ActivationFunctions.TanhActivation<double>()),
            Dense(AiDotNet.Enums.NeuralNetworkTaskType.Regression, 20, 32, 1, new AiDotNet.ActivationFunctions.IdentityActivation<double>()),
            AiDotNet.Enums.InputType.OneDimensional);
        var generatorBefore = Snapshot(pix2pix.Generator);
        var discriminatorBefore = Snapshot(pix2pix.Discriminator);
        var frozen = new AiDotNet.Optimizers.StochasticGradientDescentOptimizer<double, Tensor<double>, Tensor<double>>(null,
            new AiDotNet.Models.Options.StochasticGradientDescentOptimizerOptions<double, Tensor<double>, Tensor<double>>
            {
                InitialLearningRate = 1e-300,
                UseAdaptiveLearningRate = false,
                EnableGradientClipping = false,
            });

        Assert.True(pix2pix.TryTrainStepWithOptimizer(Rows(4, 16, 41), Rows(4, 4, 42), frozen, out string? reason), reason);

        foreach (var (name, before, network) in new[]
        {
            ("generator", generatorBefore, pix2pix.Generator),
            ("discriminator", discriminatorBefore, pix2pix.Discriminator),
        })
        {
            var after = Snapshot(network);
            double change = 0;
            for (int i = 0; i < after.Length; i++) change = Math.Max(change, Math.Abs(after[i] - before[i]));
            Assert.True(change < 1e-100, $"The {name} stepped with its own optimizer (max change {change}).");
        }
    }

    [Fact]
    public void Hopfield_MinibatchOfAFit_StoresTheWholeTrainingSet()
    {
        // The [0,1] rows map to the two bipolar patterns above (x = (p + 1) / 2). A fit that hands the network one
        // row per batch must still store both patterns: the last batch may not replace the first.
        var rows = new Tensor<double>(new double[]
        {
            1, 0, 1, 0, 1, 0, 1, 0,
            1, 1, 1, 1, 0, 0, 0, 0,
        }, new[] { 2, 8 });
        var hopfield = new HopfieldNetwork<double>(Architecture(8, 8), 8);
        using (NeuralNetworkBase<double>.ScopeTrainingSetExamples(2, new object(), rows))
        {
            for (int r = 0; r < 2; r++)
            {
                var row = new Tensor<double>(Enumerable.Range(0, 8).Select(c => rows[r, c]).ToArray(), new[] { 1, 8 });
                hopfield.Train(row, row);
            }
        }

        var weights = Values(Field<Tensor<double>>(hopfield, "_weights"));
        for (int i = 0; i < weights.Length; i++)
            Assert.Equal(HebbianReference[i], weights[i], 12);
    }

    // Item 8: entmax_alpha([x, 0])[0] and its derivative from the entmax package (entmax15, sparsemax,
    // entmax_bisect(alpha=1.25, n_iter=100)) with torch autograd, float64 (scratch script entmoid_ref.py).
    private static readonly double[] EntmoidInputs = { -2.5, -1.0, -0.5, 0.0, 0.3, 0.5, 1.0, 1.7, 2.5 };

    public static TheoryData<double, double[], double[]> EntmoidReference() => new()
    {
        {
            1.5,
            new[] { 0.0, 0.1692810861169262, 0.32600736366156174, 0.5000000000000001, 0.6054677083281893, 0.6739926363384381, 0.8307189138830738, 0.9803628186069359, 1.0 },
            new[] { 0.0, 0.2834733547569204, 0.3367599413002029, 0.3535533905932738, 0.3475589882538727, 0.3367599413002029, 0.28347335475692037, 0.12275877256905687, 0.0 }
        },
        {
            2.0,
            new[] { 0.0, 0.0, 0.25, 0.5, 0.65, 0.75, 1.0, 1.0, 1.0 },
            new[] { 0.0, 0.0, 0.5, 0.5, 0.5, 0.5, 0.0, 0.0, 0.0 }
        },
        {
            1.25,
            new[] { 0.018795876163218355, 0.22456959126972206, 0.354187706266347, 0.5, 0.5885724889890039, 0.6458122937336531, 0.7754304087302778, 0.9077615565743896, 0.9812041238367817 },
            new[] { 0.04827714326076706, 0.23388761851786277, 0.2804117972952839, 0.29730177875068026, 0.29113979157367154, 0.2804117972952839, 0.23388761851786277, 0.14184441581251916, 0.04827714326076704 }
        },
    };

    [Theory]
    [MemberData(nameof(EntmoidReference))]
    public void Entmoid_MatchesTwoClassEntmax(double alpha, double[] values, double[] derivatives)
    {
        var activation = new EntmoidActivation<double>(alpha);
        var input = new Tensor<double>(EntmoidInputs, new[] { EntmoidInputs.Length });
        var tensorValues = Values(activation.Activate(input));
        var tensorDerivatives = Values(activation.Derivative(input));
        for (int i = 0; i < EntmoidInputs.Length; i++)
        {
            Assert.Equal(values[i], activation.Activate(EntmoidInputs[i]), 12);
            Assert.Equal(values[i], tensorValues[i], 12);
            Assert.Equal(derivatives[i], activation.Derivative(EntmoidInputs[i]), 10);
            Assert.Equal(derivatives[i], tensorDerivatives[i], 10);
        }
    }

    [Theory]
    [InlineData(1.5)]
    [InlineData(2.0)]
    [InlineData(3.0)]
    public void Entmoid_SaturatesForHugeInputs(double alpha)
    {
        // (alpha - 1) * 1e308 overflows to infinity for alpha = 3; entmax([x, 0]) is exactly [1, 0] for x >= 1/(alpha-1).
        var activation = new EntmoidActivation<double>(alpha);
        Assert.Equal(1.0, activation.Activate(1e308));
        Assert.Equal(0.0, activation.Activate(-1e308));
        var tensor = Values(activation.Activate(new Tensor<double>(new[] { 1e308, -1e308 }, new[] { 2 })));
        Assert.Equal(1.0, tensor[0], 12);
        Assert.Equal(0.0, tensor[1], 12);
    }

    // Item 14: two NEAT models with the same NEATOptions.Seed differed by up to 2.8e-2 after identical training.
    [Fact]
    public void Neat_HonorsOptionsSeed()
    {
        var x = new Tensor<double>(new[] { 30, 2 });
        var y = new Tensor<double>(new[] { 30, 1 });
        for (int i = 0; i < 30; i++)
        {
            double a = (i % 6) / 5.0, b = (i / 6) / 4.0;
            x[i, 0] = a;
            x[i, 1] = b;
            y[i, 0] = 0.3 * a - 0.2 * b + 0.1;
        }

        double[] Run()
        {
            var neat = new NEAT<double>(Architecture(2, 1), 20, options: new NEATOptions { Seed = 3 });
            for (int step = 0; step < 5; step++) neat.Train(x, y);
            return Values(neat.Predict(x));
        }

        Assert.Equal(Run(), Run());
    }

    // Item 15: Predict rejected the [n, d] batch that Train accepts.
    [Fact]
    public void RadialBasisFunctionNetwork_PredictsABatchRowByRow()
    {
        var rbf = new RadialBasisFunctionNetwork<double>(Architecture(3, 1),
            options: new RadialBasisFunctionNetworkOptions { Seed = 3 });
        var x = new Tensor<double>(new[] { 6, 3 });
        for (int i = 0; i < 6; i++)
            for (int j = 0; j < 3; j++)
                x[i, j] = 0.1 * i - 0.05 * j;

        var batch = rbf.Predict(x);
        Assert.Equal(new[] { 6, 1 }, batch.Shape.ToArray());
        var batchValues = Values(batch);
        for (int i = 0; i < 6; i++)
        {
            var row = new Tensor<double>(new[] { x[i, 0], x[i, 1], x[i, 2] }, new[] { 3 });
            Assert.Equal(rbf.Predict(row).GetFlat(0), batchValues[i], 10);
        }
    }
}
