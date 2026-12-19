using System;
using System.Threading.Tasks;
using AiDotNet.AutoML;
using AiDotNet.AutoML.SearchSpace;
using AiDotNet.Enums;
using AiDotNet.LinearAlgebra;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Interfaces;
using Xunit;

namespace AiDotNet.Tests.UnitTests.AutoML
{
    public class GradientBasedNASTests
    {
        [Fact(Timeout = 300000)]
        public async Task SuperNet_Constructor_Initializes_Correctly()
        {
            // Arrange & Act
            var searchSpace = new SearchSpaceBase<double>();
            var supernet = new SuperNet<double>(searchSpace, numNodes: 4);

            // Assert
            Assert.NotNull(supernet);
            Assert.True(supernet.GetType().IsGenericType);
            Assert.Equal(typeof(SuperNet<double>), supernet.GetType());
            Assert.True(supernet.ParameterCount > 0);
        }

        [Fact(Timeout = 300000)]
        public async Task SuperNet_Implements_IFullModel_Interface()
        {
            // Arrange
            var searchSpace = new SearchSpaceBase<double>();
            var supernet = new SuperNet<double>(searchSpace);

            // Act
            var parameters = supernet.GetParameters();
            var metadata = supernet.GetModelMetadata();
            var clone = supernet.Clone();

            // Assert
            Assert.NotNull(parameters);
            Assert.True(parameters.Length > 0);
            Assert.NotNull(metadata);
            Assert.Equal("Differentiable Architecture Search SuperNet", metadata.Description);
            Assert.NotNull(clone);
            Assert.NotSame(supernet, clone);
        }

        [Fact(Timeout = 300000)]
        public async Task SuperNet_Predict_Returns_Valid_Output()
        {
            // Arrange
            var searchSpace = new SearchSpaceBase<double>();
            var supernet = new SuperNet<double>(searchSpace, numNodes: 3);
            var input = new Tensor<double>(new[] { 1, 10 });
            for (int i = 0; i < input.Shape[1]; i++)
                input[0, i] = 1.0;

            // Act
            var output = supernet.Predict(input);

            // Assert
            Assert.NotNull(output);
            Assert.Equal(input.Shape.ToArray(), output.Shape.ToArray());
        }

        [Fact(Timeout = 300000)]
        public async Task SuperNet_GetArchitectureParameters_Returns_Valid_Alphas()
        {
            // Arrange
            var searchSpace = new SearchSpaceBase<double>();
            var supernet = new SuperNet<double>(searchSpace, numNodes: 4);

            // Act
            var alphas = supernet.GetArchitectureParameters();

            // Assert
            Assert.NotNull(alphas);
            Assert.Equal(4, alphas.Count); // One alpha matrix per node
            Assert.True(alphas[0].Rows == 1); // First node has 1 previous node (input)
            Assert.True(alphas[1].Rows == 2); // Second node has 2 previous nodes
            Assert.True(alphas[2].Rows == 3); // Third node has 3 previous nodes
            Assert.True(alphas[3].Rows == 4); // Fourth node has 4 previous nodes
        }

        [Fact(Timeout = 300000)]
        public async Task SuperNet_DeriveArchitecture_Returns_Valid_Architecture()
        {
            // Arrange
            var searchSpace = new SearchSpaceBase<double>();
            var supernet = new SuperNet<double>(searchSpace, numNodes: 3);

            // Act
            var architecture = supernet.DeriveArchitecture();

            // Assert
            Assert.NotNull(architecture);
            Assert.True(architecture.Operations.Count > 0);
            Assert.True(architecture.NodeCount >= 3);
            var description = architecture.GetDescription();
            Assert.Contains("Architecture with", description);
        }

        [Fact(Timeout = 300000)]
        public async Task SuperNet_ComputeValidationLoss_Returns_Numeric_Value()
        {
            // Arrange
            var searchSpace = new SearchSpaceBase<double>();
            var supernet = new SuperNet<double>(searchSpace, numNodes: 2);
            var data = new Tensor<double>(new[] { 1, 10 });
            var labels = new Tensor<double>(new[] { 1, 10 });
            for (int i = 0; i < 10; i++)
            {
                data[0, i] = 1.0;
                labels[0, i] = 1.0;
            }

            // Act
            var loss = supernet.ComputeValidationLoss(data, labels);

            // Assert
            Assert.True(loss >= 0.0);
        }

        [Fact(Timeout = 300000)]
        public async Task SuperNet_BackwardArchitecture_Updates_Gradients()
        {
            // Arrange
            var searchSpace = new SearchSpaceBase<double>();
            var supernet = new SuperNet<double>(searchSpace, numNodes: 2);
            var data = new Tensor<double>(new[] { 1, 5 });
            var labels = new Tensor<double>(new[] { 1, 5 });
            for (int i = 0; i < 5; i++)
            {
                data[0, i] = 1.0;
                labels[0, i] = 1.0;
            }

            // Act
            supernet.BackwardArchitecture(data, labels);
            var gradients = supernet.GetArchitectureGradients();

            // Assert
            Assert.NotNull(gradients);
            Assert.Equal(2, gradients.Count);
        }

        [Fact(Timeout = 300000)]
        public async Task SuperNet_BackwardWeights_Updates_Weight_Gradients()
        {
            // Arrange
            var searchSpace = new SearchSpaceBase<double>();
            var supernet = new SuperNet<double>(searchSpace, numNodes: 2);
            var data = new Tensor<double>(new[] { 1, 5 });
            var labels = new Tensor<double>(new[] { 1, 5 });
            for (int i = 0; i < 5; i++)
            {
                data[0, i] = 1.0;
                labels[0, i] = 1.0;
            }

            // Force weight initialization by calling predict first
            supernet.Predict(data);

            // Act
            supernet.BackwardWeights(data, labels, supernet.DefaultLossFunction);
            var weightGrads = supernet.GetWeightGradients();

            // Assert
            Assert.NotNull(weightGrads);
        }

        [Fact(Timeout = 300000)]
        public async Task NeuralArchitectureSearch_GradientBased_Completes_Successfully()
        {
            // Arrange
            var nas = new NeuralArchitectureSearch<double>(
                NeuralArchitectureSearchStrategy.GradientBased,
                maxEpochs: 5); // Small number for testing

            var trainData = new Tensor<double>(new[] { 10, 10 });
            var trainLabels = new Tensor<double>(new[] { 10, 10 });
            var valData = new Tensor<double>(new[] { 5, 10 });
            var valLabels = new Tensor<double>(new[] { 5, 10 });

            // Initialize with random data
            var random = RandomHelper.CreateSeededRandom(42);
            for (int i = 0; i < 10; i++)
                for (int j = 0; j < 10; j++)
                    trainData[i, j] = random.NextDouble();
            for (int i = 0; i < 10; i++)
                for (int j = 0; j < 10; j++)
                    trainLabels[i, j] = random.NextDouble();
            for (int i = 0; i < 5; i++)
                for (int j = 0; j < 10; j++)
                    valData[i, j] = random.NextDouble();
            for (int i = 0; i < 5; i++)
                for (int j = 0; j < 10; j++)
                    valLabels[i, j] = random.NextDouble();

            // Act
            var architecture = await nas.SearchAsync(trainData, trainLabels, valData, valLabels);

            // Assert
            Assert.NotNull(architecture);
            Assert.Equal(AutoMLStatus.Completed, nas.Status);
            Assert.NotNull(nas.BestArchitecture);
            Assert.True(nas.BestScore >= 0.0);
        }

        [Fact(Timeout = 300000)]
        public async Task NeuralArchitectureSearch_RandomSearch_Completes_Successfully()
        {
            // Arrange
            var nas = new NeuralArchitectureSearch<double>(
                NeuralArchitectureSearchStrategy.RandomSearch,
                maxEpochs: 5);

            var trainData = new Tensor<double>(new[] { 10, 10 });
            var trainLabels = new Tensor<double>(new[] { 10, 10 });
            var valData = new Tensor<double>(new[] { 5, 10 });
            var valLabels = new Tensor<double>(new[] { 5, 10 });

            // Initialize with random data
            var random = RandomHelper.CreateSeededRandom(42);
            for (int i = 0; i < 10; i++)
                for (int j = 0; j < 10; j++)
                    trainData[i, j] = random.NextDouble();
            for (int i = 0; i < 10; i++)
                for (int j = 0; j < 10; j++)
                    trainLabels[i, j] = random.NextDouble();
            for (int i = 0; i < 5; i++)
                for (int j = 0; j < 10; j++)
                    valData[i, j] = random.NextDouble();
            for (int i = 0; i < 5; i++)
                for (int j = 0; j < 10; j++)
                    valLabels[i, j] = random.NextDouble();

            // Act
            var architecture = await nas.SearchAsync(trainData, trainLabels, valData, valLabels);

            // Assert
            Assert.NotNull(architecture);
            Assert.Equal(AutoMLStatus.Completed, nas.Status);
        }

        [Fact(Timeout = 300000)]
        public async Task SearchSpace_Has_Valid_Default_Operations()
        {
            // Arrange & Act
            var searchSpace = new SearchSpaceBase<double>();

            // Assert
            Assert.NotNull(searchSpace.Operations);
            Assert.True(searchSpace.Operations.Count > 0);
            Assert.Contains("identity", searchSpace.Operations);
            Assert.True(searchSpace.MaxNodes > 0);
        }

        [Fact(Timeout = 300000)]
        public async Task Architecture_AddOperation_Increases_NodeCount()
        {
            // Arrange
            var arch = new Architecture<double>();

            // Act
            arch.AddOperation(1, 0, "conv3x3");
            arch.AddOperation(2, 0, "maxpool");
            arch.AddOperation(2, 1, "identity");

            // Assert
            Assert.Equal(3, arch.Operations.Count);
            Assert.Equal(3, arch.NodeCount);
        }

        [Fact(Timeout = 300000)]
        public async Task Architecture_GetDescription_Returns_Valid_String()
        {
            // Arrange
            var arch = new Architecture<double>();
            arch.AddOperation(1, 0, "conv3x3");
            arch.AddOperation(2, 1, "maxpool");

            // Act
            var description = arch.GetDescription();

            // Assert
            Assert.NotNull(description);
            Assert.Contains("Architecture with", description);
            Assert.Contains("conv3x3", description);
            Assert.Contains("maxpool", description);
        }

        [Fact(Timeout = 300000)]
        public async Task SuperNet_SetParameters_And_GetParameters_Roundtrip()
        {
            // Arrange
            var searchSpace = new SearchSpaceBase<double>();
            var supernet = new SuperNet<double>(searchSpace, numNodes: 2);
            var originalParams = supernet.GetParameters();

            // Act
            var newParams = new Vector<double>(originalParams.Length);
            for (int i = 0; i < newParams.Length; i++)
                newParams[i] = i * 0.1;

            supernet.SetParameters(newParams);
            var retrievedParams = supernet.GetParameters();

            // Assert
            Assert.Equal(newParams.Length, retrievedParams.Length);
            for (int i = 0; i < newParams.Length; i++)
            {
                Assert.Equal(newParams[i], retrievedParams[i], precision: 6);
            }
        }

        [Fact(Timeout = 300000)]
        public async Task SuperNet_WithParameters_Creates_New_Instance()
        {
            // Arrange
            var searchSpace = new SearchSpaceBase<double>();
            var supernet = new SuperNet<double>(searchSpace, numNodes: 2);
            var newParams = new Vector<double>(supernet.GetParameters().Length);

            // Act
            var newSupernet = supernet.WithParameters(newParams);

            // Assert
            Assert.NotNull(newSupernet);
            Assert.NotSame(supernet, newSupernet);
        }

        [Fact(Timeout = 300000)]
        public async Task SuperNet_Clone_Creates_Independent_Copy()
        {
            // Arrange
            var searchSpace = new SearchSpaceBase<double>();
            var supernet = new SuperNet<double>(searchSpace, numNodes: 2);

            // Act
            var clone = supernet.Clone();
            var cloneParams = ((IParameterizable<double, Tensor<double>, Tensor<double>>)clone).GetParameters();
            var originalParams = supernet.GetParameters();

            // Modify clone
            cloneParams[0] = 999.0;
            ((SuperNet<double>)clone).SetParameters(cloneParams);

            // Assert
            Assert.NotEqual(originalParams[0], ((IParameterizable<double, Tensor<double>, Tensor<double>>)clone).GetParameters()[0]);
        }

        [Fact(Timeout = 300000)]
        public async Task SuperNet_SaveModel_LoadModel_Preserves_Pruned_Edge_Mask()
        {
            var searchSpace = new SearchSpaceBase<double>();
            var supernet = new SuperNet<double>(searchSpace, numNodes: 3);
            var data = new Tensor<double>(new[] { 2, 5 });
            for (int i = 0; i < 2; i++)
                for (int j = 0; j < 5; j++)
                    data[i, j] = 0.1 * (i + 1) + 0.05 * j;

            supernet.Predict(data);
            // Node 1 keeps only 0 -> 1 and node 2 keeps only 1 -> 2; every other incoming edge is pruned.
            supernet.KeepOnlyEdges(new[] { (1, 0), (2, 1) });
            var expected = supernet.Predict(data);

            // SaveModel only writes inside the current directory, so the temp file lives there.
            string path = System.IO.Path.Combine(Environment.CurrentDirectory, $"supernet-mask-{Guid.NewGuid():N}.bin");
            try
            {
                supernet.SaveModel(path);
                var restored = new SuperNet<double>(new SearchSpaceBase<double>(), numNodes: 3);
                restored.LoadModel(path);

                for (int node = 0; node < 3; node++)
                    for (int from = 0; from <= node; from++)
                        Assert.Equal(supernet.IsEdgeKept(node, from), restored.IsEdgeKept(node, from));
                Assert.False(restored.IsEdgeKept(1, 1));
                Assert.False(restored.IsEdgeKept(2, 0));

                var actual = restored.Predict(data);
                Assert.Equal(expected.Length, actual.Length);
                for (int i = 0; i < expected.Length; i++)
                    Assert.Equal(expected.GetFlat(i), actual.GetFlat(i));
            }
            finally
            {
                if (System.IO.File.Exists(path)) System.IO.File.Delete(path);
            }
        }

        [Fact]
        public void NasSampling_SoftmaxRowsWithTemperature_SubnormalTemperature_KeepsZeroRowUniform()
        {
            // 1 / 1e-310 overflows to infinity; scaling a zero logit by it gave 0 * inf = NaN instead of 0 / 1e-310 = 0.
            var logits = new Matrix<double>(new double[,] { { 0.0, 0.0, 0.0, 0.0 } });
            var result = AiDotNet.AutoML.NAS.NasSamplingHelper.SoftmaxRowsWithTemperature(
                logits, 1e-310, new AiDotNet.Tensors.NumericOperations.DoubleOperations());
            for (int c = 0; c < 4; c++)
            {
                Assert.Equal(0.25, result[0, c], 12);
            }
        }

        [Fact]
        public void NasSampling_GumbelSoftmax_HardFloat_TieAfterFloatPerturbation_SelectsFirstIndex()
        {
            // u = e^-1 gives Gumbel noise 0; u = exp(-exp(-0.5)) gives noise 0.5. 16777216f + 0.5f rounds back to
            // 16777216f, so both perturbed float logits (and probabilities) tie and the fallback picks index 0.
            // Comparing the perturbations in double picked index 1.
            var logits = new Vector<float>(new[] { 16777216f, 16777216f });
            var random = new FixedUniformRandom(ToStreamDraw(Math.Exp(-1.0)), ToStreamDraw(Math.Exp(-Math.Exp(-0.5))));
            var oneHot = AiDotNet.AutoML.NAS.NasSamplingHelper.GumbelSoftmax(
                logits, 1f, new AiDotNet.Tensors.NumericOperations.FloatOperations(), random, hard: true);

            Assert.Equal(1f, oneHot[0]);
            Assert.Equal(0f, oneHot[1]);
        }

        // Inverts u = NextDouble() * (1 - 2e-10) + 1e-10 so the helper sees exactly the requested u.
        private static double ToStreamDraw(double u) => (u - 1e-10) / (1.0 - 2e-10);

        private sealed class FixedUniformRandom : Random
        {
            private readonly double[] _draws;
            private int _next;

            public FixedUniformRandom(params double[] draws) => _draws = draws;

            public override double NextDouble() => _draws[_next++];

            protected override double Sample() => NextDouble();
        }

        private static Tensor<double> SuperNetRandom(int rows, int cols, int seed)
        {
            var random = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(seed);
            var tensor = new Tensor<double>(new[] { rows, cols });
            for (int i = 0; i < tensor.Length; i++)
                tensor.SetFlat(i, random.NextDouble() * 2 - 1);
            return tensor;
        }

        [Fact]
        public void SuperNet_LoadModel_ReadsAFileWrittenByTheLegacyHandWrittenSaveModel()
        {
            // The earlier SaveModel wrote numNodes, numOperations, input/output size, the architecture matrices and
            // the weight table as doubles. Such a file must still load, weights included, not be rejected for lacking
            // the model-state magic.
            var source = new SuperNet<double>(new MobileNetSearchSpace<double>(), numNodes: 2);
            var input = SuperNetRandom(4, 6, 1);
            source.Predict(input);
            var alphas = source.GetArchitectureParameters();
            for (int m = 0; m < alphas.Count; m++)
                for (int i = 0; i < alphas[m].Rows; i++)
                    for (int j = 0; j < alphas[m].Columns; j++)
                        alphas[m][i, j] = 0.1 * (m + 1) + 0.01 * i - 0.02 * j;
            var weights = (System.Collections.Generic.Dictionary<string, Vector<double>>)typeof(SuperNet<double>)
                .GetField("_weights", System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)!
                .GetValue(source)!;
            int numOperations = alphas[0].Columns;
            var expected = source.Predict(input);

            string path = System.IO.Path.Combine(Environment.CurrentDirectory, $"supernet_legacy_{Guid.NewGuid():N}.bin");
            try
            {
                using (var writer = new System.IO.BinaryWriter(System.IO.File.Create(path)))
                {
                    writer.Write(alphas.Count);
                    writer.Write(numOperations);
                    writer.Write(6);
                    writer.Write(6);
                    writer.Write(alphas.Count);
                    foreach (var alpha in alphas)
                    {
                        writer.Write(alpha.Rows);
                        writer.Write(alpha.Columns);
                        for (int i = 0; i < alpha.Rows; i++)
                            for (int j = 0; j < alpha.Columns; j++)
                                writer.Write(alpha[i, j]);
                    }

                    writer.Write(weights.Count);
                    foreach (var pair in weights)
                    {
                        writer.Write(pair.Key);
                        writer.Write(pair.Value.Length);
                        for (int i = 0; i < pair.Value.Length; i++) writer.Write(pair.Value[i]);
                    }
                }

                var loaded = new SuperNet<double>(new MobileNetSearchSpace<double>(), numNodes: 2);
                loaded.LoadModel(path);

                var loadedAlphas = loaded.GetArchitectureParameters();
                for (int m = 0; m < alphas.Count; m++)
                    for (int i = 0; i < alphas[m].Rows; i++)
                        for (int j = 0; j < alphas[m].Columns; j++)
                            Assert.Equal(alphas[m][i, j], loadedAlphas[m][i, j]);
                var actual = loaded.Predict(input);
                for (int i = 0; i < expected.Length; i++)
                    Assert.Equal(expected.GetFlat(i), actual.GetFlat(i), 12);

                // A legacy file of a different cell is still rejected.
                var wrongCell = new SuperNet<double>(new MobileNetSearchSpace<double>(), numNodes: 3);
                Assert.Throws<InvalidOperationException>(() => wrongCell.LoadModel(path));
            }
            finally
            {
                if (System.IO.File.Exists(path)) System.IO.File.Delete(path);
            }
        }

        [Fact]
        public void SuperNet_Deserialize_RejectsStateOfACellWithFewerNodes()
        {
            // With only the weight-free identity operation the two cells have the same parameter layout, so only the
            // architecture matrices tell them apart; loading one node into two used to succeed and the next
            // prediction indexed a missing matrix.
            SearchSpaceBase<double> Space() => new() { Operations = new System.Collections.Generic.List<string> { "identity" } };
            var oneNode = new SuperNet<double>(Space(), numNodes: 1);
            var twoNodes = new SuperNet<double>(Space(), numNodes: 2);
            byte[] payload = oneNode.Serialize();

            Assert.ThrowsAny<System.IO.InvalidDataException>(() => twoNodes.Deserialize(payload));
            Assert.Equal(2, twoNodes.GetArchitectureParameters().Count);
        }
    }
}
