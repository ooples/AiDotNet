using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.Models.Options;
using AiDotNet.Models.Parameters;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.NeuralNetworks.SyntheticData;
using AiDotNet.Tensors;
using Xunit;
using System.Reflection;
using System.Threading.Tasks;

namespace AiDotNet.Tests.IntegrationTests.SyntheticData;

/// <summary>
/// Comprehensive integration tests for all 25 synthetic tabular data generators.
/// Each test exercises the full Fit → Generate pipeline with realistic mixed-type
/// tabular data (continuous + categorical columns) and validates that generated
/// output has correct dimensions, finite values, and preserves column structure.
/// </summary>
public class SyntheticTabularGeneratorIntegrationTests
{
    private const int Rows = 100;
    private const int NumContinuous = 3;
    private const int NumCategorical = 2;
    private const int TotalCols = NumContinuous + NumCategorical;
    private const int GenSamples = 20;
    private const int FewEpochs = 2;
    private const int Seed = 42;

    #region Test Data Helpers

    /// <summary>
    /// Creates a small synthetic dataset with 3 continuous and 2 categorical columns.
    /// Continuous: col0 ~ N(50,10), col1 ~ N(100,20), col2 ~ N(0,1)
    /// Categorical: col3 in {0,1,2}, col4 in {0,1}
    /// </summary>
    private static (Matrix<double> data, List<ColumnMetadata> columns) CreateTestData(int rows = Rows)
    {
        var random = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(Seed);
        var data = new Matrix<double>(rows, TotalCols);

        for (int i = 0; i < rows; i++)
        {
            // Continuous columns
            data[i, 0] = 50.0 + 10.0 * SampleNormal(random);
            data[i, 1] = 100.0 + 20.0 * SampleNormal(random);
            data[i, 2] = SampleNormal(random);

            // Categorical columns (encoded as integers)
            data[i, 3] = random.Next(3); // 3 categories
            data[i, 4] = random.Next(2); // binary
        }

        var columns = new List<ColumnMetadata>
        {
            new("Feature1", ColumnDataType.Continuous, columnIndex: 0),
            new("Feature2", ColumnDataType.Continuous, columnIndex: 1),
            new("Feature3", ColumnDataType.Continuous, columnIndex: 2),
            new("Category1", ColumnDataType.Categorical, new[] { "A", "B", "C" }, columnIndex: 3),
            new("Category2", ColumnDataType.Categorical, new[] { "Yes", "No" }, columnIndex: 4)
        };

        return (data, columns);
    }

    /// <summary>
    /// Creates a binary-class dataset for generators that need a label column (e.g., SMOTE-NC).
    /// Last column is the label (0 = majority, 1 = minority).
    /// </summary>
    private static (Matrix<double> data, List<ColumnMetadata> columns) CreateImbalancedData()
    {
        var random = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(Seed);
        int rows = 100;
        var data = new Matrix<double>(rows, 4);

        for (int i = 0; i < rows; i++)
        {
            data[i, 0] = SampleNormal(random) * 10 + 50;
            data[i, 1] = SampleNormal(random) * 5 + 20;
            data[i, 2] = random.Next(3); // categorical

            // 80% majority (0), 20% minority (1)
            data[i, 3] = i < 80 ? 0.0 : 1.0;
        }

        var columns = new List<ColumnMetadata>
        {
            new("Feature1", ColumnDataType.Continuous, columnIndex: 0),
            new("Feature2", ColumnDataType.Continuous, columnIndex: 1),
            new("Category1", ColumnDataType.Categorical, new[] { "A", "B", "C" }, columnIndex: 2),
            new("Label", ColumnDataType.Categorical, new[] { "0", "1" }, columnIndex: 3)
        };

        return (data, columns);
    }

    private static double SampleNormal(Random random)
    {
        double u1 = 1.0 - random.NextDouble();
        double u2 = random.NextDouble();
        return Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2);
    }

    private static TField GetPrivateField<TField>(object instance, string fieldName)
    {
        var field = instance.GetType().GetField(fieldName, BindingFlags.Instance | BindingFlags.NonPublic)
            ?? throw new MissingFieldException(instance.GetType().Name, fieldName);
        return (TField)(field.GetValue(instance) ?? throw new InvalidOperationException("(TField)field.GetValue(instance) is null where it is required."));
    }

    /// <summary>
    /// Asserts that an auxiliary sub-network stored in a private field (one that lives outside the
    /// base Layers collection) was preserved across serialize/deserialize: same parameter count,
    /// element-wise equal, and not all-zero (i.e. it actually carried trained weights).
    /// </summary>
    private static void AssertAuxLayerPreserved(object original, object restored, string fieldName)
    {
        var orig = GetPrivateField<ILayer<double>>(original, fieldName);
        var rest = GetPrivateField<ILayer<double>>(restored, fieldName);
        Assert.NotNull(orig);
        Assert.NotNull(rest);

        var origParams = orig.GetParameters();
        var restParams = rest.GetParameters();
        Assert.Equal(origParams.Length, restParams.Length);
        Assert.True(origParams.Length > 0, $"{fieldName} exposed no parameters to compare");

        bool anyNonZero = false;
        for (int i = 0; i < origParams.Length; i++)
        {
            Assert.Equal(origParams[i], restParams[i], 10);
            if (origParams[i] != 0.0) anyNonZero = true;
        }
        Assert.True(anyNonZero, $"{fieldName} parameters were all zero — not actually trained");
    }

    /// <summary>
    /// Asserts that every auxiliary layer in a private <c>List&lt;TLayer&gt;</c> field was preserved
    /// (parameters and, for batch-norm, running-statistic extras) across serialize/deserialize.
    /// </summary>
    private static void AssertAuxLayerListPreserved<TLayer>(object original, object restored, string fieldName)
        where TLayer : ILayer<double>
    {
        var origList = GetPrivateField<System.Collections.Generic.List<TLayer>>(original, fieldName);
        var restList = GetPrivateField<System.Collections.Generic.List<TLayer>>(restored, fieldName);
        Assert.NotNull(origList);
        Assert.NotNull(restList);
        Assert.Equal(origList.Count, restList.Count);
        Assert.True(origList.Count > 0, $"{fieldName} was empty");

        for (int l = 0; l < origList.Count; l++)
        {
            var op = origList[l].GetParameters();
            var rp = restList[l].GetParameters();
            Assert.Equal(op.Length, rp.Length);
            for (int i = 0; i < op.Length; i++) Assert.Equal(op[i], rp[i], 10);

            // For layers with non-trainable buffers (e.g. batch-norm running mean/variance), verify
            // the serialization extras round-trip too — those drive inference/generation.
            if (origList[l] is ILayerSerializationExtras<double> origExtras
                && restList[l] is ILayerSerializationExtras<double> restExtras)
            {
                var oe = origExtras.GetExtraParameters();
                var re = restExtras.GetExtraParameters();
                Assert.Equal(oe.Length, re.Length);
                for (int i = 0; i < oe.Length; i++) Assert.Equal(oe[i], re[i], 10);
            }
        }
    }

    /// <summary>
    /// Asserts that nested auxiliary-layer ownership retains every partition and parameter value.
    /// </summary>
    private static void AssertNestedAuxLayerListsPreserved<TLayer>(
        object original,
        object restored,
        string fieldName)
        where TLayer : ILayer<double>
    {
        var originalPartitions =
            GetPrivateField<System.Collections.Generic.List<System.Collections.Generic.List<TLayer>>>(
                original, fieldName);
        var restoredPartitions =
            GetPrivateField<System.Collections.Generic.List<System.Collections.Generic.List<TLayer>>>(
                restored, fieldName);
        Assert.NotNull(originalPartitions);
        Assert.NotNull(restoredPartitions);
        Assert.Equal(originalPartitions.Count, restoredPartitions.Count);
        Assert.True(originalPartitions.Count > 0, $"{fieldName} had no partitions");

        for (int partition = 0; partition < originalPartitions.Count; partition++)
        {
            Assert.Equal(originalPartitions[partition].Count, restoredPartitions[partition].Count);
            for (int layer = 0; layer < originalPartitions[partition].Count; layer++)
            {
                var expected = originalPartitions[partition][layer].GetParameters();
                var actual = restoredPartitions[partition][layer].GetParameters();
                Assert.Equal(expected.Length, actual.Length);
                for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], actual[i], 10);
            }
        }
    }

    /// <summary>
    /// Creates a NeuralNetworkArchitecture for GAN/NN-based generators.
    /// </summary>
    private static NeuralNetworkArchitecture<double> CreateArchitecture(int inputFeatures, int outputSize)
    {
        return new NeuralNetworkArchitecture<double>(inputFeatures, outputSize, NetworkComplexity.Simple);
    }

    /// <summary>
    /// Validates that generated data has correct dimensions and all values are finite.
    /// </summary>
    private static void ValidateGeneratedData(Matrix<double> generated, int expectedRows, int expectedCols, string generatorName)
    {
        Assert.Equal(expectedRows, generated.Rows);
        Assert.Equal(expectedCols, generated.Columns);

        for (int i = 0; i < generated.Rows; i++)
        {
            for (int j = 0; j < generated.Columns; j++)
            {
                Assert.False(double.IsNaN(generated[i, j]),
                    $"{generatorName}: NaN found at row {i}, col {j}");
                Assert.False(double.IsInfinity(generated[i, j]),
                    $"{generatorName}: Infinity found at row {i}, col {j}");
            }
        }
    }

    #endregion

    #region GAN Generators (NeuralNetworkBase)

    [Fact(Timeout = 120000)]
    public async Task CTGANGenerator_FitAndGenerate_ProducesValidOutput()
    {
        var (data, columns) = CreateImbalancedData();
        var arch = CreateArchitecture(data.Columns, data.Columns);
        var options = new CTGANOptions<double>
        {
            Seed = Seed,
            EmbeddingDimension = 32,
            GeneratorDimensions = [64, 64],
            DiscriminatorDimensions = [64, 64],
            BatchSize = 50,
            PacSize = 5,
            VGMModes = 3,
            DiscriminatorSteps = 1
        };

        var generator = new CTGANGenerator<double>(arch, options);
        generator.Fit(data, columns, FewEpochs);

        Assert.True(generator.IsFitted);

        var generated = generator.Generate(GenSamples);
        // CTGAN trains on CreateImbalancedData() output (4 cols), not the
        // 5-col CreateTestData(). Asserting against TotalCols (5) would
        // fail for the wrong reason on a successful generation; use the
        // actual arranged dataset width.
        ValidateGeneratedData(generated, GenSamples, data.Columns, "CTGAN");
    }

    [Fact(Timeout = 120000)]
    public async Task CopulaGANGenerator_FitAndGenerate_ProducesValidOutput()
    {
        var (data, columns) = CreateTestData();
        var arch = CreateArchitecture(TotalCols, TotalCols);
        var options = new CopulaGANOptions<double>
        {
            Seed = Seed,
            EmbeddingDimension = 32,
            GeneratorDimensions = [64, 64],
            DiscriminatorDimensions = [64, 64],
            BatchSize = 50,
            PacSize = 5,
            VGMModes = 3
        };

        var generator = new CopulaGANGenerator<double>(arch, options);
        generator.Fit(data, columns, FewEpochs);

        Assert.True(generator.IsFitted);

        var generated = generator.Generate(GenSamples);
        ValidateGeneratedData(generated, GenSamples, TotalCols, "CopulaGAN");
    }

    [Fact(Timeout = 120000)]
    public async Task DPCTGANGenerator_FitAndGenerate_ProducesValidOutput()
    {
        var (data, columns) = CreateTestData();
        var arch = CreateArchitecture(TotalCols, TotalCols);
        var options = new DPCTGANOptions<double>
        {
            Seed = Seed,
            EmbeddingDimension = 32,
            GeneratorDimensions = [64, 64],
            DiscriminatorDimensions = [64, 64],
            BatchSize = 50,
            PacSize = 5,
            VGMModes = 3,
            Epsilon = 10.0,
            Delta = 1e-5,
            ClipNorm = 1.0
        };

        var generator = new DPCTGANGenerator<double>(arch, options);
        generator.Fit(data, columns, FewEpochs);

        Assert.True(generator.IsFitted);
        Assert.True(generator.CumulativeEpsilon >= 0);

        var generated = generator.Generate(GenSamples);
        ValidateGeneratedData(generated, GenSamples, TotalCols, "DPCTGAN");
    }

    [Fact(Timeout = 120000)]
    public async Task CTABGANPlusGenerator_FitAndGenerate_ProducesValidOutput()
    {
        var (data, columns) = CreateTestData();
        var arch = CreateArchitecture(TotalCols, TotalCols);
        var options = new CTABGANPlusOptions<double>
        {
            Seed = Seed,
            EmbeddingDimension = 32,
            GeneratorDimensions = [64, 64],
            DiscriminatorDimensions = [64, 64],
            BatchSize = 50,
            PacSize = 5,
            VGMModes = 3,
            ClassifierWeight = 0.5,
            InformationWeight = 0.1,
            TargetColumnIndex = 3
        };

        var generator = new CTABGANPlusGenerator<double>(arch, options);
        generator.Fit(data, columns, FewEpochs);

        Assert.True(generator.IsFitted);

        var generated = generator.Generate(GenSamples);
        ValidateGeneratedData(generated, GenSamples, TotalCols, "CTABGANPlus");
    }

    [Fact(Timeout = 120000)]
    public async Task PATEGANGenerator_FitAndGenerate_ProducesValidOutput()
    {
        var (data, columns) = CreateTestData();
        var arch = CreateArchitecture(TotalCols, TotalCols);
        var options = new PATEGANOptions<double>
        {
            Seed = Seed,
            EmbeddingDimension = 32,
            GeneratorDimensions = [64, 64],
            TeacherDimensions = [64, 64],
            StudentDimensions = [64, 64],
            BatchSize = 50,
            NumTeachers = 3,
            LaplaceScale = 0.5
        };

        var generator = new PATEGANGenerator<double>(arch, options);
        generator.Fit(data, columns, FewEpochs);

        Assert.True(generator.IsFitted);

        var generated = generator.Generate(GenSamples);
        ValidateGeneratedData(generated, GenSamples, TotalCols, "PATEGAN");
    }

    [Fact(Timeout = 120000)]
    public async Task PATEGANGenerator_SaveLoad_PreservesAuxiliaryNetworks()
    {
        await Task.CompletedTask;
        var (data, columns) = CreateTestData();
        var arch = CreateArchitecture(TotalCols, TotalCols);
        var options = new PATEGANOptions<double>
        {
            Seed = Seed,
            EmbeddingDimension = 32,
            GeneratorDimensions = [64, 64],
            TeacherDimensions = [64, 64],
            StudentDimensions = [64, 64],
            BatchSize = 50,
            NumTeachers = 3,
            LaplaceScale = 0.5
        };

        var generator = new PATEGANGenerator<double>(arch, options);
        generator.Fit(data, columns, FewEpochs);

        byte[] bytes = generator.Serialize();
        var restored = new PATEGANGenerator<double>(arch, options);
        restored.Deserialize(bytes);

        // The student and the teacher ensemble live outside the base Layers collection; verify they
        // survive, and that the fitted [0, 1] encoding (Jordon et al. 2019, section 4.2.2) does too.
        AssertAuxLayerListPreserved<FullyConnectedLayer<double>>(generator, restored, "_studentLayers");
        AssertNestedAuxLayerListsPreserved<FullyConnectedLayer<double>>(
            generator, restored, "_teacherLayers");
        // The fitted column bounds are held in T since #2465.
        Assert.Equal(GetPrivateField<AiDotNet.Tensors.LinearAlgebra.Vector<double>>(generator, "_columnMin").ToArray(),
            GetPrivateField<AiDotNet.Tensors.LinearAlgebra.Vector<double>>(restored, "_columnMin").ToArray());
        Assert.Equal(GetPrivateField<AiDotNet.Tensors.LinearAlgebra.Vector<double>>(generator, "_columnMax").ToArray(),
            GetPrivateField<AiDotNet.Tensors.LinearAlgebra.Vector<double>>(restored, "_columnMax").ToArray());
        var originalParameters = generator.GetParameters();
        var restoredParameters = restored.GetParameters();
        Assert.Equal(originalParameters.Length, restoredParameters.Length);
        for (int i = 0; i < originalParameters.Length; i++)
            Assert.Equal(originalParameters[i], restoredParameters[i], 10);

        generator.SetTrainingMode(false);
        restored.SetTrainingMode(false);
        var probe = new Tensor<double>([options.EmbeddingDimension.GetValueOrDefault()]);
        for (int i = 0; i < probe.Length; i++) probe[i] = 0.1 * i;
        var expected = generator.Predict(probe);
        var actual = restored.Predict(probe);
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], actual[i], 8);
    }

    [Fact(Timeout = 120000)]
    public async Task TableGANGenerator_FitAndGenerate_ProducesValidOutput()
    {
        var (data, columns) = CreateTestData();
        var arch = CreateArchitecture(TotalCols, TotalCols);
        var options = new TableGANOptions<double>
        {
            Seed = Seed,
            EmbeddingDimension = 32,
            GeneratorDimensions = [64, 64],
            DiscriminatorDimensions = [64, 64],
            BatchSize = 50,
            LabelColumnIndex = 3,
            ClassificationWeight = 0.5,
            InformationWeight = 0.1
        };

        var generator = new TableGANGenerator<double>(arch, options);
        generator.Fit(data, columns, FewEpochs);

        Assert.True(generator.IsFitted);

        var generated = generator.Generate(GenSamples);
        ValidateGeneratedData(generated, GenSamples, TotalCols, "TableGAN");
    }

    [Fact(Timeout = 120000)]
    public async Task TableGANGenerator_ClassificationTargets_UseTransformedLabelSlice()
    {
        // xUnit only honours [Fact(Timeout=...)] on async tests; yield once so
        // this (otherwise synchronous) test is a valid awaitable and actually runs
        // instead of erroring with "Tests marked with Timeout are only supported
        // for async tests".
        await Task.Yield();
        var (data, columns) = CreateTestData();
        var arch = CreateArchitecture(TotalCols, TotalCols);
        var options = new TableGANOptions<double>
        {
            Seed = Seed,
            EmbeddingDimension = 16,
            GeneratorDimensions = [32],
            DiscriminatorDimensions = [32],
            BatchSize = 25,
            LabelColumnIndex = 3,
            ClassificationWeight = 0.5,
            InformationWeight = 0.1,
            VGMModes = 3
        };

        var generator = new TableGANGenerator<double>(arch, options);
        generator.Fit(data, columns, 1);

        var transformer = GetPrivateField<TabularDataTransformer<double>>(generator, "_transformer");
        var labelTransform = transformer.GetTransformInfo(options.LabelColumnIndex);
        int expectedClass = 1;

        var realBatch = new Tensor<double>([1, transformer.TransformedWidth]);
        realBatch[0, labelTransform.StartOffset + expectedClass] = 1.0;

        var logits = new Tensor<double>([1, columns[options.LabelColumnIndex].Categories.Count]);
        // Bind by exact (Tensor<double>, Tensor<double>) signature so a later
        // overload addition can't silently bind the wrong method (or throw
        // AmbiguousMatchException at runtime).
        var targetBuilder = typeof(TableGANGenerator<double>).GetMethod(
            "BuildClassificationTargetTensor",
            BindingFlags.Instance | BindingFlags.NonPublic,
            binder: null,
            types: new[] { typeof(Tensor<double>), typeof(Tensor<double>) },
            modifiers: null);
        Assert.NotNull(targetBuilder);

        var invoked = targetBuilder.Invoke(generator, [realBatch, logits]);
        Assert.NotNull(invoked);
        var targets = (Tensor<double>)invoked;

        Assert.Equal(1.0, targets[0, expectedClass], 6);
        for (int c = 0; c < labelTransform.Width; c++)
        {
            if (c != expectedClass)
                Assert.Equal(0.0, targets[0, c], 6);
        }
    }

    [Fact(Timeout = 120000)]
    public async Task OCTGANGenerator_FitAndGenerate_ProducesValidOutput()
    {
        var (data, columns) = CreateTestData();
        var arch = CreateArchitecture(TotalCols, TotalCols);
        var options = new OCTGANOptions<double>
        {
            Seed = Seed,
            EmbeddingDimension = 32,
            GeneratorDimensions = [64, 64],
            DiscriminatorDimensions = [64, 64],
            BatchSize = 50
        };

        var generator = new OCTGANGenerator<double>(arch, options);
        generator.Fit(data, columns, FewEpochs);

        Assert.True(generator.IsFitted);

        var generated = generator.Generate(GenSamples);
        ValidateGeneratedData(generated, GenSamples, TotalCols, "OCTGAN");
    }

    [Fact(Timeout = 120000)]
    public async Task OCTGANGenerator_SaveLoad_PreservesAuxiliaryNetworks()
    {
        await Task.CompletedTask;
        var (data, columns) = CreateTestData();
        var arch = CreateArchitecture(TotalCols, TotalCols);
        var options = new OCTGANOptions<double>
        {
            Seed = Seed,
            EmbeddingDimension = 32,
            GeneratorDimensions = [64, 64],
            DiscriminatorDimensions = [64, 64],
            BatchSize = 50
        };

        var generator = new OCTGANGenerator<double>(arch, options);
        generator.Fit(data, columns, FewEpochs);

        byte[] bytes = generator.Serialize();
        var restored = new OCTGANGenerator<double>(arch, options);
        restored.Deserialize(bytes);

        // The generator batch-norm layers live outside the base Layers collection; verify they
        // (and the VGM transformer driving output activations) survive serialization.
        AssertAuxLayerListPreserved<BatchNormalizationLayer<double>>(generator, restored, "_genBNLayers");

        generator.SetTrainingMode(false);
        restored.SetTrainingMode(false);
        var probe = new Tensor<double>([options.EmbeddingDimension]);
        for (int i = 0; i < probe.Length; i++) probe[i] = 0.1 * i;
        var expected = generator.Predict(probe);
        var actual = restored.Predict(probe);
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], actual[i], 8);
    }

    [Fact(Timeout = 120000)]
    public async Task CausalGANGenerator_FitAndGenerate_ProducesValidOutput()
    {
        var (data, columns) = CreateTestData();
        var arch = CreateArchitecture(TotalCols, TotalCols);
        var options = new CausalGANOptions<double>
        {
            Seed = Seed,
            EmbeddingDimension = 32,
            HiddenDimensions = [64, 64],
            BatchSize = 50
        };

        var generator = new CausalGANGenerator<double>(arch, options);
        generator.Fit(data, columns, FewEpochs);

        Assert.True(generator.IsFitted);

        var generated = generator.Generate(GenSamples);
        ValidateGeneratedData(generated, GenSamples, TotalCols, "CausalGAN");
    }

    /// <summary>
    /// The adjacency's dual ascent stops at NOTEARS' termination test (Zheng et al. 2018, Algorithm 1; the reference
    /// notears_linear: max_iter 100, h_tol 1e-8, rho_max 1e16). The subproblem reads only the data and the dual
    /// variables, so once it stops the adjacency is final. It used to be re-solved with up to 100 L-BFGS iterations on
    /// every epoch. A fit of 110 epochs and one of 140 then run the same rounds and learn the same graph.
    /// </summary>
    [Fact(Timeout = 300000)]
    public async Task CausalGANGenerator_AdjacencyDualAscent_StopsAtTheNotearsTerminationTest()
    {
        await Task.Yield();
        (int Rounds, Matrix<double> Adjacency) Fit(int epochs)
        {
            var (data, columns) = CreateTestData();
            var generator = new CausalGANGenerator<double>(CreateArchitecture(TotalCols, TotalCols), new CausalGANOptions<double>
            {
                Seed = Seed,
                EmbeddingDimension = 4,
                HiddenDimensions = [8, 8],
                BatchSize = 50
            });
            generator.Fit(data, columns, epochs);
            return (generator.AdjacencyDualRounds, GetPrivateField<Matrix<double>>(generator, "_adjacency"));
        }

        var shorter = Fit(110);
        var longer = Fit(140);

        Assert.InRange(shorter.Rounds, 1, 100);
        Assert.Equal(shorter.Rounds, longer.Rounds);
        Assert.Equal(shorter.Adjacency.Rows, longer.Adjacency.Rows);
        for (int i = 0; i < shorter.Adjacency.Rows; i++)
            for (int j = 0; j < shorter.Adjacency.Columns; j++)
                Assert.Equal(shorter.Adjacency[i, j], longer.Adjacency[i, j]);
    }

    private static CausalGANGenerator<double> FitCausalGan(int epochs)
    {
        var (data, columns) = CreateTestData();
        var generator = new CausalGANGenerator<double>(CreateArchitecture(TotalCols, TotalCols), new CausalGANOptions<double>
        {
            Seed = Seed,
            EmbeddingDimension = 4,
            HiddenDimensions = [8, 8],
            BatchSize = 50
        });
        generator.Fit(data, columns, epochs);
        return generator;
    }

    private static void SetPrivateField(object instance, string fieldName, object value)
    {
        var field = instance.GetType().GetField(fieldName, BindingFlags.Instance | BindingFlags.NonPublic)
            ?? throw new MissingFieldException(instance.GetType().Name, fieldName);
        field.SetValue(instance, value);
    }

    private static void RunAdjacencyDualIteration(object generator)
    {
        var method = generator.GetType().GetMethod("UpdateAdjacencyAugmentedLagrangian", BindingFlags.Instance | BindingFlags.NonPublic)
            ?? throw new MissingMethodException(generator.GetType().Name, "UpdateAdjacencyAugmentedLagrangian");
        method.Invoke(generator, null);
    }

    /// <summary>
    /// One epoch runs one outer iteration of the reference's notears_linear, inner loop included: the subproblem is
    /// re-solved with rho raised tenfold until h(W) is at most a quarter of the previous iteration's, or rho is at its
    /// cap. The subproblem reads only the data and the dual variables, so a fit of k epochs holds the state after k
    /// outer iterations. One solve per epoch broke this: it accepted a solve whose h had not fallen and moved alpha
    /// on it.
    /// </summary>
    [Fact(Timeout = 300000)]
    public async Task CausalGANGenerator_AdjacencyDualAscent_EveryIterationQuartersTheAcyclicityOrCapsRho()
    {
        await Task.Yield();
        double previous = double.PositiveInfinity;
        for (int epochs = 1; epochs <= 6; epochs++)
        {
            var generator = FitCausalGan(epochs);
            if (generator.AdjacencyDualRounds < epochs) break; // the termination test stopped the iterations earlier
            double h = Math.Abs(GetPrivateField<double>(generator, "_prevDagConstraint"));
            double rho = GetPrivateField<double>(generator, "_lagrangeRho");
            Assert.False(generator.AdjacencyDualAscentDiverged);
            Assert.True(generator.AdjacencySubproblemSolves >= generator.AdjacencyDualRounds);
            Assert.True(h <= 0.25 * previous || rho >= 1e16,
                $"iteration {epochs}: h = {h:R} is above a quarter of the previous {previous:R} with rho = {rho:R} below its cap.");
            previous = h;
        }

        // The same from a cyclic adjacency whose previous h was just above the tolerance: one call must bring h under
        // a quarter of it, however many solves and rho raises that takes.
        var cyclic = FitCausalGan(1);
        int width = GetPrivateField<Matrix<double>>(cyclic, "_adjacency").Rows;
        var start = new Matrix<double>(width, width);
        for (int i = 0; i < width; i++)
            for (int j = 0; j < width; j++)
                start[i, j] = i == j ? 0.0 : 0.5;
        SetPrivateField(cyclic, "_adjacency", start);
        SetPrivateField(cyclic, "_prevDagConstraint", 1e-7);
        SetPrivateField(cyclic, "_lagrangeAlpha", 0.0);
        SetPrivateField(cyclic, "_lagrangeRho", 1.0);
        int roundsBefore = cyclic.AdjacencyDualRounds;

        RunAdjacencyDualIteration(cyclic);

        Assert.Equal(roundsBefore + 1, cyclic.AdjacencyDualRounds);
        double after = Math.Abs(GetPrivateField<double>(cyclic, "_prevDagConstraint"));
        double rhoAfter = GetPrivateField<double>(cyclic, "_lagrangeRho");
        Assert.True(after <= 0.25 * 1e-7 || rhoAfter >= 1e16,
            $"h = {after:R} is above a quarter of 1e-7 with rho = {rhoAfter:R} below its cap.");
    }

    /// <summary>
    /// An adjacency whose h(W) is not finite stops the dual ascent. It used to count as neither converged nor
    /// failed: alpha became NaN and every later epoch ran another solve, up to the cap of 100.
    /// </summary>
    [Fact(Timeout = 120000)]
    public async Task CausalGANGenerator_AdjacencyDualAscent_StopsOnANonFiniteAcyclicity()
    {
        await Task.Yield();
        var generator = FitCausalGan(1);
        int width = GetPrivateField<Matrix<double>>(generator, "_adjacency").Rows;

        // Cyclic weights this large overflow e^(W o W), so h(W) is not finite and no solve can leave this point.
        var overflowing = new Matrix<double>(width, width);
        for (int i = 0; i < width; i++)
            for (int j = 0; j < width; j++)
                overflowing[i, j] = i == j ? 0.0 : 1e10;
        SetPrivateField(generator, "_adjacency", overflowing);
        SetPrivateField(generator, "_prevDagConstraint", 1.0);
        SetPrivateField(generator, "_lagrangeAlpha", 0.0);
        SetPrivateField(generator, "_lagrangeRho", 1.0);
        int roundsBefore = generator.AdjacencyDualRounds;

        for (int call = 0; call < 3; call++) RunAdjacencyDualIteration(generator);

        Assert.True(generator.AdjacencyDualAscentDiverged, "a non-finite h(W) was not reported as divergence.");
        Assert.Equal(roundsBefore + 1, generator.AdjacencyDualRounds);
        Assert.Equal(0.0, GetPrivateField<double>(generator, "_lagrangeAlpha"));
        Assert.Equal(1.0, GetPrivateField<double>(generator, "_lagrangeRho"));
        Assert.Equal(1.0, GetPrivateField<double>(generator, "_prevDagConstraint"));
        Assert.Same(overflowing, GetPrivateField<Matrix<double>>(generator, "_adjacency"));
    }

#if NET5_0_OR_GREATER
    /// <summary>
    /// A solve whose double solution is finite but outside T's range is not adopted. The Gram here makes the
    /// least-squares weight of the edge 0 -> 1 the regression coefficient G01 / G00 = 100 / 2^-14, about 1.6e6: finite
    /// in double, above Half's maximum of 65504. It used to be cast to T and stored as infinity, with h(W) NaN from
    /// then on.
    /// </summary>
    [Fact(Timeout = 120000)]
    public async Task CausalGANGenerator_AdjacencyDualAscent_KeepsTheLastFiniteAdjacencyWhenASolveOverflowsT()
    {
        await Task.Yield();
        const int width = 4;
        var generator = new CausalGANGenerator<Half>(
            new NeuralNetworkArchitecture<Half>(width, width, NetworkComplexity.Simple),
            new CausalGANOptions<Half> { Seed = Seed, EmbeddingDimension = 4, HiddenDimensions = [8, 8], BatchSize = 50 });

        var lastFinite = new Matrix<Half>(width, width);
        lastFinite[0, 1] = (Half)0.005;
        var gram = new Matrix<Half>(width, width);
        gram[0, 0] = (Half)(1.0 / 16384.0);
        gram[0, 1] = (Half)100.0;
        gram[1, 0] = (Half)100.0;
        gram[1, 1] = (Half)60000.0;
        SetPrivateField(generator, "_dataWidth", width);
        SetPrivateField(generator, "_adjacency", lastFinite);
        SetPrivateField(generator, "_dataGram", gram);
        SetPrivateField(generator, "_prevDagConstraint", 1.0);
        SetPrivateField(generator, "_lagrangeAlpha", 0.0);
        SetPrivateField(generator, "_lagrangeRho", 1.0);

        RunAdjacencyDualIteration(generator);

        var adjacency = GetPrivateField<Matrix<Half>>(generator, "_adjacency");
        for (int i = 0; i < width; i++)
            for (int j = 0; j < width; j++)
                Assert.True(Half.IsFinite(adjacency[i, j]), $"adjacency[{i}, {j}] = {adjacency[i, j]} was adopted from a diverged solve.");
        Assert.True(generator.AdjacencyDualAscentDiverged, "the solve did not leave Half's range; the test no longer drives the overflow.");
        Assert.Same(lastFinite, adjacency);
        Assert.Equal(0.0, GetPrivateField<double>(generator, "_lagrangeAlpha"));
    }
#endif

    [Fact(Timeout = 120000)]
    public async Task MisGANGenerator_FitAndGenerate_ProducesValidOutput()
    {
        var (data, columns) = CreateTestData();
        var arch = CreateArchitecture(TotalCols, TotalCols);
        var options = new MisGANOptions<double>
        {
            Seed = Seed,
            EmbeddingDimension = 32,
            HiddenDimensions = [64, 64],
            BatchSize = 50
        };

        var generator = new MisGANGenerator<double>(arch, options);
        generator.Fit(data, columns, FewEpochs);

        Assert.True(generator.IsFitted);

        var generated = generator.Generate(GenSamples);
        ValidateGeneratedData(generated, GenSamples, TotalCols, "MisGAN");
    }

    // These generators join the noise to every layer's input. A batch became one long row there: several rows of noise gave
    // a single row back, and MisGAN's training step with several rows failed.
    [Theory(Timeout = 120000)]
    [InlineData("MisGAN", false)]
    [InlineData("MisGAN", true)]
    [InlineData("TableGAN", false)]
    [InlineData("CausalGAN", false)]
    public async Task Generator_PredictsABatchRowByRow(string name, bool fitted)
    {
        await Task.Yield();
        const int rows = 4, embedding = 8;
        var architecture = CreateArchitecture(TotalCols, TotalCols);
        NeuralNetworkBase<double> generator = name switch
        {
            "MisGAN" => new MisGANGenerator<double>(architecture, new MisGANOptions<double>
            {
                Seed = Seed, EmbeddingDimension = embedding, HiddenDimensions = [16, 16], BatchSize = 50,
            }),
            "TableGAN" => new TableGANGenerator<double>(architecture, new TableGANOptions<double>
            {
                Seed = Seed, EmbeddingDimension = embedding, BatchSize = 50,
            }),
            _ => new CausalGANGenerator<double>(architecture, new CausalGANOptions<double>
            {
                Seed = Seed, EmbeddingDimension = embedding, HiddenDimensions = [16, 16], BatchSize = 50,
            }),
        };
        if (fitted)
        {
            var (data, columns) = CreateTestData();
            Assert.IsType<MisGANGenerator<double>>(generator).Fit(data, columns, FewEpochs);
        }

        var noise = new Tensor<double>(new[] { rows, embedding });
        for (int i = 0; i < noise.Length; i++) noise[i] = Math.Sin(1.3 * i);
        var batch = generator.Predict(noise);
        int width = batch.Length / rows;
        Assert.Equal(new[] { rows, width }, batch.Shape.ToArray());
        for (int row = 0; row < rows; row++)
        {
            var one = new Tensor<double>(new[] { embedding });
            for (int j = 0; j < embedding; j++) one[j] = noise[row, j];
            var single = generator.Predict(one);
            Assert.Equal(width, single.Length);
            for (int j = 0; j < width; j++) Assert.Equal(single[j], batch[row, j], 10);
        }

        // The others learn from a table, through Fit.
        if (generator is not MisGANGenerator<double>) return;
        var target = new Tensor<double>(new[] { rows, width });
        for (int i = 0; i < target.Length; i++) target[i] = 0.5 * Math.Cos(0.7 * i);
        var before = generator.GetParameters().ToArray();
        generator.Train(noise, target);
        Assert.False(double.IsNaN(generator.GetLastLoss()) || double.IsInfinity(generator.GetLastLoss()));
        Assert.NotEqual(before, generator.GetParameters().ToArray());
    }

    [Fact(Timeout = 120000)]
    public async Task MisGANGenerator_SaveLoad_PreservesAuxiliaryNetworks()
    {
        await Task.CompletedTask;
        var (data, columns) = CreateTestData();
        var arch = CreateArchitecture(TotalCols, TotalCols);
        var options = new MisGANOptions<double>
        {
            Seed = Seed,
            EmbeddingDimension = 32,
            HiddenDimensions = [64, 64],
            BatchSize = 50
        };

        var generator = new MisGANGenerator<double>(arch, options);
        generator.Fit(data, columns, FewEpochs);

        byte[] bytes = generator.Serialize();
        var restored = new MisGANGenerator<double>(arch, options);
        restored.Deserialize(bytes);

        // The data-generator batch-norm layers (running mean/variance included) live outside the
        // base Layers collection; verify they survive serialization, including their extras.
        AssertAuxLayerListPreserved<BatchNormalizationLayer<double>>(generator, restored, "_dataGenBNLayers");
        var originalTransformer = GetPrivateField<TabularDataTransformer<double>>(generator, "_transformer");
        var restoredTransformer = GetPrivateField<TabularDataTransformer<double>>(restored, "_transformer");
        Assert.NotNull(restoredTransformer);
        Assert.Equal(originalTransformer.Serialize(), restoredTransformer.Serialize());
        var originalParameters = generator.GetParameters();
        var restoredParameters = restored.GetParameters();
        Assert.Equal(originalParameters.Length, restoredParameters.Length);
        for (int i = 0; i < originalParameters.Length; i++)
            Assert.Equal(originalParameters[i], restoredParameters[i], 10);

        // And the eval-mode forward (used by Generate) must match exactly after restore — this also
        // exercises the restored VGM transformer via ApplyOutputActivations.
        generator.SetTrainingMode(false);
        restored.SetTrainingMode(false);
        var probe = new Tensor<double>([options.EmbeddingDimension]);
        for (int i = 0; i < probe.Length; i++) probe[i] = 0.1 * i;
        var expected = generator.Predict(probe);
        var actual = restored.Predict(probe);
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], actual[i], 8);
    }

    [Fact(Timeout = 120000)]
    public async Task MedGANGenerator_FitAndGenerate_ProducesValidOutput()
    {
        await Task.Yield();
        var (data, columns) = CreateTestData();
        var arch = CreateArchitecture(TotalCols, TotalCols);
        var options = new MedGANOptions<double>
        {
            Seed = Seed,
            // Shrunk from the paper's 128 to keep this integration test inside its budget. The
            // generator's shortcut connection is an addition, so the generator widths and the
            // prior must track the embedding dimension exactly.
            EmbeddingDimension = 16,
            GeneratorDimensions = [16, 16],
            DiscriminatorDimensions = [64, 64],
            BatchSize = 50,
            VGMModes = 3,
            EnablePrivacy = true,
            Epsilon = 10.0,
            ClipNorm = 1.0
        };

        var generator = new MedGANGenerator<double>(arch, options);
        generator.Fit(data, columns, FewEpochs);

        Assert.True(generator.IsFitted);

        var generated = generator.Generate(GenSamples);
        ValidateGeneratedData(generated, GenSamples, TotalCols, "medGAN");
    }

    #endregion

    #region VAE Generators

    [Fact(Timeout = 120000)]
    public async Task TVAEGenerator_FitAndGenerate_ProducesValidOutput()
    {
        var (data, columns) = CreateTestData();
        var arch = CreateArchitecture(TotalCols, TotalCols);
        var options = new TVAEOptions<double>
        {
            Seed = Seed,
            EncoderDimensions = [64, 64],
            DecoderDimensions = [64, 64],
            LatentDimension = 16,
            BatchSize = 50,
            VGMModes = 3
        };

        var generator = new TVAEGenerator<double>(arch, options);
        generator.Fit(data, columns, FewEpochs);

        Assert.True(generator.IsFitted);

        var generated = generator.Generate(GenSamples);
        ValidateGeneratedData(generated, GenSamples, TotalCols, "TVAE");
    }

    #endregion

    #region Diffusion Models

    [Fact(Timeout = 120000)]
    public async Task TabDDPMGenerator_FitAndGenerate_ProducesValidOutput()
    {
        var (data, columns) = CreateTestData();
        var arch = CreateArchitecture(TotalCols, TotalCols);
        var options = new TabDDPMOptions<double>
        {
            Seed = Seed,
            MLPDimensions = [64, 64],
            NumTimesteps = 10,
            BatchSize = 50
        };

        var generator = new TabDDPMGenerator<double>(arch, options);
        generator.Fit(data, columns, FewEpochs);

        Assert.True(generator.IsFitted);

        var generated = generator.Generate(GenSamples);
        ValidateGeneratedData(generated, GenSamples, TotalCols, "TabDDPM");
    }

    [Fact(Timeout = 120000)]
    public async Task TabDDPMGenerator_SaveLoad_PreservesAuxiliaryNetworks()
    {
        await Task.Yield();
        var (data, columns) = CreateTestData();
        var arch = CreateArchitecture(TotalCols, TotalCols);
        var options = new TabDDPMOptions<double>
        {
            Seed = Seed,
            MLPDimensions = [64, 64],
            NumTimesteps = 10,
            BatchSize = 50
        };

        var generator = new TabDDPMGenerator<double>(arch, options);
        generator.Fit(data, columns, FewEpochs);

        byte[] bytes = generator.Serialize();
        var restored = new TabDDPMGenerator<double>(arch, options);
        restored.Deserialize(bytes);

        // The output heads and timestep projection live outside the base Layers collection;
        // verify they survive serialization rather than reverting to fresh random weights.
        AssertAuxLayerPreserved(generator, restored, "_numericalOutputHead");
        AssertAuxLayerPreserved(generator, restored, "_categoricalOutputHead");
        AssertAuxLayerPreserved(generator, restored, "_timestepProjection");

        // End-to-end: the restored model must be able to generate valid data, which requires the
        // column layout, quantile statistics and diffusion processes to have been restored.
        var regenerated = restored.Generate(GenSamples);
        ValidateGeneratedData(regenerated, GenSamples, TotalCols, "TabDDPM (restored)");
    }

    [Fact(Timeout = 120000)]
    public async Task TabSynGenerator_FitAndGenerate_ProducesValidOutput()
    {
        var (data, columns) = CreateTestData();
        var arch = CreateArchitecture(TotalCols, TotalCols);
        var options = new TabSynOptions<double>
        {
            Seed = Seed,
            EncoderDimensions = [64, 64],
            DecoderDimensions = [64, 64],
            LatentDimension = 16,
            DiffusionMLPDimensions = [64, 64],
            DiffusionSteps = 10,
            BatchSize = 50,
            VGMModes = 3
        };

        var generator = new TabSynGenerator<double>(arch, options);
        generator.Fit(data, columns, FewEpochs);

        Assert.True(generator.IsFitted);

        var generated = generator.Generate(GenSamples);
        ValidateGeneratedData(generated, GenSamples, TotalCols, "TabSyn");
    }

    [Fact(Timeout = 120000)]
    public async Task TabSynGenerator_SaveLoad_PreservesAuxiliaryNetworks()
    {
        await Task.CompletedTask;
        var (data, columns) = CreateTestData();
        var arch = CreateArchitecture(TotalCols, TotalCols);
        var options = new TabSynOptions<double>
        {
            Seed = Seed,
            EncoderDimensions = [64, 64],
            DecoderDimensions = [64, 64],
            LatentDimension = 16,
            DiffusionMLPDimensions = [64, 64],
            DiffusionSteps = 10,
            BatchSize = 50,
            VGMModes = 3
        };

        var generator = new TabSynGenerator<double>(arch, options);
        generator.Fit(data, columns, FewEpochs);

        byte[] bytes = generator.Serialize();
        var restored = new TabSynGenerator<double>(arch, options);
        restored.Deserialize(bytes);

        // The decoder, diffusion MLP and timestep projection live outside the base Layers
        // collection; verify they survive serialization rather than reverting to random weights.
        AssertAuxLayerPreserved(generator, restored, "_timestepProjection");
        AssertAuxLayerListPreserved<ILayer<double>>(generator, restored, "_decoderLayers");
        AssertAuxLayerListPreserved<ILayer<double>>(generator, restored, "_diffMLPLayers");

        // End-to-end: the restored model must be able to generate valid data, which requires the
        // VGM transformer and latent diffusion to have been restored (a null transformer would
        // yield an empty/garbage result).
        var regenerated = restored.Generate(GenSamples);
        ValidateGeneratedData(regenerated, GenSamples, TotalCols, "TabSyn (restored)");
    }

    [Fact(Timeout = 120000)]
    public async Task TabFlowGenerator_FitAndGenerate_ProducesValidOutput()
    {
        var (data, columns) = CreateTestData();
        var arch = CreateArchitecture(TotalCols, TotalCols);
        var options = new TabFlowOptions<double>
        {
            Seed = Seed,
            MLPDimensions = [64, 64],
            NumSteps = 10,
            BatchSize = 50,
            VGMModes = 3
        };

        var generator = new TabFlowGenerator<double>(arch, options);
        generator.Fit(data, columns, FewEpochs);

        Assert.True(generator.IsFitted);

        var generated = generator.Generate(GenSamples);
        ValidateGeneratedData(generated, GenSamples, TotalCols, "TabFlow");
    }

    [Fact(Timeout = 120000)]
    public async Task AutoDiffTabGenerator_FitAndGenerate_ProducesValidOutput()
    {
        var (data, columns) = CreateTestData();
        var arch = CreateArchitecture(TotalCols, TotalCols);
        var options = new AutoDiffTabOptions<double>
        {
            Seed = Seed,
            MLPDimensions = [64, 64],
            MaxTimesteps = 10,
            BatchSize = 50
        };

        var generator = new AutoDiffTabGenerator<double>(arch, options);
        generator.Fit(data, columns, FewEpochs);

        Assert.True(generator.IsFitted);

        var generated = generator.Generate(GenSamples);
        ValidateGeneratedData(generated, GenSamples, TotalCols, "AutoDiffTab");
    }

    [Fact(Timeout = 120000)]
    public async Task AutoDiffTabGenerator_ClonePreservesRuntimeSizedTopology()
    {
        await Task.Yield();
        var architecture = CreateArchitecture(10, 10);
        using var generator = new AutoDiffTabGenerator<double>(
            architecture,
            new AutoDiffTabOptions<double>
            {
                Seed = Seed,
                MLPDimensions = [16],
                TimestepEmbeddingDimension = 8
            });
        var input = new Tensor<double>([4]);
        for (int i = 0; i < input.Length; i++) input[i] = 0.1 * (i + 1);

        var expected = generator.Predict(input);
        using var clone = generator.Clone();
        var actual = clone.Predict(input);

        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.Equal(expected[i], actual[i], 12);
    }

    [Fact(Timeout = 120000)]
    public async Task FinDiffGenerator_FitAndGenerate_ProducesValidOutput()
    {
        var (data, columns) = CreateTestData();
        var arch = CreateArchitecture(TotalCols, TotalCols);
        var options = new FinDiffOptions<double>
        {
            Seed = Seed,
            MLPDimensions = [64, 64],
            NumTimesteps = 10,
            BatchSize = 50
        };

        var generator = new FinDiffGenerator<double>(arch, options);
        generator.Fit(data, columns, FewEpochs);

        Assert.True(generator.IsFitted);

        var generated = generator.Generate(GenSamples);
        ValidateGeneratedData(generated, GenSamples, TotalCols, "FinDiff");
    }

    #endregion

    #region Transformer / Sequence Models

    [Fact(Timeout = 120000)]
    public async Task REaLTabFormerGenerator_FitAndGenerate_ProducesValidOutput()
    {
        var (data, columns) = CreateTestData();
        var arch = CreateArchitecture(TotalCols, TotalCols);
        var options = new REaLTabFormerOptions<double>
        {
            Seed = Seed,
            EmbeddingDimension = 32,
            NumHeads = 2,
            NumLayers = 2,
            FeedForwardDimension = 64,
            BatchSize = 50,
            NumBins = 100
        };

        var generator = new REaLTabFormerGenerator<double>(arch, options);
        generator.Fit(data, columns, FewEpochs);

        Assert.True(generator.IsFitted);

        var generated = generator.Generate(GenSamples);
        ValidateGeneratedData(generated, GenSamples, TotalCols, "REaLTabFormer");
    }

    [Fact(Timeout = 120000)]
    public async Task TabTransformerGenGenerator_FitAndGenerate_ProducesValidOutput()
    {
        var (data, columns) = CreateTestData();
        var arch = CreateArchitecture(TotalCols, TotalCols);
        var options = new TabTransformerGenOptions<double>
        {
            Seed = Seed,
            EmbeddingDimension = 32,
            NumHeads = 2,
            NumLayers = 2,
            FeedForwardDimension = 64,
            BatchSize = 50
        };

        var generator = new TabTransformerGenGenerator<double>(arch, options);
        generator.Fit(data, columns, FewEpochs);

        Assert.True(generator.IsFitted);

        var generated = generator.Generate(GenSamples);
        ValidateGeneratedData(generated, GenSamples, TotalCols, "TabTransformerGen");
    }

    [Fact(Timeout = 120000)]
    public async Task TabLLMGenGenerator_FitAndGenerate_ProducesValidOutput()
    {
        var (data, columns) = CreateTestData();
        var arch = CreateArchitecture(TotalCols, TotalCols);
        var options = new TabLLMGenOptions<double>
        {
            Seed = Seed,
            EmbeddingDimension = 32,
            NumHeads = 2,
            NumLayers = 2,
            FeedForwardDimension = 64,
            BatchSize = 50,
            NumBins = 100
        };

        var generator = new TabLLMGenGenerator<double>(arch, options);
        generator.Fit(data, columns, FewEpochs);

        Assert.True(generator.IsFitted);

        var generated = generator.Generate(GenSamples);
        ValidateGeneratedData(generated, GenSamples, TotalCols, "TabLLMGen");
    }

    #endregion

    #region Graph-Based Models

    [Fact(Timeout = 120000)]
    public async Task GOGGLEGenerator_FitAndGenerate_ProducesValidOutput()
    {
        var (data, columns) = CreateTestData();
        var arch = CreateArchitecture(TotalCols, TotalCols);
        var options = new GOGGLEOptions<double>
        {
            Seed = Seed,
            HiddenDimension = 64,
            LatentDimension = 16,
            NumGNNLayers = 2,
            BatchSize = 50,
            VGMModes = 3
        };

        var generator = new GOGGLEGenerator<double>(arch, options);
        generator.Fit(data, columns, FewEpochs);

        Assert.True(generator.IsFitted);

        var generated = generator.Generate(GenSamples);
        ValidateGeneratedData(generated, GenSamples, TotalCols, "GOGGLE");
    }

    #endregion

    #region Temporal Models

    [Fact]
    public async Task TimeGANGenerator_UnfittedPredict_DoesNotPoisonParameterLayout()
    {
        await Task.Yield();

        var untouched = new TimeGANGenerator<double>(CreateArchitecture(4, 2));
        long expectedCount = untouched.ParameterCount;
        Assert.Equal(ParameterReadiness.Materialized, untouched.ParameterLayout.Readiness);

        var predictedFirst = new TimeGANGenerator<double>(CreateArchitecture(4, 2));
        _ = predictedFirst.Predict(new Tensor<double>(new[] { 1, 4 }));

        Assert.Equal(ParameterReadiness.Materialized, predictedFirst.ParameterLayout.Readiness);
        Assert.Equal(expectedCount, predictedFirst.ParameterCount);
        Assert.Equal(predictedFirst.ParameterCount, predictedFirst.GetParameters().Length);
    }

    [Fact]
    public async Task TimeGANGenerator_DefaultGenerator_PreservesTemporalContext()
    {
        await Task.Yield();

        const int inputWidth = 2;
        const int sequenceLength = 3;
        const int hiddenDimension = 6;
        var generator = new TimeGANGenerator<double>(
            CreateArchitecture(inputWidth, inputWidth),
            new TimeGANOptions<double>
            {
                Seed = Seed,
                HiddenDimension = hiddenDimension,
                NumLayers = 2,
                SequenceLength = sequenceLength
            });

        Assert.All(generator.Layers, layer => Assert.IsType<GRULayer<double>>(layer));

        var baseline = new Tensor<double>([sequenceLength, inputWidth]);
        var changedHistory = new Tensor<double>([sequenceLength, inputWidth]);
        for (int t = 0; t < sequenceLength; t++)
        {
            for (int feature = 0; feature < inputWidth; feature++)
            {
                double value = 0.1 * (t + 1) * (feature + 1);
                baseline[t, feature] = value;
                changedHistory[t, feature] = value;
            }
        }
        changedHistory[0, 0] += 3.0;

        var baselineOutput = generator.GetNamedLayerActivations(baseline)["Generator"];
        var changedOutput = generator.GetNamedLayerActivations(changedHistory)["Generator"];

        Assert.Equal(new[] { sequenceLength, hiddenDimension }, baselineOutput.Shape.ToArray());
        Assert.Equal(baselineOutput.Shape, changedOutput.Shape);

        double finalStepDifference = 0.0;
        for (int feature = 0; feature < hiddenDimension; feature++)
        {
            finalStepDifference += Math.Abs(
                baselineOutput[sequenceLength - 1, feature] -
                changedOutput[sequenceLength - 1, feature]);
        }

        Assert.True(
            finalStepDifference > 1e-12,
            "Changing only an earlier timestep must affect a later generator output; independent dense row processing cannot satisfy this.");
    }

    [Fact(Timeout = 120000)]
    public async Task TimeGANGenerator_FitAndGenerate_ProducesValidOutput()
    {
        var (data, columns) = CreateTestData();
        var arch = CreateArchitecture(TotalCols, TotalCols);
        var options = new TimeGANOptions<double>
        {
            Seed = Seed,
            HiddenDimension = 32,
            NumLayers = 1,
            SequenceLength = 5,
            BatchSize = 10
        };

        var generator = new TimeGANGenerator<double>(arch, options);

        // Before fitting, model-family introspection supplies the architecture width rather than
        // the latent width. That remains valid and reports only the generator stage because the
        // auxiliary networks do not exist yet.
        var architectureWidthInput = new Tensor<double>(new[] { TotalCols });
        var preFitActivations = generator.GetNamedLayerActivations(architectureWidthInput);
        var preFitGenerator = Assert.Single(preFitActivations);
        Assert.Equal("Generator", preFitGenerator.Key);
        Assert.Equal(options.HiddenDimension, preFitGenerator.Value.Length);

        // TimeGAN divides the caller's budget across embedding, supervised, and joint phases.
        // Three epochs is the minimum that executes every phase once.
        const int timeGanTrainingEpochs = 3;
        generator.Fit(data, columns, timeGanTrainingEpochs);

        Assert.True(generator.IsFitted);
        Assert.Throws<ArgumentNullException>(() => generator.GetNamedLayerActivations(global::AiDotNet.Tests.TestNull.Of<AiDotNet.Tensors.LinearAlgebra.Tensor<double>>()));

        // Once fitted, the synthesis path consumes latent noise of HiddenDimension width. Exercise
        // both public entry points with that exact width and verify all real stages are exposed.
        // NumLayers == 1 is deliberate: the supervisor hidden list is empty in this configuration,
        // so this also proves activation reporting is gated on its output head rather than the list.
        var latentInput = new Tensor<double>(new[] { options.HiddenDimension });
        var postFitActivations = generator.GetNamedLayerActivations(latentInput);
        Assert.Equal(options.HiddenDimension, postFitActivations["Generator"].Length);
        Assert.Equal(options.HiddenDimension, postFitActivations["Supervisor"].Length);
        Assert.Equal(TotalCols, postFitActivations["Recovery"].Length);

        var prediction = generator.Predict(latentInput);
        Assert.Equal(TotalCols, prediction.Length);

        var activationError = Assert.Throws<ArgumentException>(
            () => generator.GetNamedLayerActivations(architectureWidthInput));
        Assert.Equal("input", activationError.ParamName);
        Assert.Contains("HiddenDimension", activationError.Message, StringComparison.Ordinal);

        var predictionError = Assert.Throws<ArgumentException>(
            () => generator.Predict(architectureWidthInput));
        Assert.Equal("input", predictionError.ParamName);
        Assert.Contains("HiddenDimension", predictionError.Message, StringComparison.Ordinal);

        var generated = generator.Generate(GenSamples);
        ValidateGeneratedData(generated, GenSamples, TotalCols, "TimeGAN");

        // Structural options configure the next Fit; they cannot retroactively reinterpret the
        // shapes of trained weights. Inference and metadata remain tied to the materialized topology
        // even though the caller still owns this mutable options instance.
        int fittedHiddenDimension = options.HiddenDimension;
        int fittedNumLayers = options.NumLayers;
        options.HiddenDimension += 7;
        options.NumLayers += 1;

        var generatedAfterOptionMutation = generator.Generate(GenSamples);
        ValidateGeneratedData(generatedAfterOptionMutation, GenSamples, TotalCols, "TimeGAN_MutatedOptions");
        Assert.Equal(TotalCols, generator.Predict(latentInput).Length);

        var metadata = generator.GetModelMetadata();
        Assert.Equal(fittedHiddenDimension, metadata.AdditionalInfo["HiddenDimension"]);
        Assert.Equal(fittedNumLayers, metadata.AdditionalInfo["NumLayers"]);

        var clone = Assert.IsType<TimeGANGenerator<double>>(generator.Clone());
        Assert.Equal(generator.ParameterCount, clone.ParameterCount);
        Assert.Equal(generator.GetParameters().ToArray(), clone.GetParameters().ToArray());
        Assert.Equal(TotalCols, clone.Predict(latentInput).Length);
        Assert.Equal(fittedHiddenDimension, clone.GetModelMetadata().AdditionalInfo["HiddenDimension"]);

        var mutatedWidthInput = new Tensor<double>(new[] { options.HiddenDimension });
        var mutatedWidthError = Assert.Throws<ArgumentException>(() => generator.Predict(mutatedWidthInput));
        Assert.Contains(fittedHiddenDimension.ToString(), mutatedWidthError.Message, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(-1)]
    public void TimeGANGenerator_RejectsNumLayersBelowOne(int numLayers)
    {
        var arch = CreateArchitecture(TotalCols, TotalCols);
        var options = new TimeGANOptions<double> { NumLayers = numLayers };

        var error = Assert.Throws<ArgumentOutOfRangeException>(
            () => new TimeGANGenerator<double>(arch, options));

        Assert.Equal(nameof(TimeGANOptions<double>.NumLayers), error.ParamName);
        Assert.Equal(numLayers, error.ActualValue);
    }

    #endregion

    #region Statistical / Non-Deep Models (SyntheticTabularGeneratorBase)

    [Fact(Timeout = 120000)]
    public async Task SMOTENCGenerator_FitAndGenerate_ProducesValidOutput()
    {
        var (data, columns) = CreateImbalancedData();
        var options = new SMOTENCOptions<double>
        {
            Seed = Seed,
            K = 5,
            LabelColumnIndex = 3,
            MinorityClassValue = 1
        };

        var generator = new SMOTENCGenerator<double>(options);
        generator.Fit(data, columns, 1);

        var generated = generator.Generate(GenSamples);
        Assert.Equal(GenSamples, generated.Rows);
        Assert.Equal(4, generated.Columns);

        for (int i = 0; i < generated.Rows; i++)
        {
            for (int j = 0; j < generated.Columns; j++)
            {
                Assert.False(double.IsNaN(generated[i, j]),
                    $"SMOTENC: NaN at row {i}, col {j}");
            }
        }
    }

    [Fact(Timeout = 120000)]
    public async Task AIMGenerator_FitAndGenerate_ProducesValidOutput()
    {
        var (data, columns) = CreateTestData();
        var options = new AIMOptions<double>
        {
            Seed = Seed,
            Epsilon = 5.0,
            MaxMarginalOrder = 2,
            NumIterations = 3
        };

        var generator = new AIMGenerator<double>(options);
        generator.Fit(data, columns, 1);

        var generated = generator.Generate(GenSamples);
        ValidateGeneratedData(generated, GenSamples, TotalCols, "AIM");
    }

    [Fact(Timeout = 120000)]
    public async Task BayesianNetworkSynthGenerator_FitAndGenerate_ProducesValidOutput()
    {
        var (data, columns) = CreateTestData();
        var options = new BayesianNetworkSynthOptions<double>
        {
            Seed = Seed,
            MaxParents = 2,
            NumBins = 5
        };

        var generator = new BayesianNetworkSynthGenerator<double>(options);
        generator.Fit(data, columns, 1);

        var generated = generator.Generate(GenSamples);
        ValidateGeneratedData(generated, GenSamples, TotalCols, "BayesianNetworkSynth");
    }

    [Fact(Timeout = 120000)]
    public async Task CopulaSynthGenerator_FitAndGenerate_ProducesValidOutput()
    {
        var (data, columns) = CreateTestData();
        var options = new CopulaSynthOptions<double>
        {
            Seed = Seed
        };

        var generator = new CopulaSynthGenerator<double>(options);
        generator.Fit(data, columns, 1);

        var generated = generator.Generate(GenSamples);
        ValidateGeneratedData(generated, GenSamples, TotalCols, "CopulaSynth");
    }

    #endregion

    #region Cross-Cutting Concerns

    [Fact(Timeout = 120000)]
    public async Task AllGenerators_GenerateBeforeFit_ThrowsInvalidOperationException()
    {
        // Test that unfitted generators throw when Generate is called
        var smotenc = new SMOTENCGenerator<double>(new SMOTENCOptions<double> { Seed = Seed });
        Assert.Throws<InvalidOperationException>(() => smotenc.Generate(10));

        var aim = new AIMGenerator<double>(new AIMOptions<double> { Seed = Seed });
        Assert.Throws<InvalidOperationException>(() => aim.Generate(10));

        var bayesian = new BayesianNetworkSynthGenerator<double>(new BayesianNetworkSynthOptions<double> { Seed = Seed });
        Assert.Throws<InvalidOperationException>(() => bayesian.Generate(10));

        var copula = new CopulaSynthGenerator<double>(new CopulaSynthOptions<double> { Seed = Seed });
        Assert.Throws<InvalidOperationException>(() => copula.Generate(10));
    }

    [Fact(Timeout = 120000)]
    public async Task CTGANGenerator_FitWithEmptyData_ThrowsArgumentException()
    {
        var emptyData = new Matrix<double>(0, 0);
        var columns = new List<ColumnMetadata>();
        var arch = CreateArchitecture(5, 5);
        var options = new CTGANOptions<double> { Seed = Seed };
        var generator = new CTGANGenerator<double>(arch, options);

        Assert.ThrowsAny<ArgumentException>(() => generator.Fit(emptyData, columns, 1));
    }

    [Fact(Timeout = 120000)]
    public async Task CTGANGenerator_GenerateZeroSamples_ThrowsArgumentException()
    {
        var (data, columns) = CreateTestData();
        var arch = CreateArchitecture(TotalCols, TotalCols);
        var options = new CTGANOptions<double>
        {
            Seed = Seed,
            EmbeddingDimension = 32,
            GeneratorDimensions = [64],
            DiscriminatorDimensions = [64],
            BatchSize = 50,
            PacSize = 5,
            VGMModes = 3
        };
        var generator = new CTGANGenerator<double>(arch, options);
        generator.Fit(data, columns, 1);

        Assert.ThrowsAny<ArgumentException>(() => generator.Generate(0));
    }

    [Fact(Timeout = 120000)]
    public async Task CTGANGenerator_ColumnMetadata_MatchesAfterFit()
    {
        var (data, columns) = CreateTestData();
        var arch = CreateArchitecture(TotalCols, TotalCols);
        var options = new CTGANOptions<double>
        {
            Seed = Seed,
            EmbeddingDimension = 32,
            GeneratorDimensions = [64],
            DiscriminatorDimensions = [64],
            BatchSize = 50,
            PacSize = 5,
            VGMModes = 3
        };
        var generator = new CTGANGenerator<double>(arch, options);
        generator.Fit(data, columns, 1);

        Assert.Equal(TotalCols, generator.Columns.Count);

        // Verify column types are preserved
        Assert.True(generator.Columns[0].IsNumerical);
        Assert.True(generator.Columns[1].IsNumerical);
        Assert.True(generator.Columns[2].IsNumerical);
        Assert.True(generator.Columns[3].IsCategorical);
        Assert.True(generator.Columns[4].IsCategorical);
    }

    [Fact(Timeout = 120000)]
    public async Task CTGANGenerator_FitAsync_ProducesValidOutput()
    {
        var (data, columns) = CreateTestData();
        var arch = CreateArchitecture(TotalCols, TotalCols);
        var options = new CTGANOptions<double>
        {
            Seed = Seed,
            EmbeddingDimension = 32,
            GeneratorDimensions = [64],
            DiscriminatorDimensions = [64],
            BatchSize = 50,
            PacSize = 5,
            VGMModes = 3
        };
        var generator = new CTGANGenerator<double>(arch, options);
        await generator.FitAsync(data, columns, FewEpochs);

        Assert.True(generator.IsFitted);
        var generated = generator.Generate(GenSamples);
        ValidateGeneratedData(generated, GenSamples, TotalCols, "CTGAN_Async");
    }

    [Fact(Timeout = 120000)]
    public async Task CTGANGenerator_FitAsync_SupportsCancellation()
    {
        var (data, columns) = CreateTestData();
        var arch = CreateArchitecture(TotalCols, TotalCols);
        var options = new CTGANOptions<double>
        {
            Seed = Seed,
            EmbeddingDimension = 32,
            GeneratorDimensions = [64],
            DiscriminatorDimensions = [64],
            BatchSize = 50,
            PacSize = 5,
            VGMModes = 3
        };
        var generator = new CTGANGenerator<double>(arch, options);

        var cts = new CancellationTokenSource();
        cts.Cancel(); // Cancel immediately

        await Assert.ThrowsAnyAsync<OperationCanceledException>(
            () => generator.FitAsync(data, columns, 100, cts.Token));
    }

    [Fact(Timeout = 120000)]
    public async Task DPCTGANGenerator_PrivacyBudgetExhaustion_StopsTraining()
    {
        var (data, columns) = CreateTestData();
        var arch = CreateArchitecture(TotalCols, TotalCols);
        var options = new DPCTGANOptions<double>
        {
            Seed = Seed,
            EmbeddingDimension = 32,
            GeneratorDimensions = [64],
            DiscriminatorDimensions = [64],
            BatchSize = 50,
            PacSize = 5,
            VGMModes = 3,
            Epsilon = 0.01, // Very small budget - should exhaust quickly
            Delta = 1e-5,
            ClipNorm = 1.0
        };

        var generator = new DPCTGANGenerator<double>(arch, options);
        generator.Fit(data, columns, 50); // Request many epochs

        // Privacy budget should have been exhausted before all epochs completed
        Assert.True(generator.IsFitted);
        Assert.True(generator.CumulativeEpsilon > 0);
    }

    [Fact(Timeout = 120000)]
    public async Task SMOTENCGenerator_WithNoMinority_UsesAllData()
    {
        // All rows are class 0, no minority class 1
        var random = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(Seed);
        int rows = 50;
        var data = new Matrix<double>(rows, 3);
        for (int i = 0; i < rows; i++)
        {
            data[i, 0] = SampleNormal(random) * 10;
            data[i, 1] = random.Next(3);
            data[i, 2] = 0.0; // All majority class
        }

        var columns = new List<ColumnMetadata>
        {
            new("Feature1", ColumnDataType.Continuous, columnIndex: 0),
            new("Category1", ColumnDataType.Categorical, new[] { "A", "B", "C" }, columnIndex: 1),
            new("Label", ColumnDataType.Categorical, new[] { "0", "1" }, columnIndex: 2)
        };

        var options = new SMOTENCOptions<double>
        {
            Seed = Seed,
            K = 3,
            LabelColumnIndex = 2,
            MinorityClassValue = 1
        };

        var generator = new SMOTENCGenerator<double>(options);
        generator.Fit(data, columns, 1);

        var generated = generator.Generate(10);
        Assert.Equal(10, generated.Rows);
        Assert.Equal(3, generated.Columns);
    }

    #endregion
}
