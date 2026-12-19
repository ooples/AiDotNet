using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.Regularization;
using AiDotNet.TransferLearning.Algorithms;
using AiDotNet.TransferLearning.DomainAdaptation;
using AiDotNet.TransferLearning.FeatureMapping;
using Xunit;
using System.Threading.Tasks;

namespace AiDotNet.Tests.IntegrationTests.TransferLearning;

/// <summary>
/// Integration tests for Transfer Learning Algorithm classes (TransferNeuralNetwork and TransferRandomForest).
/// These tests verify the transfer learning functionality works correctly.
/// If any test fails, the CODE must be fixed - never adjust expected values.
/// </summary>
public class TransferLearningAlgorithmsIntegrationTests
{
    private const double Tolerance = 1e-6;

    #region TransferNeuralNetwork Tests

    [Fact(Timeout = 120000)]
    public async Task TransferNeuralNetwork_Transfer_SameDomain_ReturnsTrainedModel()
    {
        // Arrange
        var transfer = new TransferNeuralNetwork<double>();
        var sourceModel = new MockFullModel<double>(featureCount: 3);
        var sourceData = new Matrix<double>(new double[,]
        {
            { 1.0, 2.0, 3.0 },
            { 4.0, 5.0, 6.0 },
            { 7.0, 8.0, 9.0 }
        });
        var targetData = new Matrix<double>(new double[,]
        {
            { 2.0, 3.0, 4.0 },
            { 5.0, 6.0, 7.0 },
            { 8.0, 9.0, 10.0 }
        });
        var targetLabels = Vector<double>.FromArray(new double[] { 1.0, 2.0, 3.0 });

        // Act
        var result = transfer.Transfer(sourceModel, sourceData, targetData, targetLabels);

        // Assert
        Assert.NotNull(result);
        // Transfer learning must NOT modify the source model - it deep copies and trains the copy
        Assert.Equal(0, sourceModel.TrainCallCount);
        // The returned model should have been trained on target data
        var resultModel = (MockFullModel<double>)result;
        Assert.True(resultModel.TrainCallCount > 0, "Returned model should have been trained during transfer");
        // Returned model should be a different instance from source
        Assert.NotSame(sourceModel, result);
    }

    [Fact(Timeout = 120000)]
    public async Task TransferNeuralNetwork_Transfer_CrossDomain_WithFeatureMapper_ReturnsTrainedModel()
    {
        // Arrange
        var transfer = new TransferNeuralNetwork<double>();
        var sourceModel = new MockFullModel<double>(featureCount: 3);
        var featureMapper = new LinearFeatureMapper<double>();

        // Source has 3 features, target has 5 features (different dimensions)
        var sourceData = new Matrix<double>(new double[,]
        {
            { 1.0, 2.0, 3.0 },
            { 4.0, 5.0, 6.0 },
            { 7.0, 8.0, 9.0 }
        });
        var targetData = new Matrix<double>(new double[,]
        {
            { 1.0, 2.0, 3.0, 4.0, 5.0 },
            { 2.0, 3.0, 4.0, 5.0, 6.0 },
            { 3.0, 4.0, 5.0, 6.0, 7.0 }
        });
        var targetLabels = Vector<double>.FromArray(new double[] { 1.0, 2.0, 3.0 });

        transfer.SetFeatureMapper(featureMapper);

        // Act
        var result = transfer.Transfer(sourceModel, sourceData, targetData, targetLabels);

        // Assert
        Assert.NotNull(result);
        Assert.True(featureMapper.IsTrained, "Feature mapper should be trained during cross-domain transfer");
    }

    [Fact(Timeout = 120000)]
    public async Task TransferNeuralNetwork_Transfer_CrossDomain_WithoutFeatureMapper_ThrowsException()
    {
        // Arrange
        var transfer = new TransferNeuralNetwork<double>();
        var sourceModel = new MockFullModel<double>(featureCount: 3);

        // Different dimensions without feature mapper
        var sourceData = new Matrix<double>(new double[,]
        {
            { 1.0, 2.0, 3.0 },
            { 4.0, 5.0, 6.0 }
        });
        var targetData = new Matrix<double>(new double[,]
        {
            { 1.0, 2.0, 3.0, 4.0, 5.0 },
            { 2.0, 3.0, 4.0, 5.0, 6.0 }
        });
        var targetLabels = Vector<double>.FromArray(new double[] { 1.0, 2.0 });

        // Act & Assert
        Assert.Throws<InvalidOperationException>(() =>
            transfer.Transfer(sourceModel, sourceData, targetData, targetLabels));
    }

    [Fact(Timeout = 120000)]
    public async Task TransferNeuralNetwork_SetFeatureMapper_StoresMapper()
    {
        // Arrange
        var transfer = new TransferNeuralNetwork<double>();
        var mapper = new LinearFeatureMapper<double>();

        // Act
        transfer.SetFeatureMapper(mapper);

        // Assert - Can use the mapper in transfer (indirectly tests it was stored)
        var sourceModel = new MockFullModel<double>(featureCount: 3);
        var sourceData = new Matrix<double>(new double[,]
        {
            { 1.0, 2.0, 3.0 },
            { 4.0, 5.0, 6.0 },
            { 7.0, 8.0, 9.0 }
        });
        var targetData = new Matrix<double>(new double[,]
        {
            { 1.0, 2.0, 3.0, 4.0 },
            { 2.0, 3.0, 4.0, 5.0 },
            { 3.0, 4.0, 5.0, 6.0 }
        });
        var targetLabels = Vector<double>.FromArray(new double[] { 1.0, 2.0, 3.0 });

        var result = transfer.Transfer(sourceModel, sourceData, targetData, targetLabels);
        Assert.NotNull(result);
    }

    [Fact(Timeout = 120000)]
    public async Task TransferNeuralNetwork_SetDomainAdapter_DoesNotThrow()
    {
        // Arrange
        var transfer = new TransferNeuralNetwork<double>();
        var adapter = new AiDotNet.TransferLearning.DomainAdaptation.CORALDomainAdapter<double>();

        // Act & Assert - Verify method completes without exception
        var exception = Record.Exception(() => transfer.SetDomainAdapter(adapter));
        Assert.Null(exception);
    }

    #endregion

    #region TransferRandomForest Tests

    [Fact(Timeout = 120000)]
    public async Task TransferRandomForest_SameDomainWithAdapter_RejectsATargetLabelCountMismatch()
    {
        await Task.Yield();
        var transfer = new TransferRandomForest<double>(new RandomForestRegressionOptions
        {
            NumberOfTrees = 5,
            MaxDepth = 3,
            MinSamplesSplit = 2
        });
        transfer.SetDomainAdapter(new AiDotNet.TransferLearning.DomainAdaptation.CORALDomainAdapter<double>());
        var sourceModel = new MockFullModel<double>(featureCount: 3);
        var sourceData = new Matrix<double>(new double[,]
        {
            { 1.0, 2.0, 3.0 }, { 4.0, 5.0, 6.5 }, { 7.0, 8.5, 9.0 }, { 10.0, 11.0, 12.0 }, { 0.5, 1.5, 2.0 }
        });
        var targetData = new Matrix<double>(new double[,]
        {
            { 2.0, 3.0, 4.0 }, { 5.0, 6.0, 7.5 }, { 8.0, 9.5, 10.0 }, { 11.0, 12.0, 13.0 }, { 1.5, 2.5, 3.0 }
        });

        // Six labels for five target rows: the sixth used to be dropped without a word.
        var tooMany = Vector<double>.FromArray(new double[] { 1.0, 2.0, 3.0, 4.0, 5.0, 6.0 });
        Assert.Throws<ArgumentException>(() => transfer.Transfer(sourceModel, sourceData, targetData, tooMany));

        var matching = Vector<double>.FromArray(new double[] { 1.0, 2.0, 3.0, 4.0, 5.0 });
        Assert.NotNull(transfer.Transfer(sourceModel, sourceData, targetData, matching));
    }

    [Fact(Timeout = 120000)]
    public async Task TransferRandomForest_Transfer_SameDomain_ReturnsTrainedModel()
    {
        // Arrange
        var options = new RandomForestRegressionOptions
        {
            NumberOfTrees = 5,
            MaxDepth = 3,
            MinSamplesSplit = 2
        };
        var transfer = new TransferRandomForest<double>(options);
        var sourceModel = new MockFullModel<double>(featureCount: 3);
        var sourceData = new Matrix<double>(new double[,]
        {
            { 1.0, 2.0, 3.0 },
            { 4.0, 5.0, 6.0 },
            { 7.0, 8.0, 9.0 },
            { 10.0, 11.0, 12.0 }
        });
        var targetData = new Matrix<double>(new double[,]
        {
            { 2.0, 3.0, 4.0 },
            { 5.0, 6.0, 7.0 },
            { 8.0, 9.0, 10.0 },
            { 11.0, 12.0, 13.0 }
        });
        var targetLabels = Vector<double>.FromArray(new double[] { 1.0, 2.0, 3.0, 4.0 });

        // Act
        var result = transfer.Transfer(sourceModel, sourceData, targetData, targetLabels);

        // Assert
        Assert.NotNull(result);
    }

    [Fact(Timeout = 120000)]
    public async Task TransferRandomForest_Transfer_CrossDomain_WithFeatureMapper_ReturnsWrappedModel()
    {
        // Arrange
        var options = new RandomForestRegressionOptions
        {
            NumberOfTrees = 3,
            MaxDepth = 2,
            MinSamplesSplit = 2
        };
        var transfer = new TransferRandomForest<double>(options);
        var sourceModel = new MockFullModel<double>(featureCount: 3);
        var featureMapper = new LinearFeatureMapper<double>();

        // Source has 3 features, target has 5 features
        var sourceData = new Matrix<double>(new double[,]
        {
            { 1.0, 2.0, 3.0 },
            { 4.0, 5.0, 6.0 },
            { 7.0, 8.0, 9.0 },
            { 10.0, 11.0, 12.0 }
        });
        var targetData = new Matrix<double>(new double[,]
        {
            { 1.0, 2.0, 3.0, 4.0, 5.0 },
            { 2.0, 3.0, 4.0, 5.0, 6.0 },
            { 3.0, 4.0, 5.0, 6.0, 7.0 },
            { 4.0, 5.0, 6.0, 7.0, 8.0 }
        });
        var targetLabels = Vector<double>.FromArray(new double[] { 1.0, 2.0, 3.0, 4.0 });

        transfer.SetFeatureMapper(featureMapper);

        // Act
        var result = transfer.Transfer(sourceModel, sourceData, targetData, targetLabels);

        // Assert
        Assert.NotNull(result);
        Assert.True(featureMapper.IsTrained, "Feature mapper should be trained");
    }

    [Fact(Timeout = 120000)]
    public async Task TransferRandomForest_CrossDomain_MapsToTheSourceTrainingWidthNotTheActiveFeatureCount()
    {
        await Task.Yield();
        // The source model was trained on 3 columns but uses only features 0 and 2. Its Predict still reads 3 columns,
        // and the mapper was trained to produce 3, so the target rows are mapped to the full training width.
        var transfer = new TransferRandomForest<double>(new RandomForestRegressionOptions
        {
            NumberOfTrees = 3,
            MaxDepth = 2,
            MinSamplesSplit = 2
        });
        var sourceModel = new MockFullModel<double>(featureCount: 3);
        sourceModel.SetActiveFeatureIndices(new[] { 0, 2 });
        var sourceData = new Matrix<double>(new double[,]
        {
            { 1.0, 2.0, 3.5 },
            { 4.0, 5.5, 6.0 },
            { 7.5, 8.0, 9.0 },
            { 10.0, 11.0, 12.5 }
        });
        var targetData = new Matrix<double>(new double[,]
        {
            { 1.0, 2.0, 3.0, 4.5, 5.0 },
            { 2.0, 3.5, 4.0, 5.0, 6.0 },
            { 3.5, 4.0, 5.0, 6.0, 7.5 },
            { 4.0, 5.0, 6.5, 7.0, 8.0 }
        });
        var targetLabels = Vector<double>.FromArray(new double[] { 1.0, 2.0, 3.0, 4.0 });
        transfer.SetFeatureMapper(new LinearFeatureMapper<double>());

        var result = transfer.Transfer(sourceModel, sourceData, targetData, targetLabels);

        Assert.NotNull(result);
        Assert.NotEmpty(sourceModel.PredictColumnCounts);
        Assert.All(sourceModel.PredictColumnCounts, columns => Assert.Equal(3, columns));
    }

    [Fact(Timeout = 120000)]
    public async Task TransferRandomForest_CrossDomainWithEmbeddingAdapter_FeedsSourceModelOnlySourceSpaceRows()
    {
        // Transfer Component Analysis outputs 2 transfer components, not the 3 source features.
        // The source model was trained on the 3 source features, so it must never receive the embedding.
        var transfer = new TransferRandomForest<double>(new RandomForestRegressionOptions
        {
            NumberOfTrees = 3,
            MaxDepth = 2,
            MinSamplesSplit = 2,
            Seed = 1
        });
        var sourceModel = new MockFullModel<double>(featureCount: 3);
        var sourceData = new Matrix<double>(8, 3);
        var targetData = new Matrix<double>(8, 5);
        for (int i = 0; i < 8; i++)
        {
            for (int j = 0; j < 3; j++) sourceData[i, j] = Math.Sin(i + 0.7 * j) + 0.1 * i;
            for (int j = 0; j < 5; j++) targetData[i, j] = Math.Cos(i + 0.3 * j) + 0.2 * i + 1.0;
        }
        var targetLabels = Vector<double>.FromArray(new double[] { 1, 2, 3, 4, 5, 6, 7, 8 });
        transfer.SetFeatureMapper(new LinearFeatureMapper<double>());
        transfer.SetDomainAdapter(new MMDDomainAdapter<double>(sigma: 0.0, numComponents: 2));

        var result = transfer.Transfer(sourceModel, sourceData, targetData, targetLabels);

        Assert.NotNull(result);
        Assert.NotEmpty(sourceModel.PredictColumnCounts);
        Assert.All(sourceModel.PredictColumnCounts, columns => Assert.Equal(3, columns));
    }

    [Fact(Timeout = 120000)]
    public async Task TransferRandomForest_SameDomainWithAdapter_PseudoLabelsAlignedTargetWithSourceModel()
    {
        // Previously the same-domain path ignored a configured adapter (and the source model) entirely.
        var transfer = new TransferRandomForest<double>(new RandomForestRegressionOptions { NumberOfTrees = 3, MaxDepth = 2, Seed = 1 });
        transfer.SetDomainAdapter(new CORALDomainAdapter<double>());
        var sourceModel = new MockFullModel<double>(featureCount: 3);
        var sourceData = new Matrix<double>(new double[,] { { 1, 2, 3 }, { 2, 1, 0 }, { 0, 1, 1 }, { 3, 3, 1 }, { 1, 0, 2 } });
        var targetData = new Matrix<double>(new double[,] { { 2, 5, 6 }, { 4, 2, 1 }, { 1, 2, 3 }, { 6, 7, 2 }, { 2, 1, 4 } });
        var labels = Vector<double>.FromArray(new double[] { 1, 2, 3, 4, 5 });

        var result = transfer.Transfer(sourceModel, sourceData, targetData, labels);

        Assert.NotNull(result);
        Assert.NotEmpty(sourceModel.PredictColumnCounts);
        Assert.All(sourceModel.PredictColumnCounts, columns => Assert.Equal(3, columns));
    }

    [Fact(Timeout = 120000)]
    public async Task TransferRandomForest_Transfer_CrossDomain_WithoutFeatureMapper_ThrowsException()
    {
        // Arrange
        var options = new RandomForestRegressionOptions
        {
            NumberOfTrees = 3,
            MaxDepth = 2
        };
        var transfer = new TransferRandomForest<double>(options);
        var sourceModel = new MockFullModel<double>(featureCount: 3);

        // Different dimensions without feature mapper
        var sourceData = new Matrix<double>(new double[,]
        {
            { 1.0, 2.0, 3.0 },
            { 4.0, 5.0, 6.0 }
        });
        var targetData = new Matrix<double>(new double[,]
        {
            { 1.0, 2.0, 3.0, 4.0, 5.0 },
            { 2.0, 3.0, 4.0, 5.0, 6.0 }
        });
        var targetLabels = Vector<double>.FromArray(new double[] { 1.0, 2.0 });

        // Act & Assert
        Assert.Throws<InvalidOperationException>(() =>
            transfer.Transfer(sourceModel, sourceData, targetData, targetLabels));
    }

    [Fact(Timeout = 120000)]
    public async Task TransferRandomForest_WithRegularization_CreatesModel()
    {
        // Arrange
        var options = new RandomForestRegressionOptions
        {
            NumberOfTrees = 3,
            MaxDepth = 2,
            MinSamplesSplit = 2
        };
        var regularization = new L2Regularization<double, Matrix<double>, Vector<double>>(
            new RegularizationOptions { Strength = 0.1 });
        var transfer = new TransferRandomForest<double>(options, regularization);
        var sourceModel = new MockFullModel<double>(featureCount: 3);

        var sourceData = new Matrix<double>(new double[,]
        {
            { 1.0, 2.0, 3.0 },
            { 4.0, 5.0, 6.0 },
            { 7.0, 8.0, 9.0 },
            { 10.0, 11.0, 12.0 }
        });
        var targetData = new Matrix<double>(new double[,]
        {
            { 2.0, 3.0, 4.0 },
            { 5.0, 6.0, 7.0 },
            { 8.0, 9.0, 10.0 },
            { 11.0, 12.0, 13.0 }
        });
        var targetLabels = Vector<double>.FromArray(new double[] { 1.0, 2.0, 3.0, 4.0 });

        // Act
        var result = transfer.Transfer(sourceModel, sourceData, targetData, targetLabels);

        // Assert
        Assert.NotNull(result);
    }

    #endregion

    #region Edge Cases

    [Fact(Timeout = 120000)]
    public async Task TransferNeuralNetwork_Transfer_MinimalData_HandlesGracefully()
    {
        // Arrange
        var transfer = new TransferNeuralNetwork<double>();
        var sourceModel = new MockFullModel<double>(featureCount: 2);
        var sourceData = new Matrix<double>(new double[,]
        {
            { 1.0, 2.0 },
            { 3.0, 4.0 }
        });
        var targetData = new Matrix<double>(new double[,]
        {
            { 1.0, 2.0 },
            { 3.0, 4.0 }
        });
        var targetLabels = Vector<double>.FromArray(new double[] { 1.0, 2.0 });

        // Act
        var result = transfer.Transfer(sourceModel, sourceData, targetData, targetLabels);

        // Assert
        Assert.NotNull(result);
    }

    [Fact(Timeout = 120000)]
    public async Task TransferRandomForest_Transfer_MinimalData_HandlesGracefully()
    {
        // Arrange - Random Forest needs at least 2 samples for tree building (MinSamplesSplit=2)
        var options = new RandomForestRegressionOptions
        {
            NumberOfTrees = 1,
            MaxDepth = 1,
            MinSamplesSplit = 2
        };
        var transfer = new TransferRandomForest<double>(options);
        var sourceModel = new MockFullModel<double>(featureCount: 3);
        var sourceData = new Matrix<double>(new double[,]
        {
            { 1.0, 2.0, 3.0 },
            { 4.0, 5.0, 6.0 }
        });
        var targetData = new Matrix<double>(new double[,]
        {
            { 1.0, 2.0, 3.0 },
            { 4.0, 5.0, 6.0 }
        });
        var targetLabels = Vector<double>.FromArray(new double[] { 1.0, 2.0 });

        // Act
        var result = transfer.Transfer(sourceModel, sourceData, targetData, targetLabels);

        // Assert
        Assert.NotNull(result);
    }

    [Fact(Timeout = 120000)]
    public async Task TransferNeuralNetwork_Transfer_LargeDimensionMismatch_HandlesWithMapper()
    {
        // Arrange
        var transfer = new TransferNeuralNetwork<double>();
        var sourceModel = new MockFullModel<double>(featureCount: 2);
        var featureMapper = new LinearFeatureMapper<double>();

        // Source: 2 features, Target: 10 features (5x expansion)
        var sourceData = new Matrix<double>(new double[,]
        {
            { 1.0, 2.0 },
            { 3.0, 4.0 },
            { 5.0, 6.0 }
        });
        var targetData = Matrix<double>.CreateRandom(3, 10, 0, 10);
        var targetLabels = Vector<double>.FromArray(new double[] { 1.0, 2.0, 3.0 });

        transfer.SetFeatureMapper(featureMapper);

        // Act
        var result = transfer.Transfer(sourceModel, sourceData, targetData, targetLabels);

        // Assert
        Assert.NotNull(result);
    }

    #endregion

    #region Mock Classes

    /// <summary>
    /// Mock implementation of IFullModel for testing transfer learning.
    /// </summary>
    // Declares IFeatureAware so the transfer layer can read the source model's feature count
    // (RequiresCrossDomainTransfer checks `is IFeatureAware`). Real regression models implement it
    // via RegressionBase; the mock has the methods and now declares the interface so cross-domain
    // detection (source 3 features vs target 5) actually engages — matching production behavior.
    private class MockFullModel<T> : IFullModel<T, Matrix<T>, Vector<T>>,
        IParameterizable<T, Matrix<T>, Vector<T>>,
        IGradientComputable<T, Matrix<T>, Vector<T>>,
        IFeatureAware
    {
        private readonly int _featureCount;
        private Vector<T> _parameters;
        private HashSet<int> _activeFeatures;
        private readonly INumericOperations<T> _numOps;

        public int TrainCallCount { get; private set; }

        public MockFullModel(int featureCount)
        {
            _featureCount = featureCount;
            _numOps = MathHelper.GetNumericOperations<T>();
            _parameters = new Vector<T>(featureCount);
            _activeFeatures = new HashSet<int>(Enumerable.Range(0, featureCount));
        }

        public void Train(Matrix<T> input, Vector<T> expectedOutput)
        {
            TrainCallCount++;
            // Simple mock training - just store feature count
            _parameters = new Vector<T>(input.Columns);
        }

        /// <summary>Column count of every matrix passed to Predict, to check the feature space it was given.</summary>
        public List<int> PredictColumnCounts { get; } = new List<int>();

        public Vector<T> Predict(Matrix<T> input)
        {
            PredictColumnCounts.Add(input.Columns);
            // Return simple predictions
            var result = new Vector<T>(input.Rows);
            for (int i = 0; i < input.Rows; i++)
            {
                result[i] = _numOps.FromDouble(i + 1.0);
            }
            return result;
        }

        public ModelMetadata<T> GetModelMetadata()
        {
            return new ModelMetadata<T>();
        }

        public IEnumerable<int> GetActiveFeatureIndices()
        {
            return _activeFeatures;
        }

        public void SetActiveFeatureIndices(IEnumerable<int> featureIndices)
        {
            _activeFeatures = new HashSet<int>(featureIndices);
        }

        public bool IsFeatureUsed(int featureIndex)
        {
            return _activeFeatures.Contains(featureIndex);
        }

        public Vector<T> GetParameters()
        {
            return _parameters ?? new Vector<T>(_featureCount);
        }

        public void SetParameters(Vector<T> parameters)
        {
            _parameters = parameters;
        }

        public long ParameterCount => _featureCount;
        public bool SupportsParameterInitialization => ParameterCount > 0;

        public IFullModel<T, Matrix<T>, Vector<T>> WithParameters(Vector<T> parameters)
        {
            var copy = new MockFullModel<T>(_featureCount);
            copy._parameters = parameters;
            return copy;
        }

        public IFullModel<T, Matrix<T>, Vector<T>> DeepCopy()
        {
            var copy = new MockFullModel<T>(_featureCount);
            if (_parameters != null)
            {
                copy._parameters = new Vector<T>(_parameters.Length);
                for (int i = 0; i < _parameters.Length; i++)
                {
                    copy._parameters[i] = _parameters[i];
                }
            }
            copy._activeFeatures = new HashSet<int>(_activeFeatures);
            return copy;
        }

        /// <summary>
        /// Clone delegates to DeepCopy because this mock has no reference-type fields
        /// that would require distinguishing between shallow and deep copies.
        /// Both IFullModel methods are implemented identically for simplicity.
        /// </summary>
        public IFullModel<T, Matrix<T>, Vector<T>> Clone()
        {
            return DeepCopy();
        }

        public byte[] Serialize()
        {
            return Array.Empty<byte>();
        }

        public void Deserialize(byte[] data)
        {
            // No-op for mock
        }

        public void SaveModel(string filePath)
        {
            // No-op for mock
        }

        public void LoadModel(string filePath)
        {
            // No-op for mock
        }

        public void SaveState(Stream stream)
        {
            // No-op for mock
        }

        public void LoadState(Stream stream)
        {
            // No-op for mock
        }

        public Dictionary<string, T> GetFeatureImportance()
        {
            var importance = new Dictionary<string, T>();
            for (int i = 0; i < _featureCount; i++)
            {
                importance[$"Feature_{i}"] = _numOps.FromDouble(1.0 / _featureCount);
            }
            return importance;
        }

        public ILossFunction<T> DefaultLossFunction => new MeanSquaredErrorLoss<T>();

        public Vector<T> ComputeGradients(Matrix<T> input, Vector<T> target, ILossFunction<T>? lossFunction = null)
        {
            return new Vector<T>(_featureCount);
        }

        public void ApplyGradients(Vector<T> gradients, T learningRate)
        {
            // No-op for mock
        }

    public Vector<T> SanitizeParameters(Vector<T> parameters) => parameters;

        public void Dispose() { /* test mock holds no resources */ }
    }

    #endregion
}
