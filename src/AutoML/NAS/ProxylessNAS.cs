using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Attributes;
using AiDotNet.AutoML.SearchSpace;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;

namespace AiDotNet.AutoML.NAS
{
    /// <summary>
    /// ProxylessNAS: Direct Neural Architecture Search on Target Task and Hardware.
    /// Uses path binarization and latency-aware loss to search directly on the target device
    /// without requiring a proxy task or separate hardware lookup tables.
    ///
    /// Reference: "ProxylessNAS: Direct Neural Architecture Search on Target Task and Hardware" (ICLR 2019)
    /// </summary>
    /// <typeparam name="T">The numeric type for calculations</typeparam>
    /// <remarks>
    /// <para><b>For Beginners:</b> ProxylessNAS searches for architectures directly on the
    /// target task and hardware, eliminating the need for proxy tasks. Most NAS methods
    /// search on small datasets then transfer, but ProxylessNAS searches on the full task.
    /// Think of it as test-driving cars on the actual roads you will drive rather than a
    /// parking lot. It uses path binarization to keep memory usage manageable.</para>
    /// </remarks>
    /// <example>
    /// <code>
    /// var searchSpace = new SearchSpaceBase&lt;float&gt;();
    /// var nas = new ProxylessNAS&lt;float&gt;(searchSpace, numNodes: 4, targetPlatform: HardwarePlatform.Mobile);
    /// Architecture&lt;float&gt; architecture = nas.DeriveArchitecture();
    /// HardwareCost&lt;float&gt; cost = nas.EstimateArchitectureCost(inputChannels: 32, spatialSize: 224);
    /// </code>
    /// </example>
    [ModelMetadataExempt]
    [ModelDomain(ModelDomain.MachineLearning)]
    [ModelCategory(ModelCategory.NeuralNetwork)]
    [ModelCategory(ModelCategory.Optimization)]
    [ModelTask(ModelTask.Classification)]
    [ModelTask(ModelTask.FeatureExtraction)]
    [ModelComplexity(ModelComplexity.High)]
    [ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
    [ResearchPaper("ProxylessNAS: Direct Neural Architecture Search on Target Task and Hardware", "https://arxiv.org/abs/1812.00332")]
    public partial class ProxylessNAS<T> : NasAutoMLModelBase<T>
    {
        private readonly INumericOperations<T> _ops;
        private readonly SearchSpaceBase<T> _nasSearchSpace;
        private readonly int _numNodes;
        private readonly int _numOperations;
        private readonly Random _random;

        // Architecture parameters (path weights)
        private readonly List<Matrix<T>> _architectureParams;
        private readonly List<Matrix<T>> _architectureGradients;

        // Hardware cost model for latency-aware optimization
        private readonly HardwarePlatform _targetPlatform;
        private readonly HardwareCostModel<T> _hardwareCostModel;
        private readonly T _latencyWeight;

        // Path binarization parameters
        private readonly bool _useBinarization;
        private T _binarizationTemperature;

        /// <inheritdoc />
        protected override INumericOperations<T> NumOps => _ops;
        /// <inheritdoc />
        protected override SearchSpaceBase<T> NasSearchSpace => _nasSearchSpace;
        /// <inheritdoc />
        protected override int NasNumNodes => _numNodes;

        public ProxylessNAS(SearchSpaceBase<T> searchSpace, int numNodes = 4,
            HardwarePlatform targetPlatform = HardwarePlatform.Mobile,
            double latencyWeight = 0.1, bool useBinarization = true)
        {
            _ops = MathHelper.GetNumericOperations<T>();
            _nasSearchSpace = searchSpace;
            _numNodes = numNodes;
            _numOperations = searchSpace.Operations?.Count ?? 5;
            _random = RandomHelper.CreateSeededRandom(42);

            _targetPlatform = targetPlatform;
            _hardwareCostModel = new HardwareCostModel<T>(targetPlatform);
            _latencyWeight = _ops.FromDouble(latencyWeight);
            _useBinarization = useBinarization;
            _binarizationTemperature = _ops.FromDouble(1.0);

            // Initialize architecture parameters
            _architectureParams = new List<Matrix<T>>();
            _architectureGradients = new List<Matrix<T>>();
            var engine = AiDotNetEngine.Current;

            for (int i = 0; i < _numNodes; i++)
            {
                int rows = i + 1;
                Matrix<T> alpha;
                if (_numOperations > 0)
                {
                    var raw = new double[rows * _numOperations];
                    for (int idx = 0; idx < raw.Length; idx++)
                    {
                        raw[idx] = (_random.NextDouble() - 0.5) * 0.2;
                    }
                    alpha = engine.TensorCast<double, T>(new Tensor<double>(raw, new[] { rows, _numOperations })).ToMatrix();
                }
                else
                {
                    alpha = new Matrix<T>(rows, 0);
                }
                _architectureParams.Add(alpha);
                _architectureGradients.Add(new Matrix<T>(rows, _numOperations));
            }
        }

        /// <summary>
        /// Applies path binarization for memory-efficient single-path sampling.
        /// Only one operation is active at a time during forward pass.
        /// </summary>
        public Matrix<T> BinarizePaths(Matrix<T> alpha)
        {
            if (!_useBinarization)
                return NasSamplingHelper.SoftmaxRowsWithTemperature(alpha, _binarizationTemperature, _ops);

            int rows = alpha.Rows;
            int cols = alpha.Columns;
            if (rows == 0 || cols == 0)
                return new Matrix<T>(rows, cols);

            var engine = AiDotNetEngine.Current;
            var probabilities = NasSamplingHelper.SoftmaxRowsWithTemperature(alpha, _binarizationTemperature, _ops);
            var probSpan = engine.TensorCast<T, double>(Tensor<T>.FromMatrix(probabilities)).AsSpan();
            var binaryData = new double[rows * cols];

            for (int row = 0; row < rows; row++)
            {
                // Sample one path based on probabilities (binarization)
                double rand = _random.NextDouble();
                double cumulative = 0.0;
                int selectedPath = 0;
                int rowOffset = row * cols;

                for (int col = 0; col < cols; col++)
                {
                    cumulative += probSpan[rowOffset + col];
                    if (rand <= cumulative)
                    {
                        selectedPath = col;
                        break;
                    }
                }

                // Binary encoding: only selected path is 1, others are 0
                binaryData[rowOffset + selectedPath] = 1.0;
            }

            return engine.TensorCast<double, T>(new Tensor<double>(binaryData, new[] { rows, cols })).ToMatrix();
        }

        /// <summary>
        /// Computes the expected latency cost of the architecture
        /// </summary>
        public T ComputeExpectedLatency(int inputChannels, int spatialSize)
        {
            T totalLatency = _ops.Zero;
            var operations = _nasSearchSpace.Operations;
            if (operations == null)
            {
                return totalLatency;
            }

            // E[latency] = sum over edges and operations of p(op) * latency(op) (ProxylessNAS, Eq. 5). The operation
            // latency does not depend on the edge, so the per-edge probabilities are summed first.
            int pricedOps = Math.Min(_numOperations, operations.Count);
            if (pricedOps == 0)
            {
                return totalLatency;
            }

            var opLatency = new Vector<T>(operations.Take(pricedOps)
                .Select(op => _hardwareCostModel.EstimateOperationCost(op, inputChannels, inputChannels, spatialSize).Latency));

            var engine = AiDotNetEngine.Current;
            for (int nodeIdx = 0; nodeIdx < _numNodes; nodeIdx++)
            {
                var probs = NasSamplingHelper.SoftmaxRowsWithTemperature(_architectureParams[nodeIdx], _binarizationTemperature, _ops);
                var opMass = engine.ReduceSum(Tensor<T>.FromMatrix(probs), new[] { 0 }, false).ToVector();
                totalLatency = _ops.Add(totalLatency, engine.DotProduct(opMass.GetSubVector(0, pricedOps), opLatency));
            }

            return totalLatency;
        }

        /// <summary>
        /// Computes the total loss including task loss and latency regularization
        /// </summary>
        public T ComputeTotalLoss(T taskLoss, int inputChannels, int spatialSize)
        {
            T latencyLoss = ComputeExpectedLatency(inputChannels, spatialSize);
            return _ops.Add(taskLoss, _ops.Multiply(_latencyWeight, latencyLoss));
        }

        /// <summary>
        /// Derives the final discrete architecture: each edge takes its most probable operation other than the zero
        /// operation and each node keeps its two strongest incoming edges (ProxylessNAS keeps the highest-probability
        /// path, following DARTS' cell derivation).
        /// </summary>
        public Architecture<T> DeriveArchitecture()
            => GatedSupernetSearch<T>.DeriveTopEdges(_nasSearchSpace, _architectureParams, edgesPerNode: 2,
                temperature: _ops.ToDouble(_binarizationTemperature));

        /// <summary>
        /// Estimates the final architecture's hardware cost
        /// </summary>
        public HardwareCost<T> EstimateArchitectureCost(int inputChannels, int spatialSize)
        {
            var architecture = DeriveArchitecture();
            return _hardwareCostModel.EstimateArchitectureCost(architecture, inputChannels, spatialSize);
        }

        /// <summary>
        /// Gets architecture parameters for optimization
        /// </summary>
        public List<Matrix<T>> GetArchitectureParameters() => _architectureParams;

        /// <summary>
        /// Gets architecture gradients
        /// </summary>
        public List<Matrix<T>> GetArchitectureGradients() => _architectureGradients;

        /// <summary>
        /// Sets the binarization temperature
        /// </summary>
        public void SetBinarizationTemperature(double temperature)
        {
            _binarizationTemperature = _ops.FromDouble(temperature);
        }

        /// <summary>
        /// Settings of the bilevel search. The architecture optimizer follows ProxylessNAS (Cai et al. 2019,
        /// Appendix): Adam with learning rate 1e-3 and betas (0, 0.999).
        /// </summary>
        internal NasGateSearchSettings SearchSettings { get; } = new NasGateSearchSettings
        {
            ArchitectureLearningRate = 1e-3,
            ArchitectureBeta1 = 0.0,
            ArchitectureWeightDecay = 0.0,
        };

        /// <inheritdoc />
        /// <remarks>
        /// ProxylessNAS (Cai et al. 2019, Sec. 3.2): binarized paths. Every step samples, for each edge, one path
        /// from p = softmax(alpha / temperature) (by the Gumbel-max trick) and the binary gate g = one_hot(sample).
        /// The weight step evaluates only the sampled path. The architecture step uses the BinaryConnect gradient
        /// dL/dalpha_i = sum_j dL/dg_j p_j (delta_ij - p_i) (Eq. 4), i.e. the straight-through gate g + p - detach(p)
        /// with every path's output available, and adds the expected-latency regularizer
        /// latencyWeight * sum_edges sum_ops p * LAT(op) (Eq. 5 and 6). Without binarization the gates are p itself.
        /// </remarks>
        protected override Architecture<T> SearchArchitecture(
            Tensor<T> inputs,
            Tensor<T> targets,
            Tensor<T> validationInputs,
            Tensor<T> validationTargets,
            TimeSpan timeLimit,
            CancellationToken cancellationToken)
        {
            var search = new GatedSupernetSearch<T>(_nasSearchSpace, _numNodes,
                _architectureParams.Select(alpha => alpha.AsWritableMemory()).ToList(),
                _architectureGradients.Select(gradient => gradient.AsWritableMemory()).ToList(),
                _architectureParams.Select(alpha => new[] { alpha.Rows, alpha.Columns }).ToList(),
                _random, SearchSettings);

            var engine = AiDotNetEngine.Current;
            int channels = inputs.Rank >= 2 ? inputs.Shape[inputs.Rank - 1] : 1;
            var operationNames = AiDotNet.NeuralNetworks.SuperNet<T>.OperationNamesOf(_nasSearchSpace);
            int columns = _architectureParams.Count == 0 ? operationNames.Count : _architectureParams[0].Columns;
            var latency = new Vector<T>(Enumerable.Range(0, columns).Select(op => op < operationNames.Count
                ? _hardwareCostModel.EstimateOperationCost(operationNames[op], channels, channels, 1).Latency
                : _ops.Zero)).AsTensor();

            Tensor<T> Probabilities(Tensor<T> view)
                => engine.Softmax(engine.TensorDivideScalar(view, _binarizationTemperature), axis: 1);

            NasGateSample<T> Sample(IReadOnlyList<Tensor<T>> views, bool architectureStep, double progress)
            {
                var gates = new List<Tensor<T>>(views.Count);
                if (!_useBinarization)
                {
                    foreach (var view in views)
                        gates.Add(Probabilities(view));
                    return new NasGateSample<T>(gates, null);
                }

                var active = new List<bool[,]>(views.Count);
                foreach (var view in views)
                {
                    var p = Probabilities(view);
                    var pConstant = GatedSupernetSearch<T>.Constant(p);
                    var noise = GatedSupernetSearch<T>.GumbelNoise(view.Shape.ToArray(), _random);
                    var hard = GatedSupernetSearch<T>.OneHotArgMax(
                        engine.TensorAdd(GatedSupernetSearch<T>.Constant(
                            engine.TensorDivideScalar(view, _binarizationTemperature)), noise), out int[] chosen);
                    gates.Add(architectureStep ? GatedSupernetSearch<T>.StraightThrough(hard, p, pConstant) : hard);
                    active.Add(GatedSupernetSearch<T>.ChosenOnly(chosen, view.Shape[1]));
                }

                // The architecture step needs every path's output for the BinaryConnect gradient.
                return new NasGateSample<T>(gates, architectureStep ? null : active);
            }

            Tensor<T> ArchitectureLoss(Tensor<T> taskLoss, IReadOnlyList<Tensor<T>> views, NasGateSample<T> sample)
            {
                var loss = engine.Reshape(taskLoss, new[] { 1 });
                if (_ops.Equals(_latencyWeight, _ops.Zero))
                    return loss;

                foreach (var view in views)
                {
                    var opMass = engine.ReduceSum(Probabilities(view), new[] { 0 }, false);
                    var expected = engine.ReduceSum(engine.TensorMultiply(opMass, latency), null, keepDims: false);
                    loss = engine.TensorAdd(loss,
                        engine.TensorMultiplyScalar(engine.Reshape(expected, new[] { 1 }), _latencyWeight));
                }

                return loss;
            }

            search.Run(inputs, targets, validationInputs, validationTargets, timeLimit, cancellationToken, Sample,
                ArchitectureLoss);
            return DeriveArchitecture();
        }
    }
}
