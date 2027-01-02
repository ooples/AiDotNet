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
    /// FBNet: Hardware-Aware Efficient ConvNet Design via Differentiable Neural Architecture Search.
    /// Uses Gumbel-Softmax with hardware latency constraints to find efficient architectures
    /// optimized for specific target devices.
    ///
    /// Reference: "FBNet: Hardware-Aware Efficient ConvNet Design via Differentiable NAS" (CVPR 2019)
    /// </summary>
    /// <typeparam name="T">The numeric type for calculations</typeparam>
    /// <remarks>
    /// <para><b>For Beginners:</b> FBNet (Facebook Net) finds architectures that are both
    /// accurate and fast on specific hardware. It uses differentiable search with real
    /// hardware latency measurements as constraints. Think of it as an architect who designs
    /// buildings that are both beautiful and structurally efficient for a specific site,
    /// rather than designing in the abstract.</para>
    /// </remarks>
    /// <example>
    /// <code>
    /// var searchSpace = new SearchSpaceBase&lt;float&gt;();
    /// var fbnet = new FBNet&lt;float&gt;(searchSpace, targetPlatform: HardwarePlatform.Mobile);
    /// Architecture&lt;float&gt; architecture = fbnet.DeriveArchitecture();
    /// </code>
    /// </example>
    [ModelDomain(ModelDomain.MachineLearning)]
    [ModelCategory(ModelCategory.NeuralNetwork)]
    [ModelCategory(ModelCategory.ConvolutionalNetwork)]
    [ModelCategory(ModelCategory.Optimization)]
    [ModelTask(ModelTask.Classification)]
    [ModelTask(ModelTask.FeatureExtraction)]
    [ModelComplexity(ModelComplexity.High)]
    [ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
    [ResearchPaper("FBNet: Hardware-Aware Efficient ConvNet Design via Differentiable NAS", "https://arxiv.org/abs/1812.03443")]
    public partial class FBNet<T> : NasAutoMLModelBase<T>
    {
        private readonly INumericOperations<T> _ops;
        private readonly SearchSpaceBase<T> _nasSearchSpace;
        private readonly int _numLayers;
        private readonly int _numOperations;
        private readonly Random _random;

        // Architecture parameters (theta in paper)
        private readonly List<Vector<T>> _architectureParams;  // Per-layer operation selection
        private readonly List<Vector<T>> _architectureGradients;

        // Hardware cost model
        private readonly HardwarePlatform _targetPlatform;
        private readonly HardwareCostModel<T> _hardwareCostModel;
        private readonly HardwareConstraints<T> _hardwareConstraints;

        // FBNet-specific parameters
        private readonly double _initialTemperature;
        private T _temperature;
        private readonly T _latencyWeight;
        private readonly int _inputChannels;
        private readonly int _spatialSize;
        private readonly Vector<T> _cachedOpLatency;
        private readonly int _pricedOps;

        /// <inheritdoc />
        protected override INumericOperations<T> NumOps => _ops;
        /// <inheritdoc />
        protected override SearchSpaceBase<T> NasSearchSpace => _nasSearchSpace;
        /// <inheritdoc />
        protected override int NasNumNodes => _numLayers;

        public FBNet(SearchSpaceBase<T> searchSpace, int numLayers = 20,
            HardwarePlatform targetPlatform = HardwarePlatform.Mobile,
            double latencyWeight = 0.2, double initialTemperature = 5.0,
            int inputChannels = 16, int spatialSize = 224)
        {
            _ops = MathHelper.GetNumericOperations<T>();
            _nasSearchSpace = searchSpace;
            _numLayers = numLayers;
            _numOperations = searchSpace.Operations?.Count ?? 5;
            _random = RandomHelper.CreateSeededRandom(42);

            _targetPlatform = targetPlatform;
            _hardwareCostModel = new HardwareCostModel<T>(targetPlatform);
            _latencyWeight = _ops.FromDouble(latencyWeight);
            _initialTemperature = initialTemperature;
            _temperature = _ops.FromDouble(initialTemperature);
            _inputChannels = inputChannels;
            _spatialSize = spatialSize;

            var operations = _nasSearchSpace.Operations;
            _pricedOps = operations == null ? 0 : Math.Min(_numOperations, operations.Count);
            if (operations == null || _pricedOps == 0)
            {
                _cachedOpLatency = new Vector<T>(0);
            }
            else
            {
                var lat = new T[_pricedOps];
                for (int op = 0; op < _pricedOps; op++)
                {
                    lat[op] = _hardwareCostModel.EstimateOperationCost(operations[op], _inputChannels, _inputChannels, _spatialSize).Latency;
                }
                _cachedOpLatency = new Vector<T>(lat);
            }

            // Default hardware constraints (can be customized)
            _hardwareConstraints = new HardwareConstraints<T>
            {
                MaxLatency = 100.0,  // 100ms
                MaxMemory = 100.0,   // 100MB
                MaxEnergy = 500.0    // 500mJ
            };

            // Initialize architecture parameters (one per layer)
            _architectureParams = new List<Vector<T>>();
            _architectureGradients = new List<Vector<T>>();
            var engine = AiDotNetEngine.Current;

            for (int i = 0; i < _numLayers; i++)
            {
                Vector<T> theta;
                if (_numOperations > 0)
                {
                    var raw = new double[_numOperations];
                    for (int j = 0; j < raw.Length; j++)
                    {
                        raw[j] = (_random.NextDouble() - 0.5) * 0.2;
                    }
                    theta = engine.TensorCast<double, T>(new Tensor<double>(raw, new[] { _numOperations })).ToVector();
                }
                else
                {
                    theta = new Vector<T>(0);
                }
                _architectureParams.Add(theta);
                _architectureGradients.Add(new Vector<T>(_numOperations));
            }
        }

        /// <summary>
        /// Applies Gumbel-Softmax to layer-wise architecture parameters
        /// </summary>
        public Vector<T> GumbelSoftmax(Vector<T> theta, bool hard = false)
        {
            return NasSamplingHelper.GumbelSoftmax(theta, _temperature, _ops, _random, hard);
        }

        /// <summary>
        /// Computes the expected latency cost for the entire architecture
        /// </summary>
        public T ComputeExpectedLatency()
        {
            T totalLatency = _ops.Zero;
            int pricedOps = _pricedOps;
            var opLatency = _cachedOpLatency;

            var engine = AiDotNetEngine.Current;
            for (int layerIdx = 0; layerIdx < _numLayers; layerIdx++)
            {
                // LAT(a) = sum_l sum_i m_l,i * LAT(b_l,i) with Gumbel-softmax masks m (FBNet, Eq. 4). Every layer
                // still draws its mask in order, so the seeded noise stream is unchanged.
                var probs = GumbelSoftmax(_architectureParams[layerIdx], hard: false);
                if (pricedOps > 0)
                {
                    var slice = pricedOps == probs.Length ? probs : probs.GetSubVector(0, pricedOps);
                    totalLatency = _ops.Add(totalLatency, engine.DotProduct(slice, opLatency));
                }
            }

            return totalLatency;
        }

        /// <summary>
        /// Computes the FBNet loss CE * alpha * log(LAT)^beta (Wu et al. 2019, Sec. 3.2), with alpha the latency
        /// weight (paper default 0.2) and beta <see cref="LatencyExponent"/> (paper default 0.6). LAT is the expected
        /// latency in milliseconds, as in the paper's lookup table. The paper never defines LAT &lt;= 1, where
        /// log(LAT) &lt;= 0 and log(LAT)^beta is zero or undefined for fractional beta; only that domain is guarded,
        /// by clamping LAT to at least 1 + 1e-6 before the log. Above that the loss is exactly the paper's.
        /// A latency weight of 0 disables the latency term: the loss is then exactly CE. (Taken literally, Eq. 2
        /// would give CE * 0 = 0 for every architecture, which removes the task loss and every gradient through
        /// it, so 0 is treated as "ignore latency", the meaning it has for an additive latency penalty.)
        /// </summary>
        public T ComputeTotalLoss(T taskLoss)
        {
            if (_ops.Equals(_latencyWeight, _ops.Zero))
            {
                return taskLoss;
            }

            T latency = ComputeExpectedLatency();

            T minLatency = _ops.FromDouble(MinLatencyMs);
            T logLatency = _ops.Log(_ops.GreaterThan(latency, minLatency) ? latency : minLatency);

            // FBNet (Wu et al. 2019, Eq. 2, Sec. 3.2): L(a, w_a) = CE(a, w_a) * alpha * log(LAT(a))^beta. The latency term
            // scales the task loss multiplicatively; alpha is the latency weight and beta the latency exponent.
            T latencyFactor = _ops.Multiply(_latencyWeight, _ops.Power(logLatency, _ops.FromDouble(LatencyExponent)));
            return _ops.Multiply(taskLoss, latencyFactor);
        }

        /// <summary>
        /// Gets or sets the exponent beta of the latency term in the FBNet loss CE * alpha * log(LAT)^beta
        /// (default 0.6, the paper's value).
        /// </summary>
        public double LatencyExponent { get; set; } = 0.6;

        // Lower bound on LAT (ms) so log(LAT) > 0; the paper's loss is undefined at LAT <= 1.
        private const double MinLatencyMs = 1.0 + 1e-6;

        /// <summary>
        /// Derives the discrete architecture by selecting the operation with highest probability
        /// </summary>
        public Architecture<T> DeriveArchitecture()
        {
            var architecture = new Architecture<T>();

            for (int layerIdx = 0; layerIdx < _numLayers; layerIdx++)
            {
                int selectedOp = NasSamplingHelper.ArgMax(_architectureParams[layerIdx]);

                if (_nasSearchSpace.Operations != null && selectedOp < _nasSearchSpace.Operations.Count)
                {
                    var operation = _nasSearchSpace.Operations[selectedOp];
                    // In FBNet, each layer is a node connecting to the previous layer
                    architecture.AddOperation(layerIdx + 1, layerIdx, operation);
                }
            }

            return architecture;
        }

        /// <summary>
        /// Checks if the derived architecture meets hardware constraints
        /// </summary>
        public bool MeetsConstraints()
        {
            var architecture = DeriveArchitecture();
            return _hardwareCostModel.MeetsConstraints(architecture, _hardwareConstraints, _inputChannels, _spatialSize);
        }

        /// <summary>
        /// Gets the final architecture's hardware cost breakdown
        /// </summary>
        public HardwareCost<T> GetArchitectureCost()
        {
            var architecture = DeriveArchitecture();
            return _hardwareCostModel.EstimateArchitectureCost(architecture, _inputChannels, _spatialSize);
        }

        /// <summary>
        /// Anneals the temperature during training
        /// </summary>
        public void AnnealTemperature(int currentEpoch, int maxEpochs)
        {
            // Exponential decay from initial temperature to near 0
            double ratio = (double)currentEpoch / maxEpochs;
            double newTemp = _initialTemperature * Math.Pow(0.1, ratio);
            _temperature = _ops.FromDouble(Math.Max(newTemp, 0.1));
        }

        /// <summary>
        /// Sets hardware constraints for the search
        /// </summary>
        public void SetConstraints(HardwareConstraints<T> constraints)
        {
            if (constraints.MaxLatency != null)
                _hardwareConstraints.MaxLatency = constraints.MaxLatency;
            if (constraints.MaxMemory != null)
                _hardwareConstraints.MaxMemory = constraints.MaxMemory;
            if (constraints.MaxEnergy != null)
                _hardwareConstraints.MaxEnergy = constraints.MaxEnergy;
        }

        /// <summary>
        /// Gets architecture parameters for optimization
        /// </summary>
        public List<Vector<T>> GetArchitectureParameters() => _architectureParams;

        /// <summary>
        /// Gets architecture gradients
        /// </summary>
        public List<Vector<T>> GetArchitectureGradients() => _architectureGradients;

        /// <summary>
        /// Gets current temperature
        /// </summary>
        public T GetTemperature() => _temperature;

        /// <summary>
        /// Settings of the bilevel search. The architecture optimizer follows FBNet (Wu et al. 2019, Sec. 4.1):
        /// Adam with learning rate 0.01 and weight decay 5e-4.
        /// </summary>
        internal NasGateSearchSettings SearchSettings { get; } = new NasGateSearchSettings
        {
            ArchitectureLearningRate = 0.01,
            ArchitectureBeta1 = 0.9,
            ArchitectureWeightDecay = 5e-4,
        };

        /// <inheritdoc />
        /// <remarks>
        /// FBNet (Wu et al. 2019, Sec. 3.3): a layer-wise supernet (layer l reads layer l - 1) whose layer output is
        /// the Gumbel-softmax-weighted sum of its candidate blocks, m_l = softmax((theta_l + g_l) / tau) (Eq. 5).
        /// The weights are trained on training batches with the task loss, theta on validation batches with the
        /// latency-aware loss CE * alpha * log(LAT)^beta, LAT = sum_l sum_i m_l,i LAT(b_l,i) (Eq. 2 and 4), and tau
        /// is annealed from its initial value. The blocks are priced by the hardware cost model at the data's
        /// feature width.
        /// </remarks>
        protected override Architecture<T> SearchArchitecture(
            Tensor<T> inputs,
            Tensor<T> targets,
            Tensor<T> validationInputs,
            Tensor<T> validationTargets,
            TimeSpan timeLimit,
            CancellationToken cancellationToken)
        {
            var search = new GatedSupernetSearch<T>(_nasSearchSpace, _numLayers,
                _architectureParams.Select(theta => theta.AsWritableMemory()).ToList(),
                _architectureGradients.Select(gradient => gradient.AsWritableMemory()).ToList(),
                _architectureParams.Select(theta => new[] { 1, theta.Length }).ToList(),
                _random, SearchSettings);

            var engine = AiDotNetEngine.Current;
            var latValues = new T[_numOperations];
            if (_pricedOps > 0)
            {
                _cachedOpLatency.AsSpan().Slice(0, _pricedOps).CopyTo(latValues);
            }
            for (int op = _pricedOps; op < _numOperations; op++)
            {
                latValues[op] = _ops.Zero;
            }
            var latency = new Tensor<T>(latValues, new[] { 1, _numOperations });

            // Layer l only reads node l (the previous layer's output); its other incoming edges stay switched off.
            var active = new List<bool[,]>(_numLayers);
            var zeroPrefixes = new Tensor<T>?[_numLayers];
            for (int layer = 0; layer < _numLayers; layer++)
            {
                var mask = new bool[layer + 1, _numOperations];
                for (int op = 0; op < _numOperations; op++)
                    mask[layer, op] = true;
                active.Add(mask);
                if (layer > 0)
                {
                    zeroPrefixes[layer] = new Tensor<T>(new[] { layer, _numOperations });
                }
            }

            var softMasks = new List<Tensor<T>>(_numLayers);
            var scalarShape = new[] { 1 };
            var concatPair = new Tensor<T>[2];
            var minLatency = _ops.FromDouble(MinLatencyMs);
            var latencyExp = _ops.FromDouble(LatencyExponent);

            NasGateSample<T> Sample(IReadOnlyList<Tensor<T>> views, bool architectureStep, double progress)
            {
                _temperature = _ops.FromDouble(Math.Max(_initialTemperature * Math.Pow(0.1, progress), 0.1));
                softMasks.Clear();
                var gates = new List<Tensor<T>>(views.Count);
                for (int layer = 0; layer < views.Count; layer++)
                {
                    var view = views[layer];
                    var noise = GatedSupernetSearch<T>.GumbelNoise(view.Shape.ToArray(), _random);
                    var soft = engine.Softmax(engine.TensorDivideScalar(engine.TensorAdd(view, noise), _temperature), axis: 1);
                    softMasks.Add(soft);
                    if (layer == 0)
                    {
                        gates.Add(soft);
                    }
                    else
                    {
                        concatPair[0] = zeroPrefixes[layer] ?? new Tensor<T>(new[] { layer, _numOperations });
                        concatPair[1] = soft;
                        gates.Add(engine.TensorConcatenate(concatPair, axis: 0));
                    }
                }

                return new NasGateSample<T>(gates, active);
            }

            Tensor<T> ArchitectureLoss(Tensor<T> taskLoss, IReadOnlyList<Tensor<T>> views, NasGateSample<T> sample)
            {
                var loss = engine.Reshape(taskLoss, scalarShape);
                if (_ops.Equals(_latencyWeight, _ops.Zero))
                    return loss;

                Tensor<T>? total = null;
                for (int i = 0; i < softMasks.Count; i++)
                {
                    var layerLatency = engine.Reshape(
                        engine.ReduceSum(engine.TensorMultiply(softMasks[i], latency), null, keepDims: false), scalarShape);
                    total = total is null ? layerLatency : engine.TensorAdd(total, layerLatency);
                }

                if (total is null)
                    return loss;

                // CE * alpha * log(LAT)^beta, with LAT kept above 1 ms so that log(LAT) > 0.
                var logLatency = engine.TensorLog(engine.TensorClamp(total, minLatency, _ops.MaxValue));
                var factor = engine.TensorMultiplyScalar(
                    engine.TensorExp(engine.TensorMultiplyScalar(engine.TensorLog(logLatency), latencyExp)),
                    _latencyWeight);
                return engine.TensorMultiply(loss, factor);
            }

            search.Run(inputs, targets, validationInputs, validationTargets, timeLimit, cancellationToken, Sample,
                ArchitectureLoss);
            return DeriveArchitecture();
        }
    }
}
