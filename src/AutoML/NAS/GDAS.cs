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
    /// Gradient-based Differentiable Architecture Search with Gumbel-Softmax sampling.
    /// GDAS uses Gumbel-Softmax to make the architecture search fully differentiable
    /// while maintaining discrete selection during forward pass.
    ///
    /// Reference: "Searching for A Robust Neural Architecture in Four GPU Hours" (CVPR 2019)
    /// </summary>
    /// <typeparam name="T">The numeric type for calculations</typeparam>
    /// <remarks>
    /// <para><b>For Beginners:</b> GDAS finds good neural network architectures in just
    /// 4 GPU hours using Gumbel-Softmax sampling. This technique makes discrete architecture
    /// choices (which layer type to use) differentiable, so gradient descent can optimize
    /// them directly. Think of it as using calculus to navigate a menu of design choices
    /// rather than trying them all one by one.</para>
    /// </remarks>
    /// <example>
    /// <code>
    /// var searchSpace = new SearchSpaceBase&lt;float&gt;();
    /// var gdas = new GDAS&lt;float&gt;(searchSpace, numNodes: 4);
    /// Architecture&lt;float&gt; architecture = gdas.DeriveArchitecture();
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
    [ResearchPaper("Searching for A Robust Neural Architecture in Four GPU Hours", "https://arxiv.org/abs/1910.04465")]
    public partial class GDAS<T> : NasAutoMLModelBase<T>
    {
        private readonly INumericOperations<T> _ops;
        private readonly SearchSpaceBase<T> _nasSearchSpace;
        private readonly int _numNodes;
        private readonly int _numOperations;
        private readonly Random _random;

        // Architecture parameters
        private readonly List<Matrix<T>> _architectureParams;
        private readonly List<Matrix<T>> _architectureGradients;

        // Gumbel-Softmax temperature (annealed during training)
        private T _temperature;
        private readonly T _initialTemperature;
        private readonly T _finalTemperature;

        /// <inheritdoc />
        protected override INumericOperations<T> NumOps => _ops;
        /// <inheritdoc />
        protected override SearchSpaceBase<T> NasSearchSpace => _nasSearchSpace;
        /// <inheritdoc />
        protected override int NasNumNodes => _numNodes;

        public GDAS(SearchSpaceBase<T> searchSpace, int numNodes = 4,
            double initialTemperature = 5.0, double finalTemperature = 0.1)
        {
            _ops = MathHelper.GetNumericOperations<T>();
            _nasSearchSpace = searchSpace;
            _numNodes = numNodes;
            _numOperations = searchSpace.Operations?.Count ?? 5;
            _random = RandomHelper.CreateSeededRandom(42);

            _initialTemperature = _ops.FromDouble(initialTemperature);
            _finalTemperature = _ops.FromDouble(finalTemperature);
            _temperature = _initialTemperature;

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
        /// Applies Gumbel-Softmax sampling to architecture parameters.
        /// This makes the discrete sampling operation differentiable.
        /// </summary>
        public Matrix<T> GumbelSoftmax(Matrix<T> alpha, bool hard = false)
        {
            return NasSamplingHelper.GumbelSoftmaxRows(alpha, _temperature, _ops, _random, hard);
        }

        /// <summary>
        /// Anneals the Gumbel-Softmax temperature during training
        /// </summary>
        public void AnnealTemperature(int currentEpoch, int maxEpochs)
        {
            // Exponential annealing
            double ratio = (double)currentEpoch / maxEpochs;
            double tempValue = Convert.ToDouble(_initialTemperature) *
                Math.Pow(Convert.ToDouble(_finalTemperature) / Convert.ToDouble(_initialTemperature), ratio);
            _temperature = _ops.FromDouble(tempValue);
        }

        /// <summary>
        /// Derives the discrete architecture from the learned distribution: each edge takes its most probable
        /// operation other than the zero operation (argmax of softmax(alpha) over the non-zero operations) and each
        /// node keeps its two strongest incoming edges, as in GDAS (Dong and Yang 2019, Sec. 3.3, following DARTS).
        /// Gumbel sampling is only used during the search.
        /// </summary>
        public Architecture<T> DeriveArchitecture()
            => GatedSupernetSearch<T>.DeriveTopEdges(_nasSearchSpace, _architectureParams, edgesPerNode: 2);

        /// <summary>
        /// Gets architecture parameters for optimization
        /// </summary>
        public List<Matrix<T>> GetArchitectureParameters() => _architectureParams;

        /// <summary>
        /// Gets architecture gradients
        /// </summary>
        public List<Matrix<T>> GetArchitectureGradients() => _architectureGradients;

        /// <summary>
        /// Gets current temperature
        /// </summary>
        public T GetTemperature() => _temperature;

        /// <summary>
        /// Settings of the bilevel search. The architecture optimizer follows GDAS (Dong and Yang 2019, Sec. 4.1):
        /// Adam with learning rate 3e-4, betas (0.5, 0.999) and weight decay 1e-3.
        /// </summary>
        internal NasGateSearchSettings SearchSettings { get; } = new NasGateSearchSettings();

        /// <inheritdoc />
        /// <remarks>
        /// GDAS (Dong and Yang 2019, Sec. 3.2): every step samples, for each edge, one operation by the Gumbel-max
        /// trick, h = one_hot(argmax(alpha + g)), and evaluates only that operation. The forward pass uses the hard
        /// one-hot gate, the backward pass the gradient of the Gumbel-softmax relaxation softmax((alpha + g) / tau)
        /// (straight-through: h + y - detach(y), Eq. 5). The architecture is updated on validation batches, the
        /// weights on training batches, and tau is annealed exponentially from the initial to the final temperature.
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

            double initial = _ops.ToDouble(_initialTemperature);
            double final = _ops.ToDouble(_finalTemperature);
            var engine = AiDotNetEngine.Current;

            NasGateSample<T> Sample(IReadOnlyList<Tensor<T>> views, bool architectureStep, double progress)
            {
                _temperature = _ops.FromDouble(initial * Math.Pow(final / initial, progress));
                var gates = new List<Tensor<T>>(views.Count);
                var active = new List<bool[,]>(views.Count);
                foreach (var view in views)
                {
                    var noise = GatedSupernetSearch<T>.GumbelNoise(view.Shape.ToArray(), _random);
                    var soft = engine.Softmax(engine.TensorDivideScalar(engine.TensorAdd(view, noise), _temperature), axis: 1);
                    var softConstant = GatedSupernetSearch<T>.Constant(soft);
                    var hard = GatedSupernetSearch<T>.OneHotArgMax(softConstant, out int[] chosen);
                    gates.Add(GatedSupernetSearch<T>.StraightThrough(hard, soft, softConstant));
                    active.Add(GatedSupernetSearch<T>.ChosenOnly(chosen, view.Shape[1]));
                }

                return new NasGateSample<T>(gates, active);
            }

            search.Run(inputs, targets, validationInputs, validationTargets, timeLimit, cancellationToken, Sample, null);
            return DeriveArchitecture();
        }
    }
}
