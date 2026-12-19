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
    /// Once-for-All (OFA) Networks: Train Once, Specialize for Anything.
    /// Trains a single large network that supports diverse architectural configurations,
    /// enabling instant specialization to different hardware platforms without retraining.
    ///
    /// Reference: "Once-for-All: Train One Network and Specialize it for Efficient Deployment" (ICLR 2020)
    /// </summary>
    /// <typeparam name="T">The numeric type for calculations</typeparam>
    /// <remarks>
    /// <para><b>For Beginners:</b> Once-for-All trains a single super-network that can be
    /// instantly adapted to any device without retraining. After one training session, you
    /// can extract optimized networks for phones, tablets, or servers. Think of it like a
    /// universal clothing pattern that can be tailored to any size without starting over.
    /// This saves enormous compute compared to training separate models per device.</para>
    /// </remarks>
    /// <example>
    /// <code>
    /// var searchSpace = new SearchSpaceBase&lt;float&gt;();
    /// var ofa = new OnceForAll&lt;float&gt;(searchSpace);
    /// SubNetworkConfig subNet = ofa.SampleSubNetwork();
    /// </code>
    /// </example>
    [ModelDomain(ModelDomain.MachineLearning)]
    [ModelCategory(ModelCategory.NeuralNetwork)]
    [ModelCategory(ModelCategory.Optimization)]
    [ModelTask(ModelTask.Classification)]
    [ModelTask(ModelTask.FeatureExtraction)]
    [ModelComplexity(ModelComplexity.VeryHigh)]
    [ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
    [ResearchPaper("Once-for-All: Train One Network and Specialize it for Efficient Deployment", "https://arxiv.org/abs/1908.09791")]
    public partial class OnceForAll<T> : NasAutoMLModelBase<T>
    {
        private readonly INumericOperations<T> _ops;
        private readonly SearchSpaceBase<T> _nasSearchSpace;
        private readonly Random _random;

        // Elastic dimensions for OFA
        private readonly List<int> _elasticDepths;      // Number of layers
        private readonly List<double> _elasticWidths;      // Channel multipliers
        private readonly List<int> _elasticKernelSizes; // Kernel sizes (3, 5, 7)
        private readonly List<int> _elasticExpansionRatios; // Expansion ratios for inverted residuals

        // Shared weights for all sub-networks
        private readonly Dictionary<string, Matrix<T>> _sharedWeights;
        private readonly Dictionary<string, Matrix<T>> _sharedGradients;

        // Progressive shrinking schedule
        private int _currentTrainingStage;
        private readonly int _totalTrainingStages;

        // Hardware cost model for specialization
        private readonly HardwareCostModel<T> _hardwareCostModel;

        /// <inheritdoc />
        protected override INumericOperations<T> NumOps => _ops;
        /// <inheritdoc />
        protected override SearchSpaceBase<T> NasSearchSpace => _nasSearchSpace;
        /// <inheritdoc />
        protected override int NasNumNodes => Math.Max(_nasSearchSpace.MaxNodes, _elasticDepths.Max());

        public OnceForAll(SearchSpaceBase<T> searchSpace,
            List<int>? elasticDepths = null,
            List<double>? elasticWidths = null,
            List<int>? elasticKernelSizes = null,
            List<int>? elasticExpansionRatios = null)
        {
            _ops = MathHelper.GetNumericOperations<T>();
            _nasSearchSpace = searchSpace;
            _random = RandomHelper.CreateSeededRandom(42);

            // Default elastic dimensions
            _elasticDepths = elasticDepths ?? new List<int> { 2, 3, 4 };
            _elasticWidths = elasticWidths ?? new List<double> { 0.75, 1.0, 1.25 };  // Width multipliers
            _elasticKernelSizes = elasticKernelSizes ?? new List<int> { 3, 5, 7 };
            _elasticExpansionRatios = elasticExpansionRatios ?? new List<int> { 3, 4, 6 };

            _sharedWeights = new Dictionary<string, Matrix<T>>();
            _sharedGradients = new Dictionary<string, Matrix<T>>();

            _currentTrainingStage = 0;
            _totalTrainingStages = 4;  // Kernel, Depth, Expansion, Width

            _hardwareCostModel = new HardwareCostModel<T>();
        }

        /// <summary>
        /// Progressive shrinking: trains the OFA network in stages
        /// Stage 1: Train largest kernel sizes
        /// Stage 2: Add elastic depth
        /// Stage 3: Add elastic expansion ratios
        /// Stage 4: Add elastic width
        /// </summary>
        public void SetTrainingStage(int stage)
        {
            _currentTrainingStage = Math.Min(stage, _totalTrainingStages);
        }

        /// <summary>
        /// Samples a sub-network configuration based on current training stage
        /// </summary>
        public SubNetworkConfig SampleSubNetwork()
        {
            var config = new SubNetworkConfig();

            // Stage 0-1: Only elastic kernel size
            config.KernelSize = _elasticKernelSizes[_random.Next(_elasticKernelSizes.Count)];

            // Stage 2+: Add elastic depth
            config.Depth = (_currentTrainingStage >= 2)
                ? _elasticDepths[_random.Next(_elasticDepths.Count)]
                : _elasticDepths.Max();  // Largest depth

            // Stage 3+: Add elastic expansion ratio
            config.ExpansionRatio = (_currentTrainingStage >= 3)
                ? _elasticExpansionRatios[_random.Next(_elasticExpansionRatios.Count)]
                : _elasticExpansionRatios.Max();  // Largest expansion

            // Stage 4: Add elastic width
            config.WidthMultiplier = (_currentTrainingStage >= 4)
                ? _elasticWidths[_random.Next(_elasticWidths.Count)]
                : _elasticWidths.Max();  // Largest width

            return config;
        }

        /// <summary>
        /// Specializes the OFA network to meet specific hardware constraints
        /// Uses evolutionary search to find the best sub-network configuration
        /// </summary>
        public SubNetworkConfig SpecializeForHardware(HardwareConstraints<T> constraints,
            int inputChannels, int spatialSize, int populationSize = 100, int generations = 50)
        {
            // Handle edge case: minimal population size
            populationSize = Math.Max(2, populationSize);

            // Initialize population with random configurations
            var population = new List<(SubNetworkConfig config, T fitness)>();

            for (int i = 0; i < populationSize; i++)
            {
                var config = GenerateRandomConfig();
                var fitness = EvaluateConfig(config, constraints, inputChannels, spatialSize);
                population.Add((config, fitness));
            }

            // Evolutionary search
            for (int gen = 0; gen < generations; gen++)
            {
                // Sort by fitness (higher is better)
                population.Sort((a, b) => CompareDescending(a.fitness, b.fitness));

                // Keep top 50%, but always at least 1
                int eliteCount = Math.Max(1, populationSize / 2);
                population = population.Take(eliteCount).ToList();

                // Generate offspring through crossover and mutation
                while (population.Count < populationSize)
                {
                    // Ensure valid parent selection range (at least 1)
                    int parentPoolSize = Math.Max(1, population.Count);
                    int parent1Idx = _random.Next(parentPoolSize);
                    int parent2Idx = _random.Next(parentPoolSize);

                    var offspring = Crossover(population[parent1Idx].config, population[parent2Idx].config);
                    offspring = Mutate(offspring);

                    var fitness = EvaluateConfig(offspring, constraints, inputChannels, spatialSize);
                    population.Add((offspring, fitness));
                }
            }

            // Return best configuration
            population.Sort((a, b) => CompareDescending(a.fitness, b.fitness));
            return population[0].config;
        }

        private int CompareDescending(T left, T right)
        {
            if (_ops.GreaterThan(left, right))
            {
                return -1;
            }

            if (_ops.LessThan(left, right))
            {
                return 1;
            }

            return 0;
        }

        /// <summary>
        /// Generates a random sub-network configuration
        /// </summary>
        private SubNetworkConfig GenerateRandomConfig()
        {
            return new SubNetworkConfig
            {
                Depth = _elasticDepths[_random.Next(_elasticDepths.Count)],
                KernelSize = _elasticKernelSizes[_random.Next(_elasticKernelSizes.Count)],
                WidthMultiplier = _elasticWidths[_random.Next(_elasticWidths.Count)],
                ExpansionRatio = _elasticExpansionRatios[_random.Next(_elasticExpansionRatios.Count)]
            };
        }

        /// <summary>
        /// Evaluates a configuration based on accuracy and hardware constraints
        /// </summary>
        private T EvaluateConfig(SubNetworkConfig config, HardwareConstraints<T> constraints,
            int inputChannels, int spatialSize)
        {
            // Create architecture from config
            var architecture = ConfigToArchitecture(config);

            // Check hardware constraints
            var cost = _hardwareCostModel.EstimateArchitectureCost(architecture, inputChannels, spatialSize);

            // Penalty for violating constraints
            T penalty = _ops.Zero;

            if (constraints.MaxLatency.HasValue && _ops.ToDouble(cost.Latency) > constraints.MaxLatency.Value)
            {
                penalty = _ops.Add(penalty, _ops.Multiply(
                    _ops.Subtract(cost.Latency, _ops.FromDouble(constraints.MaxLatency.Value)),
                    _ops.FromDouble(100.0)));
            }

            if (constraints.MaxMemory.HasValue && _ops.ToDouble(cost.Memory) > constraints.MaxMemory.Value)
            {
                penalty = _ops.Add(penalty, _ops.Multiply(
                    _ops.Subtract(cost.Memory, _ops.FromDouble(constraints.MaxMemory.Value)),
                    _ops.FromDouble(100.0)));
            }

            // Fitness = estimated accuracy - penalty
            // For simplicity, we estimate accuracy based on network capacity
            double estimatedAccuracyValue = ((double)config.Depth * config.WidthMultiplier * config.ExpansionRatio) / 100.0;
            T estimatedAccuracy = _ops.FromDouble(estimatedAccuracyValue);

            return _ops.Subtract(estimatedAccuracy, penalty);
        }

        /// <summary>
        /// Converts a configuration to an architecture
        /// </summary>
        private Architecture<T> ConfigToArchitecture(SubNetworkConfig config)
        {
            var architecture = new Architecture<T>();

            for (int i = 0; i < config.Depth; i++)
            {
                // Use kernel size to select operation
                string operation = config.KernelSize switch
                {
                    3 => "conv3x3",
                    5 => "conv5x5",
                    7 => "conv7x7",
                    _ => "conv3x3"
                };

                architecture.AddOperation(i + 1, i, operation);
            }

            return architecture;
        }

        /// <summary>
        /// Crossover operation for evolutionary search
        /// </summary>
        private SubNetworkConfig Crossover(SubNetworkConfig parent1, SubNetworkConfig parent2)
        {
            return new SubNetworkConfig
            {
                Depth = _random.NextDouble() < 0.5 ? parent1.Depth : parent2.Depth,
                KernelSize = _random.NextDouble() < 0.5 ? parent1.KernelSize : parent2.KernelSize,
                WidthMultiplier = _random.NextDouble() < 0.5 ? parent1.WidthMultiplier : parent2.WidthMultiplier,
                ExpansionRatio = _random.NextDouble() < 0.5 ? parent1.ExpansionRatio : parent2.ExpansionRatio
            };
        }

        /// <summary>
        /// Mutation operation for evolutionary search
        /// </summary>
        private SubNetworkConfig Mutate(SubNetworkConfig config)
        {
            var mutated = new SubNetworkConfig
            {
                Depth = config.Depth,
                KernelSize = config.KernelSize,
                WidthMultiplier = config.WidthMultiplier,
                ExpansionRatio = config.ExpansionRatio
            };

            // Mutate with 10% probability per gene
            if (_random.NextDouble() < 0.1)
                mutated.Depth = _elasticDepths[_random.Next(_elasticDepths.Count)];

            if (_random.NextDouble() < 0.1)
                mutated.KernelSize = _elasticKernelSizes[_random.Next(_elasticKernelSizes.Count)];

            if (_random.NextDouble() < 0.1)
                mutated.WidthMultiplier = _elasticWidths[_random.Next(_elasticWidths.Count)];

            if (_random.NextDouble() < 0.1)
                mutated.ExpansionRatio = _elasticExpansionRatios[_random.Next(_elasticExpansionRatios.Count)];

            return mutated;
        }

        /// <summary>
        /// Gets the shared weights of a layer for a sub-network that uses <paramref name="rows"/> x
        /// <paramref name="cols"/> of them: the leading block W[:rows, :cols] of the supernet matrix (OFA, Cai et al.
        /// 2020, Sec. 3.2: a smaller sub-network keeps the leading, most important channels). The first request for a
        /// key creates the supernet matrix at the requested size; later requests may not exceed it.
        /// </summary>
        /// <returns>The supernet matrix itself for a full-size request, otherwise a copy of its leading block.</returns>
        /// <exception cref="ArgumentOutOfRangeException">A size is not positive or exceeds the supernet matrix.</exception>
        public Matrix<T> GetSharedWeights(string layerKey, int rows, int cols)
        {
            if (layerKey is null)
                throw new ArgumentNullException(nameof(layerKey));
            if (rows <= 0)
                throw new ArgumentOutOfRangeException(nameof(rows), rows, "The slice needs at least one row.");
            if (cols <= 0)
                throw new ArgumentOutOfRangeException(nameof(cols), cols, "The slice needs at least one column.");

            if (!_sharedWeights.TryGetValue(layerKey, out var weights))
            {
                weights = AiDotNetEngine.Current.TensorRandomUniformRange(new[] { rows, cols },
                    _ops.FromDouble(-0.05), _ops.FromDouble(0.05), _random.Next()).ToMatrix();
                _sharedWeights[layerKey] = weights;
                _sharedGradients[layerKey] = new Matrix<T>(rows, cols);
            }

            if (rows > weights.Rows)
                throw new ArgumentOutOfRangeException(nameof(rows), rows,
                    $"The supernet matrix of '{layerKey}' has only {weights.Rows} rows.");
            if (cols > weights.Columns)
                throw new ArgumentOutOfRangeException(nameof(cols), cols,
                    $"The supernet matrix of '{layerKey}' has only {weights.Columns} columns.");

            if (rows == weights.Rows && cols == weights.Columns)
                return weights;

            return AiDotNetEngine.Current.TensorSlice(Tensor<T>.FromMatrix(weights), new[] { 0, 0 }, new[] { rows, cols })
                .ToMatrix();
        }

        /// <summary>The number of supernet training epochs (bounded by the search's time limit).</summary>
        internal int SupernetEpochs { get; set; } = 50;

        /// <summary>The supernet training mini-batch size.</summary>
        internal int SupernetBatchSize { get; set; } = 64;

        /// <summary>The sub-network the last search selected.</summary>
        internal SubNetworkConfig? SelectedConfig { get; private set; }

        /// <summary>The validation loss of every ranked sub-network in the last search, in ranking order.</summary>
        internal IReadOnlyList<(SubNetworkConfig Config, double ValidationLoss)> Ranking { get; private set; }
            = Array.Empty<(SubNetworkConfig, double)>();

        /// <summary>
        /// Searches for the best sub-network of a supernet trained with progressive shrinking.
        /// </summary>
        /// <remarks>
        /// Once-for-All (Cai et al. 2020, Sec. 3.2): one weight-sharing supernet with elastic kernel size (centered
        /// taps through learned kernel transformation matrices), depth (the first d blocks), expansion ratio and width
        /// (leading hidden units) is trained with progressive shrinking. The training is split into five phases: the
        /// full network alone, then, with <see cref="SetTrainingStage"/> 1 to 4, elastic kernel, depth, expansion and
        /// width are unlocked in turn. Every step of a shrinking phase trains the full network on the targets and one
        /// sampled sub-network with knowledge distillation from the full network. Every distinct sub-network is then
        /// ranked by its validation loss with the shared weights, and the lowest-loss one is returned.
        /// </remarks>
        protected override Architecture<T> SearchArchitecture(
            Tensor<T> inputs,
            Tensor<T> targets,
            Tensor<T> validationInputs,
            Tensor<T> validationTargets,
            TimeSpan timeLimit,
            CancellationToken cancellationToken)
        {
            cancellationToken.ThrowIfCancellationRequested();

            var trainRows = ElasticSupernet<T>.ToRows(inputs);
            var trainTargets = ElasticSupernet<T>.ToRows(targets);
            var validationRows = ElasticSupernet<T>.ToRows(validationInputs);
            var validationTargetRows = ElasticSupernet<T>.ToRows(validationTargets);
            int features = trainRows.Shape[1];

            int Hidden(SubNetworkConfig config) => Math.Max(1, (int)Math.Round(features * config.WidthMultiplier * config.ExpansionRatio));
            ElasticSubnet ToSubnet(SubNetworkConfig config) => new ElasticSubnet(config.Depth, Hidden(config), config.KernelSize);

            var largest = new SubNetworkConfig
            {
                Depth = _elasticDepths.Max(),
                WidthMultiplier = _elasticWidths.Max(),
                KernelSize = _elasticKernelSizes.Max(),
                ExpansionRatio = _elasticExpansionRatios.Max()
            };

            var supernet = new ElasticSupernet<T>(features, trainTargets.Shape[1], largest.Depth, Hidden(largest),
                _elasticKernelSizes, kernelTransforms: true, _random);

            int count = trainRows.Shape[0];
            int batchSize = Math.Max(1, Math.Min(SupernetBatchSize, Math.Max(1, count)));
            int totalSteps = Math.Max(1, SupernetEpochs * ((count + batchSize - 1) / batchSize));
            const int phases = 5;
            var stopwatch = System.Diagnostics.Stopwatch.StartNew();
            var run = supernet.Train(trainRows, trainTargets, SupernetEpochs, batchSize, _random,
                (step, batchRows, batchTargets) =>
                {
                    int phase = Math.Min(phases - 1, (int)((long)step * phases / totalSteps));
                    if (phase == 0)
                        return (new[] { ToSubnet(largest) }, 0);

                    SetTrainingStage(phase);
                    return (new[] { ToSubnet(largest), ToSubnet(SampleSubNetwork()) }, 0);
                },
                distillationWeight: 0.5, stopwatch, timeLimit, cancellationToken);
            run.EnsureTrainingStarted("OnceForAll");

            var candidates = new List<SubNetworkConfig>();
            var seen = new HashSet<ElasticSubnet>();
            foreach (int depth in _elasticDepths)
                foreach (double width in _elasticWidths)
                    foreach (int expansion in _elasticExpansionRatios)
                        foreach (int kernel in _elasticKernelSizes)
                        {
                            var config = new SubNetworkConfig
                            {
                                Depth = depth,
                                WidthMultiplier = width,
                                ExpansionRatio = expansion,
                                KernelSize = kernel
                            };
                            if (seen.Add(ToSubnet(config)))
                                candidates.Add(config);
                        }

            var ranking = new List<(SubNetworkConfig Config, double ValidationLoss)>(candidates.Count);
            foreach (var config in candidates)
            {
                cancellationToken.ThrowIfCancellationRequested();
                // One deadline covers training and ranking: training may have used it up, so once one candidate is
                // scored (the reserved evaluation) no further evaluation starts after the time limit.
                if (ranking.Count > 0 && timeLimit > TimeSpan.Zero && stopwatch.Elapsed >= timeLimit)
                    break;
                ranking.Add((config, supernet.Loss(validationRows, validationTargetRows, ToSubnet(config))));
            }

            ranking = ranking.Where(r => !double.IsNaN(r.ValidationLoss)).OrderBy(r => r.ValidationLoss).ToList();
            Ranking = ranking;
            SelectedConfig = ranking.Count > 0 ? ranking[0].Config : largest;
            SearchedModel = supernet.Extract(ToSubnet(SelectedConfig), targets);
            return ConfigToArchitecture(SelectedConfig);
        }
    }

}
