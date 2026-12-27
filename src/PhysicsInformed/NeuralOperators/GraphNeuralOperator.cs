using AiDotNet.LearningRateSchedulers;
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using AiDotNet.ActivationFunctions;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.PhysicsInformed.Options;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.PhysicsInformed.NeuralOperators
{
    /// <summary>
    /// Implements Graph Neural Operators for learning operators on graph-structured data.
    /// </summary>
    /// <typeparam name="T">The numeric type used for calculations.</typeparam>
    /// <remarks>
    /// For Beginners:
    /// Graph Neural Operators extend neural operators to irregular, graph-structured domains.
    ///
    /// Why Graphs?
    /// Many physical systems are naturally represented as graphs:
    /// - Molecular structures (atoms = nodes, bonds = edges)
    /// - Mesh-based simulations (mesh points = nodes, connectivity = edges)
    /// - Traffic networks (intersections = nodes, roads = edges)
    /// - Social networks, power grids, etc.
    ///
    /// Regular operators (FNO, DeepONet) work on:
    /// - Structured grids (images, regular spatial domains)
    /// - Euclidean spaces
    ///
    /// Graph operators work on:
    /// - Irregular geometries
    /// - Non-Euclidean spaces
    /// - Variable-size domains
    ///
    /// Key Idea - Message Passing:
    /// Information propagates through the graph via message passing:
    /// 1. Each node has features (e.g., temperature, velocity)
    /// 2. Nodes send messages to neighbors
    /// 3. Nodes aggregate messages and update their features
    /// 4. Repeat for multiple layers
    ///
    /// Applications:
    /// - Molecular dynamics (predict molecular properties)
    /// - Computational fluid dynamics (irregular meshes)
    /// - Material science (crystal structures)
    /// - Climate modeling (irregular Earth grids)
    /// - Particle systems
    ///
    /// Architecture (Li et al. 2020): the message-passing layers run at the hidden width (the first one also lifts
    /// the input features to it), and a pointwise linear projection Q maps each node's hidden features to the
    /// architecture's output width, so predictions have <c>OutputSize</c> features per node.
    ///
    /// The graph: <see cref="SetAdjacencyMatrix"/> sets the graph that <c>Train</c>, <c>Predict</c> and
    /// <see cref="Forward(Tensor{T})"/> use, so the operator trains on the graph it is applied to. Without one they
    /// use the identity graph, under which no messages pass between nodes. <see cref="Forward(Tensor{T}, Tensor{T})"/>
    /// takes a graph per call.
    /// </remarks>
    /// <example>
    /// <code>
    /// var gno = new GraphNeuralOperator&lt;float&gt;();
    /// </code>
    /// </example>
    [ModelDomain(ModelDomain.Science)]
    [ModelDomain(ModelDomain.MachineLearning)]
    [ModelCategory(ModelCategory.NeuralNetwork)]
    [ModelCategory(ModelCategory.GraphNetwork)]
    [ModelCategory(ModelCategory.PhysicsInformed)]
    [ModelTask(ModelTask.Regression)]
    [ModelComplexity(ModelComplexity.VeryHigh)]
    [ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
    [ResearchPaper("Neural Operator: Graph Kernel Network for Partial Differential Equations", "https://doi.org/10.48550/arXiv.2003.03485", Year = 2020, Authors = "Zongyi Li, Nikola Kovachki, Kamyar Azizzadenesheli, Burigede Liu, Kaushik Bhattacharya, Andrew Stuart, Anima Anandkumar")]
    [TensorLayout(TensorAxis.Batch, TensorAxis.Length, TensorAxis.Features,
        Direction = TensorLayoutDirection.Input, BatchOptional = true)]
    [TensorLayout(TensorAxis.Batch, TensorAxis.Length, TensorAxis.Features,
        Direction = TensorLayoutDirection.Output, BatchOptional = true)]
    [PaperOptimizer(OptimizerKind.Adam, LearningRate = 1e-4,
                    Source = "Li et al. 2020, Sec. 5: the Adam optimizer with a learning rate of 1e-4, "
                            + "trained for 200 epochs against the absolute mean squared error on the "
                            + "normalized data unless otherwise stated.")]
    public partial class GraphNeuralOperator<T> : NeuralNetworkBase<T>
    {
        private readonly GraphNeuralOperatorOptions _options;

        private readonly int _numMessagePassingLayers;
        private readonly int _hiddenDim;
        private readonly int _inputDim;
        private readonly int _outputDim;
        private readonly bool _normalizeAdjacency;
        private readonly List<GraphConvolutionalLayer<T>> _graphLayers;

        // The graph set through SetAdjacencyMatrix, row-major [nodes, nodes] and before normalization; null means the
        // identity graph. Plain values rather than a tensor so it is persisted as model state (a clone or a saved and
        // loaded copy keeps it) without joining the parameter vector, whose width must not depend on the graph.
        private double[]? _graphValues;
        private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
        private readonly bool _usesDefaultOptimizer;

        /// <summary>
    /// Initializes a new instance with default architecture settings.
    /// </summary>
    public GraphNeuralOperator()
        : this(new NeuralNetworkArchitecture<T>(
            inputType: Enums.InputType.OneDimensional,
            taskType: Enums.NeuralNetworkTaskType.Regression,
            inputSize: 128,
            outputSize: 128))
    {
    }

    public GraphNeuralOperator(
            NeuralNetworkArchitecture<T> architecture,
            IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
            GraphNeuralOperatorOptions? options = null)
            : base(architecture, NeuralNetworkHelper<T>.GetDefaultLossFunction(architecture.TaskType),
                (options ??= new GraphNeuralOperatorOptions()).MaxGradNorm)
        {
            _options = options ??= new GraphNeuralOperatorOptions();
            Options = _options;

            if (architecture == null)
            {
                throw new ArgumentNullException(nameof(architecture));
            }

            if (_options.NumLayers <= 0)
            {
                throw new ArgumentOutOfRangeException(nameof(options), "Number of layers must be positive.");
            }

            if (_options.HiddenDim <= 0)
            {
                throw new ArgumentOutOfRangeException(nameof(options), "Hidden dimension must be positive.");
            }

            _numMessagePassingLayers = _options.NumLayers;
            _hiddenDim = _options.HiddenDim;
            // InputDim defaults to 0, meaning "take the width from the architecture". That is why it
            // is range-checked here rather than passed to Require() on the options class, which
            // rejects zero.
            _inputDim = _options.InputDim > 0 ? _options.InputDim : architecture.InputSize;
            if (_inputDim <= 0)
            {
                throw new ArgumentOutOfRangeException(nameof(options), "Input dimension must be positive.");
            }

            // Q projects to the architecture's output width; an architecture without one keeps the hidden width.
            _outputDim = architecture.OutputSize > 0 ? architecture.OutputSize : _hiddenDim;
            _normalizeAdjacency = _options.NormalizeAdjacency;
            _graphLayers = new List<GraphConvolutionalLayer<T>>();
            _optimizer = optimizer
    ?? PaperOptimizerFactory.CreateFor<T, Tensor<T>, Tensor<T>>(this)
    ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this);
            _usesDefaultOptimizer = optimizer == null;

            InitializeLayers();
        }

        protected override void InitializeLayers()
        {
            ClearLayers();
            _graphLayers.Clear();

            for (int i = 0; i < _numMessagePassingLayers; i++)
            {
                int layerInputDim = i == 0 ? _inputDim : _hiddenDim;
                IActivationFunction<T>? activation = i < _numMessagePassingLayers - 1
                    ? new ReLUActivation<T>()
                    : null;
                var layer = new GraphConvolutionalLayer<T>(layerInputDim, _hiddenDim, activation);
                layer.UseAutodiff = true;
                _graphLayers.Add(layer);
            }

            // Register all graph layers in the unified Layers list, then the pointwise projection Q.
            foreach (var layer in _graphLayers)
                Layers.Add(layer);

            Layers.Add(new FullyConnectedLayer<T>(_hiddenDim, _outputDim, (IActivationFunction<T>?)null));
        }

        private const int OutputProjectionLayoutVersion = 1;

        /// <inheritdoc />
        /// <remarks>
        /// Declares the checkpoint layout version. A checkpoint saved before the pointwise output projection existed
        /// (version 0) holds only the graph layers, whose last output was the model's output; the migration maps it
        /// onto the current layout.
        /// </remarks>
        protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
        {
            base.RegisterState(state);
            state.DeclareLayoutVersion(
                "GraphNeuralOperator.$outputProjectionLayout", OutputProjectionLayoutVersion, MigrateOutputProjectionLayout);
        }

        /// <summary>
        /// Runs after the layers have been restored. A layer list of graph layers only (the layout before the output
        /// projection) had the hidden width as its output width, so when this model's output width equals it the
        /// projection is appended as the identity map and the restored model predicts exactly what the saved one did.
        /// Any other width has no faithful projection and is rejected with an
        /// <see cref="System.IO.InvalidDataException"/> that asks for a refit, instead of restoring a model whose first
        /// Predict throws. The structural check runs for every saved version.
        /// </summary>
        private void MigrateOutputProjectionLayout(int savedLayout)
        {
            if (Layers.Count > 0 && Layers[Layers.Count - 1] is FullyConnectedLayer<T>) return;

            if (Layers.Count != _numMessagePassingLayers || !Layers.TrueForAll(layer => layer is GraphConvolutionalLayer<T>))
            {
                throw new System.IO.InvalidDataException(
                    $"The checkpoint's {Layers.Count} layer(s) (layout {savedLayout}) are neither the current layout " +
                    $"({_numMessagePassingLayers} graph layers and an output projection) nor the earlier one (graph layers only).");
            }

            if (_outputDim != _hiddenDim)
            {
                throw new System.IO.InvalidDataException(
                    $"The checkpoint predates the output projection, so its output width was the hidden width {_hiddenDim}; " +
                    $"this model's output width is {_outputDim}, which no identity projection can reproduce. Refit the " +
                    "model and save it again.");
            }

            var projection = new FullyConnectedLayer<T>(_hiddenDim, _outputDim, (IActivationFunction<T>?)null);
            // FullyConnectedLayer's parameters are its [out, in] weights, then its biases (zero here).
            var identity = new Vector<T>(checked((int)projection.ParameterCount));
            Engine.TensorEye<T>(_hiddenDim).ToArray().AsSpan().CopyTo(identity.AsWritableSpan());
            projection.SetParameters(identity);
            AddLayerToCollection(projection);
        }

        /// <summary>
        /// Forward pass using an identity adjacency matrix.
        /// </summary>
        /// <param name="input">Node feature tensor.</param>
        /// <returns>Updated node features.</returns>
        public Tensor<T> Forward(Tensor<T> input)
        {
            if (input == null)
            {
                throw new ArgumentNullException(nameof(input));
            }

            if (input.Rank != 2 && input.Rank != 3)
            {
                throw new ArgumentException("GraphNeuralOperator expects a 2D [nodes, features] or 3D [batch, nodes, features] tensor.", nameof(input));
            }

            int numNodes = input.Rank == 2 ? input.Shape[0] : input.Shape[1];
            return Forward(input, GraphFor(numNodes));
        }

        /// <summary>
        /// Makes a prediction using the graph neural operator.
        /// </summary>
        /// <param name="input">Input tensor containing node features (and optional adjacency).</param>
        /// <returns>Predicted node features.</returns>
        protected override Tensor<T> PredictCore(Tensor<T> input)
        {
            if (input == null)
            {
                throw new ArgumentNullException(nameof(input));
            }

            bool wasTraining = IsTrainingMode;
            SetTrainingMode(false);

            try
            {
                if (input.Rank != 2 && input.Rank != 3)
                {
                    throw new ArgumentException("GraphNeuralOperator expects a 2D [nodes, features] or 3D [batch, nodes, features] tensor.");
                }

                int numNodes = input.Rank == 2 ? input.Shape[0] : input.Shape[1];
                var predicted = Forward(input, GraphFor(numNodes));
                return input.Rank == 2 ? predicted.GetSlice(0) : predicted;
            }
            finally
            {
                SetTrainingMode(wasTraining);
            }
        }

        /// <inheritdoc />
        /// <remarks>
        /// The base <c>TrainWithTape</c> walks <c>Layers</c> via
        /// <c>ForwardForTraining</c> with no per-layer adjacency setup. Route
        /// the tape-mode forward through the same adjacency-aware path
        /// <see cref="Predict"/> uses (default identity adjacency from input
        /// shape) so <see cref="GraphConvolutionalLayer{T}.Forward"/> sees the
        /// graph structure it requires.
        /// </remarks>
        public override Tensor<T> ForwardForTraining(Tensor<T> input)
        {
            if (input == null) throw new ArgumentNullException(nameof(input));
            if (input.Rank != 2 && input.Rank != 3)
            {
                throw new ArgumentException("GraphNeuralOperator expects a 2D [nodes, features] or 3D [batch, nodes, features] tensor.");
            }

            int numNodes = input.Rank == 2 ? input.Shape[0] : input.Shape[1];
            var predicted = Forward(input, GraphFor(numNodes));

            // A [nodes, features] input trains against a [nodes, outputs] target, so drop the batch axis Forward adds.
            return input.Rank == 2 ? Engine.Reshape(predicted, new[] { numNodes, _outputDim }) : predicted;
        }

        /// <inheritdoc />
        /// <remarks>
        /// Override the base implementation so the per-layer walk goes through
        /// <see cref="Forward(Tensor{T}, Tensor{T})"/>'s adjacency-aware path
        /// instead of the base class's plain layer iteration. Without this,
        /// <see cref="GraphConvolutionalLayer{T}.Forward"/> throws because no
        /// adjacency was set on the layer.
        /// </remarks>
        public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input)
        {
            if (input == null) throw new ArgumentNullException(nameof(input));
            if (input.Rank != 2 && input.Rank != 3)
            {
                throw new ArgumentException("GraphNeuralOperator expects a 2D [nodes, features] or 3D [batch, nodes, features] tensor.");
            }

            int numNodes = input.Rank == 2 ? input.Shape[0] : input.Shape[1];
            var preparedAdjacency = PrepareAdjacency(GraphFor(numNodes), input.Rank == 2 ? 1 : input.Shape[0]);

            var activations = new Dictionary<string, Tensor<T>>();
            var features = input.Rank == 2 ? AddBatchDimension(input) : input;
            for (int i = 0; i < _graphLayers.Count; i++)
            {
                _graphLayers[i].SetAdjacencyMatrix(preparedAdjacency);
                features = _graphLayers[i].Forward(features);
                activations[$"Layer_{i}_{_graphLayers[i].GetType().Name}"] = features.Clone();
            }

            features = Project(features);
            activations[$"Layer_{_graphLayers.Count}_{nameof(FullyConnectedLayer<T>)}"] = features.Clone();
            return activations;
        }



        // ParameterCount, GetParameters and UpdateParameters were overridden here to walk
        // _graphLayers by hand. Every layer in _graphLayers is also registered into Layers
        // (see InitializeLayers), which is exactly what the base walks -- so all three said
        // what the base already says. Deleting them also drops the (int) cast the count
        // applied to a long Sum, which truncated past 2^31 parameters.

        /// <inheritdoc />
        public override Vector<T> GetGradients()
        {
            var gradients = new List<T>();
            foreach (var layer in Layers)
            {
                var layerGradients = layer.GetParameterGradients();
                if (layerGradients.Length > 0)
                {
                    gradients.AddRange(layerGradients.ToArray());
                }
            }

            return new Vector<T>(gradients.ToArray());
        }

        private void ClearGradients()
        {
            foreach (var layer in Layers)
            {
                layer.ClearGradients();
            }
        }

        /// <summary>
        /// Performs a basic supervised training step using MSE loss.
        /// </summary>
        /// <param name="input">Training input tensor.</param>
        /// <param name="expectedOutput">Expected output tensor.</param>
        protected override bool TryApplyLearningRule(Tensor<T> input, Tensor<T> expectedOutput)
        {
            if (input == null)
            {
                throw new ArgumentNullException(nameof(input));
            }

            if (expectedOutput == null)
            {
                throw new ArgumentNullException(nameof(expectedOutput));
            }

            if (input.Rank != 2 && input.Rank != 3)
            {
                throw new ArgumentException("GraphNeuralOperator expects a 2D [nodes, features] or 3D [batch, nodes, features] tensor.", nameof(input));
            }

            if (expectedOutput.Rank != input.Rank)
            {
                throw new ArgumentException("Expected output rank must match input rank.", nameof(expectedOutput));
            }

            int numNodes = input.Rank == 2 ? input.Shape[0] : input.Shape[1];
            int outputDim = _outputDim;

            if (expectedOutput.Rank == 2)
            {
                if (expectedOutput.Shape[0] != numNodes || expectedOutput.Shape[1] != outputDim)
                {
                    throw new ArgumentException($"Expected output shape [nodes, {outputDim}] to match the input node count.", nameof(expectedOutput));
                }
            }
            else
            {
                int batchSize = input.Shape[0];
                if (expectedOutput.Shape[0] != batchSize || expectedOutput.Shape[1] != numNodes || expectedOutput.Shape[2] != outputDim)
                {
                    throw new ArgumentException($"Expected output shape [batch, nodes, {outputDim}] to match the input batch and node counts.", nameof(expectedOutput));
                }
            }

            SetTrainingMode(true);
            try
            {
                TrainWithTape(input, expectedOutput, _optimizer);
            }
            finally
            {
                SetTrainingMode(false);
            }

        return true;
    }

        /// <summary>
        /// Gets metadata about the graph neural operator.
        /// </summary>
        /// <returns>Model metadata.</returns>
        public override ModelMetadata<T> GetModelMetadata()
        {
            return new ModelMetadata<T>
            {
                AdditionalInfo = new Dictionary<string, object>
                {
                    { "MessagePassingLayers", _numMessagePassingLayers },
                    { "HiddenDimension", _hiddenDim },
                    { "OutputDimension", _outputDim },
                    { "HasGraph", _graphValues is not null },
                    { "ParameterCount", GetParameterCount() }
                },
                ModelDataProvider = () => Serialize()
            };
        }

        /// <summary>
        /// Serializes graph operator-specific data.
        /// </summary>
        /// <param name="writer">Binary writer.</param>


        /// <summary>
        /// Deserializes graph operator-specific data.
        /// </summary>
        /// <param name="reader">Binary reader.</param>



        public Tensor<T> Forward(Tensor<T> nodeFeatures, Tensor<T> adjacencyMatrix)
        {
            ValidateGraphTensorInputs(nodeFeatures, adjacencyMatrix);

            var features = nodeFeatures.Rank == 2 ? AddBatchDimension(nodeFeatures) : nodeFeatures;
            var preparedAdjacency = PrepareAdjacency(adjacencyMatrix, features.Shape[0]);

            foreach (var layer in _graphLayers)
            {
                layer.SetAdjacencyMatrix(preparedAdjacency);
                features = layer.Forward(features);
            }

            return Project(features);
        }

        /// <summary>
        /// Sets the graph that <c>Train</c>, <c>Predict</c> and <see cref="Forward(Tensor{T})"/> use.
        /// </summary>
        /// <param name="adjacencyMatrix">
        /// A square <c>[nodes, nodes]</c> adjacency matrix, normalized as the options say
        /// (<see cref="GraphNeuralOperatorOptions.NormalizeAdjacency"/>); <c>null</c> returns to the identity graph.
        /// </param>
        /// <exception cref="ArgumentException">The matrix is not square and rank 2.</exception>
        /// <remarks>
        /// <para>
        /// Without a graph, Train and Predict use the identity adjacency, under which a graph layer sees only each
        /// node's own features and the operator is a per-node network. Set the graph before training so the
        /// operator learns to pass messages along the edges it will be applied to. Inputs must then have this many
        /// nodes: <c>[nodes, features]</c>, or <c>[batch, nodes, features]</c> for several feature sets on the same graph.
        /// </para>
        /// <para>A clone or a saved and loaded copy keeps the graph. Changing the graph drops compiled training and
        /// inference plans (and the compiled optimizer state they hold), so the next step traces the new graph.</para>
        /// <para><b>For Beginners:</b> The adjacency matrix says which nodes are connected (for a mesh, which points
        /// share an edge). Set it once, then train and predict as usual.</para>
        /// </remarks>
        public void SetAdjacencyMatrix(Tensor<T>? adjacencyMatrix)
        {
            if (adjacencyMatrix is not null
                && (adjacencyMatrix.Rank != 2 || adjacencyMatrix.Shape[0] != adjacencyMatrix.Shape[1]))
            {
                throw new ArgumentException(
                    $"The adjacency matrix must be square [nodes, nodes]; got [{string.Join(", ", adjacencyMatrix.Shape.ToArray())}].",
                    nameof(adjacencyMatrix));
            }

            _graphValues = adjacencyMatrix?.Cast<double>().ToArray();

            // Compiled training and inference plans captured the previous graph as a constant of the forward pass and
            // are keyed only by input and target shape, so a replay would keep training on the old graph. A new graph
            // changes the computation the way a layer change does: drop every compiled plan.
            InvalidateParameterCountCache();
        }

        /// <summary>The graph set through <see cref="SetAdjacencyMatrix"/>, or the identity graph without one.</summary>
        private Tensor<T> GraphFor(int numNodes)
        {
            var values = _graphValues;
            if (values is null)
            {
                return Engine.TensorEye<T>(numNodes);
            }

            int graphNodes = (int)Math.Round(Math.Sqrt(values.Length));
            if (graphNodes != numNodes)
            {
                throw new ArgumentException(
                    $"The input has {numNodes} nodes but the adjacency matrix set through SetAdjacencyMatrix covers {graphNodes}.");
            }

            return new Tensor<double>(values, new[] { numNodes, numNodes }).Cast<T>();
        }

        /// <summary>
        /// The pointwise projection Q of Li et al. (2020): the same linear map from the hidden width to the output
        /// width applied to every node of <c>[batch, nodes, hidden]</c>.
        /// </summary>
        private Tensor<T> Project(Tensor<T> features)
        {
            var projection = Layers.Count > 0 ? Layers[Layers.Count - 1] as FullyConnectedLayer<T> : null;
            if (projection is null)
            {
                throw new InvalidOperationException("The output projection has not been initialized.");
            }

            int batch = features.Shape[0];
            int nodes = features.Shape[1];
            var flat = Engine.Reshape(features, new[] { batch * nodes, features.Shape[2] });
            return Engine.Reshape(projection.Forward(flat), new[] { batch, nodes, _outputDim });
        }

        private Tensor<T> AddBatchDimension(Tensor<T> tensor)
        {
            if (tensor.Rank != 2)
            {
                throw new ArgumentException("Expected a 2D tensor.");
            }

            return Engine.Reshape(tensor, new[] { 1, tensor.Shape[0], tensor.Shape[1] });
        }

        /// <inheritdoc />
        public override bool SupportsTraining => true;
        private void ValidateGraphTensorInputs(Tensor<T> nodeFeatures, Tensor<T> adjacencyMatrix)
        {
            if (nodeFeatures == null)
            {
                throw new ArgumentNullException(nameof(nodeFeatures));
            }

            if (adjacencyMatrix == null)
            {
                throw new ArgumentNullException(nameof(adjacencyMatrix));
            }

            if (nodeFeatures.Rank != 2 && nodeFeatures.Rank != 3)
            {
                throw new ArgumentException("Node feature tensor must have rank 2 or 3.", nameof(nodeFeatures));
            }

            int numNodes = nodeFeatures.Rank == 2 ? nodeFeatures.Shape[0] : nodeFeatures.Shape[1];
            int featureDim = nodeFeatures.Rank == 2 ? nodeFeatures.Shape[1] : nodeFeatures.Shape[2];
            if (featureDim != _inputDim)
            {
                throw new ArgumentException($"Input feature dimension ({featureDim}) must match configured input dimension ({_inputDim}).", nameof(nodeFeatures));
            }

            if (adjacencyMatrix.Rank != 2 && adjacencyMatrix.Rank != 3)
            {
                throw new ArgumentException("Adjacency tensor must have rank 2 or 3.", nameof(adjacencyMatrix));
            }

            int adjRows = adjacencyMatrix.Rank == 2 ? adjacencyMatrix.Shape[0] : adjacencyMatrix.Shape[1];
            int adjCols = adjacencyMatrix.Rank == 2 ? adjacencyMatrix.Shape[1] : adjacencyMatrix.Shape[2];
            if (adjRows != adjCols)
            {
                throw new ArgumentException("Adjacency matrix must be square.", nameof(adjacencyMatrix));
            }

            if (adjRows != numNodes)
            {
                throw new ArgumentException($"Adjacency matrix size ({adjRows}) must match number of nodes ({numNodes}).", nameof(adjacencyMatrix));
            }

            if (adjacencyMatrix.Rank == 3)
            {
                int featureBatch = nodeFeatures.Rank == 3 ? nodeFeatures.Shape[0] : 1;
                int adjacencyBatch = adjacencyMatrix.Shape[0];
                if (adjacencyBatch != 1 && adjacencyBatch != featureBatch)
                {
                    throw new ArgumentException("Adjacency batch size must be 1 or match the node feature batch size.", nameof(adjacencyMatrix));
                }
            }
        }

        private Tensor<T> PrepareAdjacency(Tensor<T> adjacencyMatrix, int batchSize)
        {
            int numNodes = adjacencyMatrix.Rank == 2 ? adjacencyMatrix.Shape[0] : adjacencyMatrix.Shape[1];

            if (adjacencyMatrix.Rank == 2)
            {
                var baseAdjacency = _normalizeAdjacency ? NormalizeAdjacency(adjacencyMatrix) : adjacencyMatrix;
                var batchedAdjacency = baseAdjacency.Reshape([1, numNodes, numNodes]);
                if (batchSize <= 1)
                {
                    return batchedAdjacency;
                }

                return Engine.TensorRepeatElements(batchedAdjacency, batchSize, axis: 0);
            }

            int adjBatch = adjacencyMatrix.Shape[0];
            if (adjBatch == 1 && batchSize > 1)
            {
                var baseAdjacency = _normalizeAdjacency ? NormalizeAdjacency(adjacencyMatrix) : adjacencyMatrix;
                return Engine.TensorRepeatElements(baseAdjacency, batchSize, axis: 0);
            }

            if (adjBatch != batchSize)
            {
                throw new ArgumentException("Adjacency batch size must match node feature batch size.");
            }

            return _normalizeAdjacency ? NormalizeAdjacency(adjacencyMatrix) : adjacencyMatrix;
        }

        /// <summary>
        /// The symmetric normalization D^-1/2 A D^-1/2 of one adjacency [N, N] or a batch [B, N, N].
        /// </summary>
        /// <remarks>
        /// An isolated node (degree 0) gets a zero row and column. The old code added a fixed 1e-10 to every
        /// degree, which is zero in low precision, so an isolated node divided by zero there.
        /// </remarks>
        private Tensor<T> NormalizeAdjacency(Tensor<T> adjacency)
        {
            int rank = adjacency.Rank;
            var degrees = Engine.ReduceSum(adjacency, new[] { rank - 1 }, keepDims: false);
            var zero = Engine.TensorEquals(degrees, NumOps.Zero);
            var ones = Tensor<T>.CreateDefault(degrees.Shape.ToArray(), NumOps.One);
            var inverseRoot = Engine.TensorReciprocal(Engine.TensorSqrt(Engine.TensorWhere(zero, ones, degrees)));
            inverseRoot = Engine.TensorWhere(zero, new Tensor<T>(degrees.Shape.ToArray()), inverseRoot);

            var rowShape = adjacency.Shape.ToArray();
            rowShape[rank - 1] = 1;
            var columnShape = adjacency.Shape.ToArray();
            columnShape[rank - 2] = 1;
            var rows = Engine.TensorMultiply(adjacency, Engine.Reshape(inverseRoot, rowShape));
            return Engine.TensorMultiply(rows, Engine.Reshape(inverseRoot, columnShape));
        }

    }


}
