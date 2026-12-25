using AiDotNet.Onnx.Protobuf;

namespace AiDotNet.Deployment.Mobile.CoreML;

/// <summary>
/// Writes an ONNX graph as a Core ML model. A graph built around an ONNX-ML tree ensemble becomes a Core ML tree
/// ensemble regressor; any other graph becomes a Core ML neural network of the N-dimensional layers of
/// specification version 4, one or a few layers per ONNX operator.
/// </summary>
/// <remarks>
/// <para>
/// A Core ML model predicts one example, so the ONNX batch axis is kept at length 1: an ONNX input
/// <c>[batch, features]</c> is the Core ML input <c>[1, features]</c>, and every axis in the graph means what it
/// meant in ONNX. A tree ensemble takes its features as a vector of doubles, the way Core ML's own tree models do.
/// </para>
/// <para>
/// When the graph reads a selection of the input's columns and leaves the input width open, the Core ML input is as
/// wide as the highest column read, since Core ML needs a width.
/// </para>
/// </remarks>
internal static class OnnxToCoreMLConverter
{
    // NeuralNetwork.proto, the layer oneof of NeuralNetworkLayer.
    private const int Activation = 130;
    private const int Unary = 220;
    private const int Copy = 600;
    private const int Sign = 680;
    private const int Erf = 790;
    private const int MinBroadcastable = 870;
    private const int MaxBroadcastable = 875;
    private const int AddBroadcastable = 880;
    private const int PowBroadcastable = 885;
    private const int DivideBroadcastable = 890;
    private const int MultiplyBroadcastable = 900;
    private const int SubtractBroadcastable = 905;
    private const int Gather = 930;
    private const int SoftmaxND = 950;
    private const int BatchedMatMul = 1045;
    private const int LoadConstantND = 1070;
    private const int Squeeze = 1120;
    private const int ExpandDims = 1125;
    private const int ReduceSum = 1270;

    // NeuralNetwork.proto, the NonlinearityType oneof of ActivationParams.
    private const int ActivationReLU = 10;
    private const int ActivationLeakyReLU = 15;
    private const int ActivationTanh = 30;
    private const int ActivationSigmoid = 40;
    private const int ActivationSigmoidHard = 41;
    private const int ActivationELU = 50;
    private const int ActivationSoftsign = 60;
    private const int ActivationSoftplus = 70;

    // NeuralNetwork.proto, UnaryFunctionLayerParams.Operation.
    private const int UnarySqrt = 0;
    private const int UnaryExp = 4;
    private const int UnaryLog = 5;
    private const int UnaryAbs = 6;

    // TreeEnsemble.proto, TreeNode.TreeNodeBehavior.
    private const int BranchOnValueLessThan = 1;
    private const int LeafNode = 6;

    private const string TreeEnsembleOperator = "TreeEnsembleRegressor";

    /// <summary>Converts a serialized ONNX model to a serialized Core ML model.</summary>
    /// <exception cref="NotSupportedException">The graph uses an operator, or a form of one, with no translation here.</exception>
    internal static byte[] Convert(byte[] onnxBytes, CoreMLConfiguration config)
    {
        if (onnxBytes is null) throw new ArgumentNullException(nameof(onnxBytes));
        return Convert(ModelProto.Parser.ParseFrom(onnxBytes), config, null);
    }

    /// <summary>Converts an ONNX model to a serialized Core ML model.</summary>
    /// <param name="model">The ONNX model.</param>
    /// <param name="config">The Core ML settings.</param>
    /// <param name="treeEnsembles">
    /// The double-precision values of the graph's tree ensembles, by the tensor each produces, when the graph was
    /// built here. ONNX holds a tree's split and leaf values as float32, and a Core ML tree compares doubles: with
    /// these the Core ML tree splits exactly where the model's tree does. Without them it uses the ONNX values.
    /// </param>
    /// <exception cref="NotSupportedException">The graph uses an operator, or a form of one, with no translation here.</exception>
    internal static byte[] Convert(
        ModelProto model, CoreMLConfiguration config, IReadOnlyDictionary<string, AiDotNet.Onnx.OnnxTreeEnsembleValues>? treeEnsembles)
    {
        if (model is null) throw new ArgumentNullException(nameof(model));
        if (config is null) throw new ArgumentNullException(nameof(config));

        GraphProto graph = model.Graph ?? throw new NotSupportedException("The ONNX model has no graph to convert to Core ML.");
        var initializers = new Dictionary<string, TensorProto>(StringComparer.Ordinal);
        foreach (TensorProto initializer in graph.Initializer) initializers[initializer.Name] = initializer;

        var inputs = graph.Input.Where(input => !initializers.ContainsKey(input.Name)).ToList();
        if (inputs.Count == 0) throw new NotSupportedException("The ONNX graph has no input to convert to Core ML.");
        if (graph.Output.Count == 0) throw new NotSupportedException("The ONNX graph has no output to convert to Core ML.");

        return graph.Node.Any(node => node.OpType == TreeEnsembleOperator)
            ? TreeEnsemble(graph, initializers, inputs, config, treeEnsembles)
            : NeuralNetwork(graph, initializers, inputs, config);
    }

    // ── Tree ensembles ──────────────────────────────────────────────────────────────────────────────────────────

    private static byte[] TreeEnsemble(
        GraphProto graph,
        Dictionary<string, TensorProto> initializers,
        List<ValueInfoProto> inputs,
        CoreMLConfiguration config,
        IReadOnlyDictionary<string, AiDotNet.Onnx.OnnxTreeEnsembleValues>? exact)
    {
        if (inputs.Count != 1 || graph.Output.Count != 1)
            throw new NotSupportedException("A tree ensemble converts to Core ML with one input and one output.");

        // The graphs the tree models write: an optional selection of input columns, the ensemble, a rename.
        long[]? selected = null;
        NodeProto? ensemble = null;
        foreach (NodeProto node in graph.Node)
        {
            switch (node.OpType)
            {
                case "Gather" when ensemble is null && selected is null && node.Input[0] == inputs[0].Name:
                    if (IntAttribute(node, "axis", 0) != 1)
                        throw new NotSupportedException("A tree ensemble converts to Core ML when its input columns are selected along axis 1.");
                    selected = Longs(Required(initializers, node.Input[1], node));
                    break;
                case TreeEnsembleOperator when ensemble is null:
                    ensemble = node;
                    break;
                case "Identity" when ensemble is not null:
                    break;
                default:
                    throw new NotSupportedException(
                        $"ONNX operator '{node.OpType}' beside a tree ensemble has no Core ML translation; a tree ensemble " +
                        "converts on its own or behind a selection of its input columns.");
            }
        }

        if (ensemble is null) throw new NotSupportedException("The ONNX graph has no tree ensemble.");
        if (IntAttribute(ensemble, "n_targets", 1) != 1)
            throw new NotSupportedException("A tree ensemble with more than one target has no Core ML translation here.");
        if (TextAttribute(ensemble, "aggregate_function", "SUM") != "SUM" || TextAttribute(ensemble, "post_transform", "NONE") != "NONE")
            throw new NotSupportedException("A tree ensemble converts to Core ML when it sums its trees and applies no transform.");

        long[] treeIds = LongsAttribute(ensemble, "nodes_treeids");
        long[] nodeIds = LongsAttribute(ensemble, "nodes_nodeids");
        long[] featureIds = LongsAttribute(ensemble, "nodes_featureids");
        float[] values = FloatsAttribute(ensemble, "nodes_values");
        long[] trueIds = LongsAttribute(ensemble, "nodes_truenodeids");
        long[] falseIds = LongsAttribute(ensemble, "nodes_falsenodeids");
        string[] modes = TextsAttribute(ensemble, "nodes_modes");
        long[] targetTrees = LongsAttribute(ensemble, "target_treeids");
        long[] targetNodes = LongsAttribute(ensemble, "target_nodeids");
        float[] targetWeights = FloatsAttribute(ensemble, "target_weights");
        float[] baseValues = FloatsAttribute(ensemble, "base_values");
        int count = treeIds.Length;
        // Optional in ONNX: without it a missing value goes to the false child.
        long[] missing = LongsAttribute(ensemble, "nodes_missing_value_tracks_true");
        if (missing.Length == 0) missing = new long[count];

        // The values in double precision, node for node and leaf for leaf, when the ensemble was written here.
        double[] splits = values.Select(value => (double)value).ToArray();
        double[] leafValues = targetWeights.Select(value => (double)value).ToArray();
        double baseValue = baseValues.Length > 0 ? baseValues[0] : 0.0;
        if (exact is not null && ensemble.Output.Count > 0 && exact.TryGetValue(ensemble.Output[0], out var known)
            && known.Trees.NodeSplitValues.Count == count && known.Trees.TargetValues.Count == targetWeights.Length)
        {
            splits = known.Trees.NodeSplitValues.ToArray();
            leafValues = known.Trees.TargetValues.ToArray();
            baseValue = known.BaseValue;
        }

        if (nodeIds.Length != count || featureIds.Length != count || values.Length != count || trueIds.Length != count
            || falseIds.Length != count || modes.Length != count || missing.Length != count || targetNodes.Length != targetTrees.Length
            || targetWeights.Length != targetTrees.Length)
        {
            throw new NotSupportedException("The ONNX tree ensemble's node attributes do not agree in length.");
        }

        // What each leaf adds to the prediction.
        var leaves = new Dictionary<(long Tree, long Node), double>();
        for (int i = 0; i < targetTrees.Length; i++)
        {
            var key = (targetTrees[i], targetNodes[i]);
            leaves[key] = (leaves.TryGetValue(key, out double sum) ? sum : 0.0) + leafValues[i];
        }

        long width = 0;
        var parameters = new CoreMLMessage();
        for (int i = 0; i < count; i++)
        {
            var node = new CoreMLMessage().UInt(1, (ulong)treeIds[i]).UInt(2, (ulong)nodeIds[i]);
            if (modes[i] == "LEAF")
            {
                node.Int(3, LeafNode);
                double value = leaves.TryGetValue((treeIds[i], nodeIds[i]), out double leaf) ? leaf : 0.0;
                node.Message(20, new CoreMLMessage().UInt(1, 0).Double(2, value));
            }
            else if (modes[i] == "BRANCH_LT")
            {
                long feature = featureIds[i];
                if (selected is not null)
                {
                    if (feature < 0 || feature >= selected.Length)
                        throw new NotSupportedException("The ONNX tree ensemble reads a column outside the selected ones.");
                    feature = selected[feature];
                }

                if (feature < 0) throw new NotSupportedException("The ONNX tree ensemble reads a negative column index.");
                width = Math.Max(width, feature + 1);
                node.Int(3, BranchOnValueLessThan)
                    .UInt(10, (ulong)feature)
                    .Double(11, splits[i])
                    .UInt(12, (ulong)trueIds[i])
                    .UInt(13, (ulong)falseIds[i])
                    .Bool(14, missing[i] != 0);
            }
            else
            {
                throw new NotSupportedException($"The tree node mode '{modes[i]}' has no Core ML translation here; BRANCH_LT and LEAF convert.");
            }

            parameters.Message(1, node);
        }

        parameters.UInt(2, 1);
        parameters.Doubles(3, new[] { baseValue });

        // The width the graph declares, or, when it is left open, as far as the trees read.
        long declared = Dimension(inputs[0], 1);
        long features = declared > 0 ? declared : Math.Max(width, selected is null ? 1 : selected.Max() + 1);
        string output = graph.Output[0].Name;
        CoreMLMessage description = CoreMLProto.Description(
            new[] { CoreMLProto.ArrayFeature(inputs[0].Name, new[] { features }, CoreMLProto.ArrayDataType.Double) },
            new[] { CoreMLProto.DoubleFeature(output) },
            output,
            config);
        return CoreMLProto.Model(1, description, CoreMLProto.TreeEnsembleRegressorField, new CoreMLMessage().Message(1, parameters));
    }

    // ── Neural networks ─────────────────────────────────────────────────────────────────────────────────────────

    private static byte[] NeuralNetwork(
        GraphProto graph, Dictionary<string, TensorProto> initializers, List<ValueInfoProto> inputs, CoreMLConfiguration config)
    {
        var network = new NetworkWriter(initializers);
        foreach (NodeProto node in graph.Node) network.Add(node);

        var inputFeatures = new List<CoreMLMessage>();
        foreach (ValueInfoProto input in inputs)
        {
            int rank = input.Type?.TensorType?.Shape?.Dim.Count ?? 0;
            if (rank == 0) throw new NotSupportedException($"The ONNX input '{input.Name}' has no shape to give the Core ML input.");
            var shape = new long[rank];
            for (int axis = 0; axis < rank; axis++)
            {
                long dimension = Dimension(input, axis);
                if (dimension > 0) shape[axis] = dimension;
                else if (axis == 0) shape[axis] = 1; // the batch axis: one example
                else if (network.ColumnsRead.TryGetValue(input.Name, out long columns) && axis == 1) shape[axis] = columns;
                else throw new NotSupportedException($"The ONNX input '{input.Name}' leaves axis {axis} open, and Core ML needs its length.");
            }

            inputFeatures.Add(CoreMLProto.ArrayFeature(input.Name, shape, CoreMLProto.ArrayDataType.Float32));
        }

        var outputFeatures = graph.Output
            .Select(output => CoreMLProto.ArrayFeature(output.Name, Array.Empty<long>(), CoreMLProto.ArrayDataType.Float32));
        CoreMLMessage description = CoreMLProto.Description(inputFeatures, outputFeatures, null, config);

        // Field 5, arrayInputShapeMapping = EXACT_ARRAY_MAPPING: an input keeps the rank it is declared with.
        CoreMLMessage layers = network.Layers.Int(5, 1);
        return CoreMLProto.Model(Math.Max(4, config.SpecVersion), description, CoreMLProto.NeuralNetworkField, layers);
    }

    private sealed class NetworkWriter
    {
        private readonly Dictionary<string, TensorProto> _initializers;
        private readonly HashSet<string> _loaded = new(StringComparer.Ordinal);
        private int _next;

        internal NetworkWriter(Dictionary<string, TensorProto> initializers)
        {
            _initializers = initializers;
        }

        internal CoreMLMessage Layers { get; } = new();

        /// <summary>For an input whose columns are selected, how many columns the selection reaches.</summary>
        internal Dictionary<string, long> ColumnsRead { get; } = new(StringComparer.Ordinal);

        internal void Add(NodeProto node)
        {
            string output = node.Output.Count > 0 ? node.Output[0] : throw new NotSupportedException($"ONNX node '{node.OpType}' has no output.");
            switch (node.OpType)
            {
                case "Identity":
                    Layer(Copy, new CoreMLMessage(), output, Operand(node, 0));
                    break;

                case "MatMul":
                    Layer(BatchedMatMul, new CoreMLMessage(), output, Operand(node, 0), Operand(node, 1));
                    break;

                case "Gemm":
                    Gemm(node, output);
                    break;

                case "Add": Binary(AddBroadcastable, node, output); break;
                case "Sub": Binary(SubtractBroadcastable, node, output); break;
                case "Mul": Binary(MultiplyBroadcastable, node, output); break;
                case "Div": Binary(DivideBroadcastable, node, output); break;
                case "Pow": Binary(PowBroadcastable, node, output); break;
                case "Min": Binary(MinBroadcastable, node, output); break;
                case "Max": Binary(MaxBroadcastable, node, output); break;

                case "Neg":
                    Layer(MultiplyBroadcastable, new CoreMLMessage(), output, Operand(node, 0), Constant(-1f));
                    break;

                case "Abs": UnaryFunction(UnaryAbs, output, Operand(node, 0)); break;
                case "Sqrt": UnaryFunction(UnarySqrt, output, Operand(node, 0)); break;
                case "Exp": UnaryFunction(UnaryExp, output, Operand(node, 0)); break;
                case "Log": UnaryFunction(UnaryLog, output, Operand(node, 0)); break;
                case "Erf": Layer(Erf, new CoreMLMessage(), output, Operand(node, 0)); break;
                case "Sign": Layer(Sign, new CoreMLMessage(), output, Operand(node, 0)); break;

                case "Relu": Activate(ActivationReLU, new CoreMLMessage(), output, Operand(node, 0)); break;
                case "Tanh": Activate(ActivationTanh, new CoreMLMessage(), output, Operand(node, 0)); break;
                case "Sigmoid": Activate(ActivationSigmoid, new CoreMLMessage(), output, Operand(node, 0)); break;
                case "Softplus": Activate(ActivationSoftplus, new CoreMLMessage(), output, Operand(node, 0)); break;
                case "Softsign": Activate(ActivationSoftsign, new CoreMLMessage(), output, Operand(node, 0)); break;
                case "LeakyRelu":
                    Activate(ActivationLeakyReLU, new CoreMLMessage().Float(1, FloatAttribute(node, "alpha", 0.01f)), output, Operand(node, 0));
                    break;
                case "Elu":
                    Activate(ActivationELU, new CoreMLMessage().Float(1, FloatAttribute(node, "alpha", 1f)), output, Operand(node, 0));
                    break;
                case "HardSigmoid":
                    // min(max(alpha · x + beta, 0), 1) in both formats.
                    Activate(
                        ActivationSigmoidHard,
                        new CoreMLMessage().Float(1, FloatAttribute(node, "alpha", 0.2f)).Float(2, FloatAttribute(node, "beta", 0.5f)),
                        output,
                        Operand(node, 0));
                    break;

                case "Selu":
                {
                    // gamma · ELU_alpha(x)
                    string elu = Temporary("selu");
                    Activate(ActivationELU, new CoreMLMessage().Float(1, FloatAttribute(node, "alpha", 1.67326319217681884765625f)), elu, Operand(node, 0));
                    Layer(MultiplyBroadcastable, new CoreMLMessage(), output, elu, Constant(FloatAttribute(node, "gamma", 1.05070102214813232421875f)));
                    break;
                }

                case "Celu":
                {
                    // max(0, x) + min(0, alpha · (exp(x / alpha) − 1)) is alpha · ELU_1(x / alpha).
                    float alpha = FloatAttribute(node, "alpha", 1f);
                    string scaled = Temporary("celu");
                    Layer(MultiplyBroadcastable, new CoreMLMessage(), scaled, Operand(node, 0), Constant(1f / alpha));
                    string elu = Temporary("celu");
                    Activate(ActivationELU, new CoreMLMessage().Float(1, 1f), elu, scaled);
                    Layer(MultiplyBroadcastable, new CoreMLMessage(), output, elu, Constant(alpha));
                    break;
                }

                case "ThresholdedRelu":
                {
                    // x where x > alpha, else 0. Core ML's own thresholded ReLU keeps x at x = alpha, so the
                    // strict comparison is written out: x · max(sign(x − alpha), 0).
                    string input = Operand(node, 0);
                    string shifted = Temporary("threshold");
                    Layer(SubtractBroadcastable, new CoreMLMessage(), shifted, input, Constant(FloatAttribute(node, "alpha", 1f)));
                    string sign = Temporary("threshold");
                    Layer(Sign, new CoreMLMessage(), sign, shifted);
                    string mask = Temporary("threshold");
                    Activate(ActivationReLU, new CoreMLMessage(), mask, sign);
                    Layer(MultiplyBroadcastable, new CoreMLMessage(), output, input, mask);
                    break;
                }

                case "Softmax":
                    // Along one axis, the last by default, from opset 13 on in ONNX and in Core ML's softmaxND.
                    Layer(SoftmaxND, new CoreMLMessage().Int(1, IntAttribute(node, "axis", -1)), output, Operand(node, 0));
                    break;

                case "Unsqueeze":
                    Layer(ExpandDims, new CoreMLMessage().Ints(1, Axes(node)), output, Operand(node, 0));
                    break;

                case "Squeeze":
                {
                    long[] axes = Axes(node);
                    CoreMLMessage parameters = axes.Length > 0 ? new CoreMLMessage().Ints(1, axes) : new CoreMLMessage().Bool(2, true);
                    Layer(Squeeze, parameters, output, Operand(node, 0));
                    break;
                }

                case "ReduceSum":
                {
                    long[] axes = Axes(node);
                    bool keep = IntAttribute(node, "keepdims", 1) != 0;
                    CoreMLMessage parameters = axes.Length > 0
                        ? new CoreMLMessage().Ints(1, axes).Bool(2, keep)
                        : new CoreMLMessage().Bool(2, keep).Bool(3, true);
                    Layer(ReduceSum, parameters, output, Operand(node, 0));
                    break;
                }

                case "Gather":
                {
                    long axis = IntAttribute(node, "axis", 0);
                    if (node.Input.Count > 1 && _initializers.TryGetValue(node.Input[1], out TensorProto? indices) && axis == 1)
                    {
                        long reach = Longs(indices).DefaultIfEmpty(0).Max() + 1;
                        ColumnsRead[node.Input[0]] = Math.Max(reach, ColumnsRead.TryGetValue(node.Input[0], out long seen) ? seen : 0);
                    }

                    Layer(Gather, new CoreMLMessage().Int(1, axis), output, Operand(node, 0), Operand(node, 1));
                    break;
                }

                default:
                    throw new NotSupportedException(
                        $"ONNX operator '{node.OpType}' has no Core ML translation here. These convert: Identity, MatMul, Gemm, Add, " +
                        "Sub, Mul, Div, Pow, Min, Max, Neg, Abs, Sqrt, Exp, Log, Erf, Sign, Relu, LeakyRelu, Elu, Selu, Celu, " +
                        "ThresholdedRelu, Tanh, Sigmoid, HardSigmoid, Softplus, Softsign, Softmax, Unsqueeze, Squeeze, ReduceSum, Gather " +
                        "and the ONNX-ML TreeEnsembleRegressor.");
            }
        }

        private void Binary(int field, NodeProto node, string output)
        {
            if (node.Input.Count != 2)
                throw new NotSupportedException($"ONNX operator '{node.OpType}' converts to Core ML with two inputs; this one has {node.Input.Count}.");
            Layer(field, new CoreMLMessage(), output, Operand(node, 0), Operand(node, 1));
        }

        private void Gemm(NodeProto node, string output)
        {
            if (FloatAttribute(node, "alpha", 1f) != 1f || FloatAttribute(node, "beta", 1f) != 1f)
                throw new NotSupportedException("An ONNX Gemm converts to Core ML when its alpha and beta are 1.");

            var product = new CoreMLMessage();
            if (IntAttribute(node, "transA", 0) != 0) product.Bool(1, true);
            if (IntAttribute(node, "transB", 0) != 0) product.Bool(2, true);
            bool biased = node.Input.Count > 2 && node.Input[2].Length > 0;
            string matmul = biased ? Temporary("gemm") : output;
            Layer(BatchedMatMul, product, matmul, Operand(node, 0), Operand(node, 1));
            if (biased) Layer(AddBroadcastable, new CoreMLMessage(), output, matmul, Operand(node, 2));
        }

        // z = scale · x + shift, then the operation. Core ML's own converter writes alpha 1 and epsilon 1e-6.
        private void UnaryFunction(int operation, string output, string input) =>
            Layer(Unary, new CoreMLMessage().Int(1, operation).Float(2, 1f).Float(3, 1e-6f).Float(5, 1f), output, input);

        private void Activate(int kind, CoreMLMessage parameters, string output, string input) =>
            Layer(Activation, new CoreMLMessage().Message(kind, parameters), output, input);

        private void Layer(int field, CoreMLMessage parameters, string output, params string[] inputs)
        {
            var layer = new CoreMLMessage().Text(1, $"layer_{_next++}");
            foreach (string input in inputs) layer.Text(2, input);
            layer.Text(3, output).Message(field, parameters);
            Layers.Message(1, layer);
        }

        private string Temporary(string prefix) => $"__{prefix}_{_next}_{_loaded.Count}";

        // The name of a node input as a Core ML tensor. A graph initializer is loaded as a constant the first time
        // it is used.
        private string Operand(NodeProto node, int index)
        {
            if (index >= node.Input.Count || node.Input[index].Length == 0)
                throw new NotSupportedException($"ONNX operator '{node.OpType}' is missing input {index}.");
            string name = node.Input[index];
            if (_initializers.TryGetValue(name, out TensorProto? tensor) && _loaded.Add(name))
            {
                long[] shape = tensor.Dims.Count > 0 ? tensor.Dims.ToArray() : new[] { 1L };
                LoadConstant(name, shape, Floats(tensor));
            }

            return name;
        }

        private string Constant(float value)
        {
            string name = $"__constant_{_next}_{_loaded.Count}";
            _loaded.Add(name);
            LoadConstant(name, new[] { 1L }, new[] { value });
            return name;
        }

        private void LoadConstant(string name, long[] shape, float[] data)
        {
            var parameters = new CoreMLMessage();
            foreach (long dimension in shape) parameters.UInt(1, (ulong)dimension);
            parameters.Message(2, new CoreMLMessage().Floats(1, data));
            Layer(LoadConstantND, parameters, name);
        }

        // The axes of an operator: its second input from opset 13, an attribute before.
        private long[] Axes(NodeProto node)
        {
            if (node.Input.Count > 1 && node.Input[1].Length > 0) return Longs(Required(_initializers, node.Input[1], node));
            return LongsAttribute(node, "axes");
        }
    }

    // ── ONNX accessors ──────────────────────────────────────────────────────────────────────────────────────────

    private static TensorProto Required(Dictionary<string, TensorProto> initializers, string name, NodeProto node) =>
        initializers.TryGetValue(name, out TensorProto? tensor)
            ? tensor
            : throw new NotSupportedException(
                $"ONNX operator '{node.OpType}' takes '{name}' from another node; it converts to Core ML when that input is a constant.");

    private static long Dimension(ValueInfoProto value, int axis)
    {
        var dimensions = value.Type?.TensorType?.Shape?.Dim;
        if (dimensions is null || axis >= dimensions.Count) return 0;
        var dimension = dimensions[axis];
        return dimension.ValueCase == TensorShapeProto.Types.Dimension.ValueOneofCase.DimValue ? dimension.DimValue : 0;
    }

    private static float[] Floats(TensorProto tensor)
    {
        switch ((TensorProto.Types.DataType)tensor.DataType)
        {
            case TensorProto.Types.DataType.Float:
                if (tensor.FloatData.Count > 0) return tensor.FloatData.ToArray();
                return Raw(tensor, sizeof(float), (bytes, offset) => BitConverter.ToSingle(bytes, offset));
            case TensorProto.Types.DataType.Double:
                if (tensor.DoubleData.Count > 0) return tensor.DoubleData.Select(value => (float)value).ToArray();
                return Raw(tensor, sizeof(double), (bytes, offset) => (float)BitConverter.ToDouble(bytes, offset));
            case TensorProto.Types.DataType.Int64:
            case TensorProto.Types.DataType.Int32:
                return Longs(tensor).Select(value => (float)value).ToArray();
            default:
                throw new NotSupportedException(
                    $"The ONNX constant '{tensor.Name}' has element type {(TensorProto.Types.DataType)tensor.DataType}, which has no Core ML translation here.");
        }
    }

    private static long[] Longs(TensorProto tensor)
    {
        switch ((TensorProto.Types.DataType)tensor.DataType)
        {
            case TensorProto.Types.DataType.Int64:
                if (tensor.Int64Data.Count > 0) return tensor.Int64Data.ToArray();
                return Raw(tensor, sizeof(long), (bytes, offset) => BitConverter.ToInt64(bytes, offset));
            case TensorProto.Types.DataType.Int32:
                if (tensor.Int32Data.Count > 0) return tensor.Int32Data.Select(value => (long)value).ToArray();
                return Raw(tensor, sizeof(int), (bytes, offset) => (long)BitConverter.ToInt32(bytes, offset));
            default:
                throw new NotSupportedException(
                    $"The ONNX constant '{tensor.Name}' has element type {(TensorProto.Types.DataType)tensor.DataType} where integers are needed.");
        }
    }

    // ONNX raw data is little-endian, as BitConverter reads on every platform .NET runs these exports on.
    private static TValue[] Raw<TValue>(TensorProto tensor, int size, Func<byte[], int, TValue> read)
    {
        byte[] bytes = tensor.RawData.ToByteArray();
        if (!BitConverter.IsLittleEndian) throw new NotSupportedException("Raw ONNX constants are read on little-endian platforms.");
        var values = new TValue[bytes.Length / size];
        for (int i = 0; i < values.Length; i++) values[i] = read(bytes, i * size);
        return values;
    }

    private static AttributeProto? Attribute(NodeProto node, string name) =>
        node.Attribute.FirstOrDefault(attribute => attribute.Name == name);

    private static long IntAttribute(NodeProto node, string name, long fallback) => Attribute(node, name)?.I ?? fallback;

    private static float FloatAttribute(NodeProto node, string name, float fallback) => Attribute(node, name)?.F ?? fallback;

    private static string TextAttribute(NodeProto node, string name, string fallback) =>
        Attribute(node, name)?.S.ToStringUtf8() ?? fallback;

    private static long[] LongsAttribute(NodeProto node, string name) =>
        Attribute(node, name)?.Ints.ToArray() ?? Array.Empty<long>();

    private static float[] FloatsAttribute(NodeProto node, string name) =>
        Attribute(node, name)?.Floats.ToArray() ?? Array.Empty<float>();

    private static string[] TextsAttribute(NodeProto node, string name) =>
        Attribute(node, name)?.Strings.Select(text => text.ToStringUtf8()).ToArray() ?? Array.Empty<string>();
}
