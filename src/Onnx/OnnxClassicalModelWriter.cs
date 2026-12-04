using AiDotNet.ActivationFunctions;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Onnx.Protobuf;
using AiDotNet.Tensors.LinearAlgebra;
using Google.Protobuf;

namespace AiDotNet.Onnx;

/// <summary>
/// The operator patterns classical models share when they are written to ONNX: an affine map, a tree ensemble, a
/// kernel expansion and a dense layer.
/// </summary>
/// <remarks>
/// Everything here works on float32 arrays, the graph's element type. Models convert their own values once and hand
/// them over; nothing in this class depends on the numeric type a model was fitted in.
/// </remarks>
internal static class OnnxClassicalModelWriter
{
    /// <summary>The operator-set domain of ONNX's classical-ML operators.</summary>
    internal const string MlDomain = "ai.onnx.ml";

    /// <summary>
    /// The <c>ai.onnx.ml</c> version the tree ensemble is written against. Version 3 is the last one that defines
    /// <c>TreeEnsembleRegressor</c> with float attributes and is supported by every ONNX Runtime release in use.
    /// </summary>
    internal const long MlOpsetVersion = 3;

    /// <summary><c>y = x · coefficients + intercept</c>, shaped <c>[batch, 1]</c>.</summary>
    internal static string Affine(OnnxGraphBuilder builder, string input, float[] coefficients, float intercept)
    {
        var weights = builder.AddFloatInitializer("linear_coefficients", coefficients, new[] { coefficients.Length, 1 });
        var product = builder.NextTensorName("linear_product");
        builder.AddOp("MatMul", new[] { input, weights }, new[] { product });
        var bias = builder.AddFloatInitializer("linear_intercept", new[] { intercept }, new[] { 1 });
        var output = builder.NextTensorName("linear_out");
        builder.AddOp("Add", new[] { product, bias }, new[] { output });
        return output;
    }

    /// <summary>Keeps the leading <paramref name="count"/> feature columns of a <c>[batch, features]</c> tensor.</summary>
    internal static string LeadingColumns(OnnxGraphBuilder builder, string input, int count)
    {
        var indices = new long[count];
        for (int i = 0; i < count; i++) indices[i] = i;
        return SelectColumns(builder, input, indices);
    }

    /// <summary>Selects feature columns of a <c>[batch, features]</c> tensor, in the order given.</summary>
    internal static string SelectColumns(OnnxGraphBuilder builder, string input, long[] columns)
    {
        var indices = builder.AddInt64Initializer("feature_indices", columns, new[] { columns.Length });
        var output = builder.NextTensorName("selected_features");
        var node = builder.AddOp("Gather", new[] { input, indices }, new[] { output });
        node.Attribute.Add(new AttributeProto { Name = "axis", Type = AttributeProto.Types.AttributeType.Int, I = 1 });
        return output;
    }

    /// <summary><c>y = x * scale + offset</c>, element-wise with scalar constants.</summary>
    internal static string ScaleAndShift(OnnxGraphBuilder builder, string input, float scale, float offset)
    {
        var scaleName = builder.AddFloatInitializer("scale", new[] { scale }, new[] { 1 });
        var scaled = builder.NextTensorName("scaled");
        builder.AddOp("Mul", new[] { input, scaleName }, new[] { scaled });
        var offsetName = builder.AddFloatInitializer("offset", new[] { offset }, new[] { 1 });
        var output = builder.NextTensorName("shifted");
        builder.AddOp("Add", new[] { scaled, offsetName }, new[] { output });
        return output;
    }

    /// <summary>
    /// One dense layer, <c>y = x · weightsᵀ + bias</c>, with <paramref name="weights"/> stored row-major as
    /// <c>[outputs, inputs]</c>.
    /// </summary>
    internal static string Dense(OnnxGraphBuilder builder, string input, float[] weights, float[] bias, int outputs, int inputs)
    {
        var weightName = builder.AddFloatInitializer("dense_W", weights, new[] { outputs, inputs });
        var biasName = builder.AddFloatInitializer("dense_B", bias, new[] { outputs });
        var output = builder.NextTensorName("dense_out");
        var node = builder.AddOp("Gemm", new[] { input, weightName, biasName }, new[] { output });
        node.Attribute.Add(new AttributeProto { Name = "transB", Type = AttributeProto.Types.AttributeType.Int, I = 1 });
        return output;
    }

    /// <summary>
    /// A kernel expansion, <c>y = K(x, supportVectors) · coefficients + bias</c>, shaped <c>[batch, 1]</c>, written
    /// with default-domain operators so it needs no classical-ML operator set.
    /// </summary>
    /// <param name="builder">The graph being built.</param>
    /// <param name="input">The <c>[batch, features]</c> input.</param>
    /// <param name="supportVectors">The support vectors, row-major <c>[count, features]</c>.</param>
    /// <param name="count">The number of support vectors.</param>
    /// <param name="features">The number of features.</param>
    /// <param name="coefficients">One coefficient per support vector.</param>
    /// <param name="bias">The constant term.</param>
    /// <param name="kernel">The kernel.</param>
    /// <param name="gamma">The kernel's gamma.</param>
    /// <param name="coef0">The kernel's independent term (polynomial and sigmoid).</param>
    /// <param name="degree">The polynomial kernel's degree.</param>
    /// <param name="modelName">The exporting model's name, for the exception.</param>
    internal static string KernelExpansion(
        OnnxGraphBuilder builder, string input, float[] supportVectors, int count, int features,
        float[] coefficients, float bias, KernelType kernel, float gamma, float coef0, float degree, string modelName)
    {
        string gram;
        switch (kernel)
        {
            case KernelType.Linear:
                gram = CrossDotProducts(builder, input, supportVectors, count, features);
                break;

            case KernelType.Polynomial:
            {
                var affine = ScaleAndShift(builder, CrossDotProducts(builder, input, supportVectors, count, features), gamma, coef0);
                var exponent = builder.AddFloatInitializer("kernel_degree", new[] { degree }, new[] { 1 });
                gram = builder.NextTensorName("kernel_poly");
                builder.AddOp("Pow", new[] { affine, exponent }, new[] { gram });
                break;
            }

            case KernelType.Sigmoid:
            {
                var affine = ScaleAndShift(builder, CrossDotProducts(builder, input, supportVectors, count, features), gamma, coef0);
                gram = builder.NextTensorName("kernel_sigmoid");
                builder.AddOp("Tanh", new[] { affine }, new[] { gram });
                break;
            }

            case KernelType.RBF:
                gram = NegativeScaledExp(builder, SquaredDistances(builder, input, supportVectors, count, features), gamma);
                break;

            case KernelType.Laplacian:
                gram = NegativeScaledExp(builder, AbsoluteDistances(builder, input, supportVectors, count, features), gamma);
                break;

            default:
                throw new OnnxExportUnsupportedException(
                    modelName,
                    $"The {kernel} kernel has no ONNX form yet. The linear, polynomial, sigmoid, RBF and Laplacian kernels export.");
        }

        var weights = builder.AddFloatInitializer("kernel_coefficients", coefficients, new[] { count, 1 });
        var product = builder.NextTensorName("kernel_product");
        builder.AddOp("MatMul", new[] { gram, weights }, new[] { product });
        var biasName = builder.AddFloatInitializer("kernel_bias", new[] { bias }, new[] { 1 });
        var output = builder.NextTensorName("kernel_out");
        builder.AddOp("Add", new[] { product, biasName }, new[] { output });
        return output;
    }

    /// <summary>A constant <c>[batch, 1]</c> prediction that still depends on the input's batch size.</summary>
    internal static string Constant(OnnxGraphBuilder builder, string input, int features, float value)
    {
        return Affine(builder, input, new float[features], value);
    }

    // x · svᵀ, shaped [batch, count].
    private static string CrossDotProducts(OnnxGraphBuilder builder, string input, float[] supportVectors, int count, int features)
    {
        // Stored transposed, [features, count], so one MatMul gives every pairing.
        var transposed = new float[supportVectors.Length];
        for (int s = 0; s < count; s++)
        {
            for (int f = 0; f < features; f++) transposed[f * count + s] = supportVectors[s * features + f];
        }

        var name = builder.AddFloatInitializer("support_vectors_T", transposed, new[] { features, count });
        var output = builder.NextTensorName("cross_dot");
        builder.AddOp("MatMul", new[] { input, name }, new[] { output });
        return output;
    }

    // ||x - sv||², shaped [batch, count], as ||x||² + ||sv||² - 2 x·sv and clamped at zero against rounding.
    private static string SquaredDistances(OnnxGraphBuilder builder, string input, float[] supportVectors, int count, int features)
    {
        var squared = builder.NextTensorName("x_squared");
        builder.AddOp("Mul", new[] { input, input }, new[] { squared });
        var axes = builder.AddInt64Initializer("axes", new long[] { 1 }, new[] { 1 });
        var inputNorms = builder.NextTensorName("x_norms");
        var reduce = builder.AddOp("ReduceSum", new[] { squared, axes }, new[] { inputNorms });
        reduce.Attribute.Add(new AttributeProto { Name = "keepdims", Type = AttributeProto.Types.AttributeType.Int, I = 1 });

        var norms = new float[count];
        for (int s = 0; s < count; s++)
        {
            double sum = 0.0;
            for (int f = 0; f < features; f++) sum += (double)supportVectors[s * features + f] * supportVectors[s * features + f];
            norms[s] = (float)sum;
        }

        var supportNorms = builder.AddFloatInitializer("support_norms", norms, new[] { 1, count });
        var cross = CrossDotProducts(builder, input, supportVectors, count, features);
        var doubled = builder.NextTensorName("cross_doubled");
        builder.AddOp("Mul", new[] { cross, builder.AddFloatInitializer("two", new[] { 2f }, new[] { 1 }) }, new[] { doubled });
        var sum2 = builder.NextTensorName("norm_sum");
        builder.AddOp("Add", new[] { inputNorms, supportNorms }, new[] { sum2 });
        var raw = builder.NextTensorName("squared_distance_raw");
        builder.AddOp("Sub", new[] { sum2, doubled }, new[] { raw });
        var output = builder.NextTensorName("squared_distance");
        builder.AddOp("Relu", new[] { raw }, new[] { output });
        return output;
    }

    // Σ|x - sv|, shaped [batch, count].
    private static string AbsoluteDistances(OnnxGraphBuilder builder, string input, float[] supportVectors, int count, int features)
    {
        var axis = builder.AddInt64Initializer("axes", new long[] { 1 }, new[] { 1 });
        var expanded = builder.NextTensorName("x_expanded");
        builder.AddOp("Unsqueeze", new[] { input, axis }, new[] { expanded });
        var vectors = builder.AddFloatInitializer("support_vectors", supportVectors, new[] { 1, count, features });
        var difference = builder.NextTensorName("difference");
        builder.AddOp("Sub", new[] { expanded, vectors }, new[] { difference });
        var absolute = builder.NextTensorName("absolute_difference");
        builder.AddOp("Abs", new[] { difference }, new[] { absolute });
        var lastAxis = builder.AddInt64Initializer("axes", new long[] { 2 }, new[] { 1 });
        var output = builder.NextTensorName("absolute_distance");
        var reduce = builder.AddOp("ReduceSum", new[] { absolute, lastAxis }, new[] { output });
        reduce.Attribute.Add(new AttributeProto { Name = "keepdims", Type = AttributeProto.Types.AttributeType.Int, I = 0 });
        return output;
    }

    // exp(-gamma * distance)
    private static string NegativeScaledExp(OnnxGraphBuilder builder, string distance, float gamma)
    {
        var scale = builder.AddFloatInitializer("negative_gamma", new[] { -gamma }, new[] { 1 });
        var scaled = builder.NextTensorName("scaled_distance");
        builder.AddOp("Mul", new[] { distance, scale }, new[] { scaled });
        var output = builder.NextTensorName("kernel_exp");
        builder.AddOp("Exp", new[] { scaled }, new[] { output });
        return output;
    }

    /// <summary>Converts fitted values to the graph's float32 in one bulk cast.</summary>
    internal static float[] ToFloats<T>(Vector<T> values) =>
        values.Length == 0 ? Array.Empty<float>() : Tensor<T>.FromVector(values).Cast<float>().ToArray();

    /// <summary>Converts a matrix to float32 in row-major order in one bulk cast.</summary>
    internal static float[] ToFloats<T>(Matrix<T> matrix) =>
        matrix.Rows == 0 || matrix.Columns == 0 ? Array.Empty<float>() : Tensor<T>.FromMatrix(matrix).Contiguous().Cast<float>().ToArray();

    /// <summary>
    /// Applies an element-wise activation. One outside the supported set has no ONNX form here and is reported by
    /// name.
    /// </summary>
    internal static string Activation<T>(
        OnnxGraphBuilder builder, string input, IActivationFunction<T>? scalar, IVectorActivationFunction<T>? vector, string modelName)
    {
        // A vector activation takes precedence in the models' forward pass. The element-wise ones (ReLU, Tanh, ...)
        // are the same class as their scalar form and map the same way; one that mixes elements (Softmax) does not.
        if (vector is not null)
        {
            scalar = vector as IActivationFunction<T>
                ?? throw new OnnxExportUnsupportedException(
                    modelName, $"The vector activation {vector.GetType().Name} has no ONNX form yet; element-wise activations export.");
        }

        var ops = MathHelper.GetNumericOperations<T>();
        string opType;
        float? alpha = null;
        switch (scalar)
        {
            case null:
            case IdentityActivation<T>:
                return input;
            case LeakyReLUActivation<T> leaky:
                opType = "LeakyRelu";
                alpha = (float)ops.ToDouble(leaky.Alpha);
                break;
            case ELUActivation<T> elu:
                opType = "Elu";
                alpha = (float)ops.ToDouble(elu.Alpha);
                break;
            case ReLUActivation<T>:
                opType = "Relu";
                break;
            case TanhActivation<T>:
                opType = "Tanh";
                break;
            case SigmoidActivation<T>:
                opType = "Sigmoid";
                break;
            default:
                throw new OnnxExportUnsupportedException(
                    modelName,
                    $"The activation {scalar.GetType().Name} has no ONNX form yet. Identity, ReLU, LeakyReLU, ELU, Tanh and Sigmoid export.");
        }

        var output = builder.NextTensorName("activation");
        var node = builder.AddOp(opType, new[] { input }, new[] { output });
        if (alpha.HasValue)
        {
            node.Attribute.Add(new AttributeProto { Name = "alpha", Type = AttributeProto.Types.AttributeType.Float, F = alpha.Value });
        }

        return output;
    }

    /// <summary>
    /// A sum of regression trees plus a base value, shaped <c>[batch, 1]</c>, as one
    /// <c>ai.onnx.ml.TreeEnsembleRegressor</c>.
    /// </summary>
    internal static string TreeEnsemble(OnnxGraphBuilder builder, string input, int features, OnnxTreeEnsemble trees, float baseValue)
    {
        if (trees.TreeCount == 0)
        {
            return Constant(builder, input, features, baseValue);
        }

        builder.RequireOpset(MlDomain, MlOpsetVersion);
        var output = builder.NextTensorName("tree_ensemble_out");
        var node = builder.AddOp("TreeEnsembleRegressor", new[] { input }, new[] { output });
        node.Domain = MlDomain;
        node.Attribute.Add(new AttributeProto { Name = "n_targets", Type = AttributeProto.Types.AttributeType.Int, I = 1 });
        node.Attribute.Add(Text("aggregate_function", "SUM"));
        node.Attribute.Add(Text("post_transform", "NONE"));
        node.Attribute.Add(Floats("base_values", new[] { baseValue }));
        node.Attribute.Add(Ints("nodes_treeids", trees.NodeTreeIds));
        node.Attribute.Add(Ints("nodes_nodeids", trees.NodeIds));
        node.Attribute.Add(Ints("nodes_featureids", trees.NodeFeatureIds));
        node.Attribute.Add(Floats("nodes_values", trees.NodeValues));
        node.Attribute.Add(Ints("nodes_truenodeids", trees.NodeTrueIds));
        node.Attribute.Add(Ints("nodes_falsenodeids", trees.NodeFalseIds));
        var modes = new AttributeProto { Name = "nodes_modes", Type = AttributeProto.Types.AttributeType.Strings };
        foreach (bool leaf in trees.NodeIsLeaf) modes.Strings.Add(ByteString.CopyFromUtf8(leaf ? "LEAF" : "BRANCH_LT"));
        node.Attribute.Add(modes);
        node.Attribute.Add(Ints("target_treeids", trees.TargetTreeIds));
        node.Attribute.Add(Ints("target_nodeids", trees.TargetNodeIds));
        node.Attribute.Add(Ints("target_ids", new long[trees.TargetNodeIds.Count]));
        node.Attribute.Add(Floats("target_weights", trees.TargetWeights));
        return output;
    }

    private static AttributeProto Text(string name, string value) =>
        new() { Name = name, Type = AttributeProto.Types.AttributeType.String, S = ByteString.CopyFromUtf8(value) };

    private static AttributeProto Ints(string name, IEnumerable<long> values)
    {
        var attribute = new AttributeProto { Name = name, Type = AttributeProto.Types.AttributeType.Ints };
        attribute.Ints.AddRange(values);
        return attribute;
    }

    private static AttributeProto Floats(string name, IEnumerable<float> values)
    {
        var attribute = new AttributeProto { Name = name, Type = AttributeProto.Types.AttributeType.Floats };
        attribute.Floats.AddRange(values);
        return attribute;
    }
}

/// <summary>
/// Regression trees flattened into the parallel arrays <c>TreeEnsembleRegressor</c> takes.
/// </summary>
internal sealed class OnnxTreeEnsemble
{
    internal List<long> NodeTreeIds { get; } = new();
    internal List<long> NodeIds { get; } = new();
    internal List<long> NodeFeatureIds { get; } = new();
    internal List<float> NodeValues { get; } = new();
    internal List<long> NodeTrueIds { get; } = new();
    internal List<long> NodeFalseIds { get; } = new();
    internal List<bool> NodeIsLeaf { get; } = new();
    internal List<long> TargetTreeIds { get; } = new();
    internal List<long> TargetNodeIds { get; } = new();
    internal List<float> TargetWeights { get; } = new();

    /// <summary>Gets the number of trees added.</summary>
    internal int TreeCount { get; private set; }

    /// <summary>
    /// Adds one tree whose leaves contribute <c>prediction * weight</c>. A row goes to the left child when its feature
    /// is strictly below the node's split value, the rule the trees are built and predicted with.
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("A tree is a linked structure: each node's split value and leaf prediction is read once as the walk reaches it; there is no array to convert in bulk.")]
    internal void Add<T>(DecisionTreeNode<T>? root, double weight)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        int tree = TreeCount++;
        int nextId = 0;
        // An explicit stack: a tree grown without a depth limit can be deeper than the call stack allows.
        var pending = new Stack<(DecisionTreeNode<T>? Node, int Id)>();
        pending.Push((root, nextId++));
        while (pending.Count > 0)
        {
            var (node, id) = pending.Pop();
            bool leaf = node is null || node.IsLeaf || (node.Left is null && node.Right is null);
            NodeTreeIds.Add(tree);
            NodeIds.Add(id);
            NodeIsLeaf.Add(leaf);
            if (leaf || node is null)
            {
                NodeFeatureIds.Add(0);
                NodeValues.Add(0f);
                NodeTrueIds.Add(0);
                NodeFalseIds.Add(0);
                TargetTreeIds.Add(tree);
                TargetNodeIds.Add(id);
                // A missing node predicts zero, as the tree walk does when it runs off the tree.
                TargetWeights.Add(node is null ? 0f : (float)(ops.ToDouble(node.Prediction) * weight));
                continue;
            }

            int left = nextId++;
            int right = nextId++;
            NodeFeatureIds.Add(node.FeatureIndex);
            NodeValues.Add(ThresholdAtOrAbove(ops.ToDouble(node.SplitValue)));
            NodeTrueIds.Add(left);
            NodeFalseIds.Add(right);
            pending.Push((node.Right, right));
            pending.Push((node.Left, left));
        }
    }

    /// <summary>
    /// The smallest float32 not below <paramref name="threshold"/>. For every float32 input <c>x</c>,
    /// <c>x &lt; threshold</c> in double precision is then the same decision as <c>x &lt; result</c> in float32, so
    /// rounding the threshold never sends a row down the other branch.
    /// </summary>
    internal static float ThresholdAtOrAbove(double threshold)
    {
        float rounded = (float)threshold;
        if (float.IsNaN(rounded) || float.IsInfinity(rounded) || rounded >= threshold)
        {
            return rounded;
        }

        int bits = BitConverter.ToInt32(BitConverter.GetBytes(rounded), 0);
        if (rounded == 0f) return float.Epsilon;
        bits += rounded > 0f ? 1 : -1;
        return BitConverter.ToSingle(BitConverter.GetBytes(bits), 0);
    }
}
