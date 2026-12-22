using AiDotNet.Attributes;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Engines.Autodiff;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// Applies an activation function that the user wrote. A saved model stores the name of its class only: after loading, the
/// layer throws until the network receives the object again.
/// </summary>
/// <remarks>
/// The gradient comes from the function's own <c>Derivative</c>, so the function does not have to be written with
/// operations that the gradient tape records.
/// </remarks>
/// <typeparam name="T">The numeric type.</typeparam>
[ElementWiseShape(Note = "Applies the user's function to each element.")]
[AutoParameters]
internal sealed partial class SuppliedActivationLayer<T> : LayerBase<T>, IShapeContract
{
    private string _className;
    private readonly bool _isOutput;
    private IActivationFunction<T>? _function;

    /// <param name="className">The class of the function, for the error message.</param>
    /// <param name="isOutput">Whether it follows the last graph layer.</param>
    public SuppliedActivationLayer([LayerState] string className, [LayerState] bool isOutput)
        : base(new[] { -1 }, new[] { -1 })
    {
        _className = className ?? throw new ArgumentNullException(nameof(className));
        _isOutput = isOutput;
    }

    /// <summary>Whether the layer follows the last graph layer.</summary>
    internal bool IsOutput => _isOutput;

    /// <summary>The class of the function.</summary>
    internal string ClassName => _className;

    /// <summary>Whether the function is present.</summary>
    internal bool HasFunction => _function is not null;

    /// <summary>Sets the function.</summary>
    internal void Use(IActivationFunction<T> function)
    {
        _function = function ?? throw new ArgumentNullException(nameof(function));
        _className = SuppliedParts.NameOf(function);
    }

    /// <inheritdoc/>
    protected internal override ShapeRelationKind OutputShapeRelation => ShapeRelationKind.Identity;

    /// <inheritdoc/>
    public override bool SupportsTraining => false;

    /// <inheritdoc/>
    protected override bool IsShapePreserving => true;

    /// <inheritdoc/>
    protected override void OnFirstForward(Tensor<T> input)
    {
        int[] sampleShape = SampleShapeOf(input.Shape.ToArray());
        ResolveShapes(sampleShape, sampleShape);
    }

    /// <inheritdoc/>
    protected override Tensor<T> ForwardTraced(Tensor<T> input)
    {
        EnsureInitializedFromInput(input);
        if (IsInferringShapes) return new Tensor<T>(input._shape);
        var function = _function ?? throw new InvalidOperationException(SuppliedParts.MissingMessage("activation function", _className));
        if (GradientRecording.IsTrainingTrace)
            throw new InvalidOperationException("A user's activation function cannot be part of a compiled training plan.");
        if (GradientTape<T>.Current is null || NoGradScope<T>.IsSuppressed) return function.Activate(input);
        return new LambdaLayerCustomGradient<T>(
            function.Activate, (values, gradient) => Engine.TensorMultiply(function.Derivative(values), gradient)).Apply(input);
    }

    // The function may compute its values outside the recorded operations, which a replayed plan would freeze.
    internal override string? CompiledTrainingGraphBreakReason => "a user's activation function may run outside the recorded operations";

    internal override string? CompiledInferenceGraphBreakReason => CompiledTrainingGraphBreakReason;

    /// <inheritdoc/>
    public override void ResetState()
    {
        // The layer keeps nothing between calls.
    }
}

/// <summary>Objects that a user hands to a network, and what happens to them when the network is saved and loaded.</summary>
internal static class SuppliedParts
{
    /// <summary>Whether loading a saved network creates an object of this class again.</summary>
    internal static bool IsRestored(Type type) => type.Assembly == typeof(SuppliedParts).Assembly;

    /// <summary>The name stored with a saved network.</summary>
    internal static string NameOf(object part) => part.GetType().ToString();

    /// <summary>What to tell a user whose loaded network misses an object.</summary>
    internal static string MissingMessage(string kind, string className)
        => $"This network was saved with the {kind} {className}, which loading does not create. Set the object again before "
            + "using the network.";
}
