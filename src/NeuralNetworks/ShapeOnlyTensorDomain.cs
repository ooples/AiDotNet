using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.NeuralNetworks;

/// <summary>
/// Value-domain contract for an input whose values a layer never reads: only its shape (the batch size) is used, as
/// with StyleGAN's learned constant input. Every finite tensor is the same input, so the canonical valid tensor is
/// zeros; a non-finite element is still rejected, because it can only come from a broken producer.
/// </summary>
internal static class ShapeOnlyTensorDomain
{
    private const string ProviderKey = "AiDotNet.NeuralNetworks.ShapeOnly";

    private static readonly Lazy<IDisposable> Registration =
        new(() => InputDomainProviderRegistry.Register(new Provider()));

    public static LayerInputDomain Value
    {
        get
        {
            _ = Registration.Value;
            return LayerInputDomain.Custom(ProviderKey);
        }
    }

    private sealed class Provider : IInputDomainProvider
    {
        public string Key => ProviderKey;

        // The values are never read, so any producer that delivers a tensor of the right shape is accepted.
        public LayerInputDomainCompatibility CompatibilityWith(LayerInputDomain producer) =>
            LayerInputDomainCompatibility.Compatible;

        public void Validate<T>(Tensor<T> input, string ownerName, string portName)
        {
            var engine = AiDotNetEngine.Current;
            var nonFinite = engine.TensorWhere(engine.TensorIsFinite(input), engine.TensorZerosLike(input), engine.TensorOnesLike(input));
            if (engine.TensorCountNonzero(nonFinite) == 0)
                return;
            throw new InputContractViolationException(
                $"{ownerName}.{portName} reads only the shape of its input, but the input holds a non-finite value.",
                portName);
        }

        public Tensor<T> CreateValid<T>(int[] shape, Random random) => new Tensor<T>(shape);

        public Tensor<T> CreateNearby<T>(Tensor<T> input, double epsilon) => new Tensor<T>(input.Shape.ToArray());

        public Tensor<T> CreateInvalid<T>(int[] shape)
        {
            var invalid = MathHelper.GetNumericOperations<T>().FromDouble(double.NaN);
            return Tensor<T>.CreateDefault(shape, invalid);
        }
    }
}
