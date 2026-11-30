using System.Collections.Generic;
using System.Linq;
using AiDotNet.ActivationFunctions;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.NeuralNetworks;

// A copy-on-write clone is built structure-only: its fully connected layers resolve their shapes without allocating
// their weights, then adopt the source's. The clone must take that path (its weight matrix shares the source's
// storage, so no full copy was made) and must hold every tensor with the source's values afterwards, both for layers
// sized at construction and for lazy layers that learn their input size on the first forward.
public class FullyConnectedCopyOnWriteCloneTests
{
    private const int Inputs = 6, Hidden = 10, Outputs = 3;

    private static NeuralNetwork<float> Model(bool lazy)
    {
        var layers = lazy
            ? new List<ILayer<float>>
            {
                new FullyConnectedLayer<float>(Hidden, (IActivationFunction<float>)new ReLUActivation<float>()),
                new FullyConnectedLayer<float>(Outputs, (IActivationFunction<float>?)null),
            }
            : new List<ILayer<float>>
            {
                new FullyConnectedLayer<float>(Inputs, Hidden, new ReLUActivation<float>()),
                new FullyConnectedLayer<float>(Hidden, Outputs, (IActivationFunction<float>?)null),
            };
        var architecture = new NeuralNetworkArchitecture<float>(
            inputType: InputType.OneDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            complexity: NetworkComplexity.Simple,
            inputSize: Inputs,
            outputSize: Outputs,
            layers: layers)
        { RandomSeed = 13 };
        return new NeuralNetwork<float>(architecture);
    }

    private static Tensor<float> Input()
    {
        var x = new Tensor<float>(new[] { 4, Inputs });
        for (int i = 0; i < x.Length; i++) x.SetFlat(i, 0.1f * (i % 7) - 0.3f);
        return x;
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Clone_SharesTheSourceWeights_AndPredictsIdentically(bool lazy)
    {
        var source = Model(lazy);
        var input = Input();
        var expected = source.Predict(input).ToArray();

        var clone = Assert.IsAssignableFrom<NeuralNetworkBase<float>>(source.DeepCopy());

        var sourceLayers = source.Layers.OfType<FullyConnectedLayer<float>>().ToArray();
        var cloneLayers = clone.Layers.OfType<FullyConnectedLayer<float>>().ToArray();
        Assert.Equal(2, sourceLayers.Length);
        Assert.Equal(sourceLayers.Length, cloneLayers.Length);
        for (int l = 0; l < sourceLayers.Length; l++)
        {
            var sourceTensors = sourceLayers[l].GetTrainableParametersWithoutMaterialization();
            var cloneTensors = cloneLayers[l].GetTrainableParametersWithoutMaterialization();
            Assert.Equal(sourceTensors.Count, cloneTensors.Count);
            for (int p = 0; p < sourceTensors.Count; p++)
            {
                Assert.True(cloneTensors[p].Length > 0, $"layer {l} tensor {p} is empty in the clone");
                Assert.Equal(sourceTensors[p].Shape.ToArray(), cloneTensors[p].Shape.ToArray());
                Assert.Equal(sourceTensors[p].ToArray(), cloneTensors[p].ToArray());
            }
            Assert.True(cloneTensors[0].SharesStorageWith(sourceTensors[0]),
                $"layer {l} weights do not share the source storage: the clone was copied, not shared");
        }

        Assert.Equal(expected, clone.Predict(input).ToArray());
    }

    // Inside a structure-only build a resolved layer defers its weights, and still gets them on the first real forward
    // if nothing was adopted into it.
    [Fact]
    public void StructureOnlyResolvedLayer_AllocatesItsWeights_OnTheFirstForward()
    {
        var layer = new FullyConnectedLayer<float>(Outputs, (IActivationFunction<float>?)null);
        using (AiDotNet.Helpers.DeserializationHelper.StructureOnlyLayers())
            layer.ResolveShapesOnly(new[] { 1, Inputs });
        Assert.Equal(0, layer.GetTrainableParametersWithoutMaterialization()[0].Length);

        var output = layer.Forward(Input());

        Assert.Equal(new[] { 4, Outputs }, output.Shape.ToArray());
        Assert.Equal(new[] { Outputs, Inputs }, layer.GetTrainableParametersWithoutMaterialization()[0].Shape.ToArray());
    }

    // Outside cloning a shape-only resolution allocates as it always did, so the parameter count is right at once.
    [Fact]
    public void ShapeOnlyResolvedLayer_OutsideCloning_AllocatesAtResolution()
    {
        var layer = new FullyConnectedLayer<float>(Outputs, (IActivationFunction<float>?)null);
        layer.ResolveShapesOnly(new[] { 1, Inputs });

        Assert.Equal(new[] { Outputs, Inputs }, layer.GetTrainableParametersWithoutMaterialization()[0].Shape.ToArray());
        Assert.Equal(Outputs * Inputs + Outputs, layer.ParameterCount);
    }
}
