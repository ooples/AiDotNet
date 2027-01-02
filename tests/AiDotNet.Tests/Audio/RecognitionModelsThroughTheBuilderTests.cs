using System;
using System.Linq;
using System.Reflection;
using System.Threading.Tasks;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.Audio;

/// <summary>The rebuilt recognition and transcription models, trained and used through <see cref="AiModelBuilder{T, TInput, TOutput}"/>.</summary>
public class RecognitionModelsThroughTheBuilderTests
{
    [Theory(Timeout = 300000)]
    [InlineData("FDYSED")]
    [InlineData("HTSAT")]
    [InlineData("BEATs")]
    [InlineData("EAT")]
    [InlineData("Data2Vec2")]
    [InlineData("PANNs")]
    [InlineData("OnsetsAndFrames")]
    [InlineData("BasicPitch")]
    [InlineData("TitaNet")]
    [InlineData("CREPE")]
    [InlineData("MarbleNet")]
    [InlineData("Conformer")]
    [InlineData("ConformerCTC")]
    [InlineData("ConformerTransducer")]
    [InlineData("FastConformer")]
    public async Task Model_TrainsPredictsAndCarriesItsStateOver(string name)
    {
        // The generated suite's small model, input and target.
        var fixture = Activator.CreateInstance(typeof(RecognitionModelsThroughTheBuilderTests).Assembly.GetType($"AiDotNet.Tests.ModelFamilyTests.Generated.{name}Tests", throwOnError: true)!)!;
        var number = Member(fixture, "CreateNetwork").ReturnType.GetGenericArguments().Single();
        var run = typeof(RecognitionModelsThroughTheBuilderTests).GetMethod(nameof(Run), BindingFlags.NonPublic | BindingFlags.Static)!.MakeGenericMethod(number);
        await (Task)run.Invoke(null, new[] { fixture })!;
    }

    private static MethodInfo Member(object fixture, string name)
    {
        for (var type = fixture.GetType(); type is not null; type = type.BaseType)
            if (type.GetMethod(name, BindingFlags.NonPublic | BindingFlags.Public | BindingFlags.Instance | BindingFlags.DeclaredOnly) is { } method) return method;
        throw new MissingMethodException(fixture.GetType().Name, name);
    }

    private static async Task Run<T>(object fixture)
    {
        await Task.Yield();
        const int clips = 12;
        var ops = MathHelper.GetNumericOperations<T>();
        NeuralNetworkBase<T> Create() => (NeuralNetworkBase<T>)Member(fixture, "CreateNetwork").Invoke(fixture, null)!;
        double[] Values(Tensor<T> t) => t.ToArray().Select(ops.ToDouble).ToArray();
        using var model = Create();
        var clip = (int[])Member(fixture, "get_InputShape").Invoke(fixture, null)!;
        var random = new Random(5);
        var xShape = new[] { clips }.Concat(clip[0] == 1 || clip.Length >= 3 ? clip.Skip(1) : clip).ToArray();
        var xObj = Member(fixture, "CreateRandomTensor").Invoke(fixture, new object[] { xShape, random });
        var x = Assert.IsAssignableFrom<Tensor<T>>(xObj);
        var untrained = model.Predict(x);
        var y = (Tensor<T>)Member(fixture, "CreateRandomTargetTensor").Invoke(fixture, new object[] { untrained.Shape.ToArray(), random })!;
        var result = await new AiModelBuilder<T, Tensor<T>, Tensor<T>>()
            .ConfigureModel(model)
            .ConfigureDataLoader(AiDotNet.Data.Loaders.DataLoaders.FromTensors(x, y))
            .ConfigureOptimizer(new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(model,
                new AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>> { InitialLearningRate = 1e-3, MaxIterations = 2, BatchSize = 4 }))
            .BuildAsync();
        var trained = result.Predict(x);
        Assert.Equal(untrained.Shape.ToArray(), trained.Shape.ToArray());
        Assert.All(Values(trained), v => Assert.False(double.IsNaN(v) || double.IsInfinity(v)));
        Assert.NotEqual(Values(untrained), Values(trained));

        // The builder's result predicts through a compiled graph with merged layers, which may round the last digits differently.
        var built = Assert.IsAssignableFrom<NeuralNetworkBase<T>>(result.Model);
        double[] direct = Values(built.Predict(x)), served = Values(trained);
        double largest = Math.Max(1, direct.Max(Math.Abs)), rounding = typeof(T) == typeof(double) ? 1e-10 : 1e-5;
        for (int i = 0; i < direct.Length; i++) Assert.InRange(served[i] - direct[i], -rounding * largest, rounding * largest);
        using var restored = Create();
        restored.Deserialize(built.Serialize());
        Assert.Equal(direct, Values(restored.Predict(x)));
        using var clone = (NeuralNetworkBase<T>)built.DeepCopy();
        Assert.Equal(direct, Values(clone.Predict(x)));
    }
}
