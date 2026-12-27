using System;
using System.Threading.Tasks;
using AiDotNet;
using AiDotNet.ActivationFunctions;
using AiDotNet.Data.Loaders;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Preprocessing;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tokenization;
using Xunit;
using Builder = AiDotNet.AiModelBuilder<float, AiDotNet.Tensors.LinearAlgebra.Tensor<float>, AiDotNet.Tensors.LinearAlgebra.Tensor<float>>;
using Result = AiDotNet.Models.Results.AiModelResult<float, AiDotNet.Tensors.LinearAlgebra.Tensor<float>, AiDotNet.Tensors.LinearAlgebra.Tensor<float>>;

namespace AiDotNet.Tests.IntegrationTests.Training
{
    /// <summary>What a result applies around its model survives a copy and a save, or the save says that it does not.</summary>
    public class PartsBesideTheModelTests
    {
        [Fact(Timeout = 120000)]
        public async Task Postprocessing_IsKeptByCopiesAndFiles()
        {
            var x = Rows();
            var result = await Build(builder => builder.ConfigurePostprocessing(new Shift()));
            var expected = result.Predict(x).ToArray();

            var opened = new Builder().DeserializeModel(result.Serialize());
            var copy = Assert.IsType<Result>(result.DeepCopy());

            Assert.All(expected, value => Assert.True(value > 50f));
            Assert.Equal(expected, opened.Predict(x).ToArray());
            Assert.Equal(expected, copy.Predict(x).ToArray());
        }

        // A file cannot name a type of the user's own, so opening it would fail.
        [Fact(Timeout = 120000)]
        public async Task PostprocessingThatCannotBeOpenedAgain_IsNotSaved()
        {
            var result = await Build(builder => builder.ConfigurePostprocessing(new UsersOwn.Shift()));

            var error = Assert.Throws<InvalidOperationException>(() => result.Serialize());

            Assert.Contains("postprocessing step Shift", error.Message);
        }

        [Fact(Timeout = 120000)]
        public async Task ATokenizer_IsReportedAsNotSaved()
        {
            var plain = await Build(_ => { });
            var result = await Build(_ => { });
            result.AttachTokenizer(AiDotNet.Tokenization.Algorithms.CharacterTokenizer.CreateAscii());

            var opened = new Builder().DeserializeModel(result.Serialize());

            Assert.Contains(opened.TrainingNotices, notice => notice.Contains("ConfigureTokenizer"));
            Assert.Throws<InvalidOperationException>(() => opened.Tokenize("a"));
            Assert.DoesNotContain(new Builder().DeserializeModel(plain.Serialize()).TrainingNotices, notice => notice.Contains("not in the saved file"));
        }

        private static Tensor<float> Rows()
        {
            var x = new Tensor<float>(new[] { 12, 3 });
            for (int i = 0; i < x.Length; i++) x[i / 3, i % 3] = i % 5 * 0.1f;
            return x;
        }

        private static async Task<Result> Build(Action<IAiModelBuilder<float, Tensor<float>, Tensor<float>>> configure)
        {
            var y = new Tensor<float>(new[] { 12, 1 });
            var builder = new Builder()
                .ConfigureModel(new FeedForwardNeuralNetwork<float>(
                    new NeuralNetworkArchitecture<float>(
                        InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 3, outputSize: 1,
                        layers: new System.Collections.Generic.List<ILayer<float>>
                        {
                            new DenseLayer<float>(1, activationFunction: new IdentityActivation<float>()),
                        }),
                    lossFunction: new MeanSquaredErrorLoss<float>()))
                .ConfigureDataLoader(DataLoaders.FromTensors(Rows(), y));
            configure(builder);
            return await builder.BuildAsync();
        }

        /// <summary>Adds a constant that is a part of its fitted state.</summary>
        public class Shift : TransformerBase<float, Tensor<float>, Tensor<float>>
        {
            private float _shift;

            public override bool SupportsInverseTransform => false;

            protected override void FitCore(Tensor<float> data) => _shift = 100f;

            protected override Tensor<float> TransformCore(Tensor<float> data)
            {
                var moved = new Tensor<float>(data.Shape.ToArray());
                var values = data.ToArray();
                for (int i = 0; i < values.Length; i++) moved.SetFlat(i, values[i] + _shift);
                return moved;
            }
        }
    }
}

namespace UsersOwn
{
    public sealed class Shift : AiDotNet.Tests.IntegrationTests.Training.PartsBesideTheModelTests.Shift
    {
    }
}
