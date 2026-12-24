using System.Reflection;
using AiDotNet.Enums;
using AiDotNet.Finance.Risk;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Finance;

/// <summary>NeuralVaR keeps the loss it resolved to itself, so models sharing options each choose their own.</summary>
public class NeuralVaRSharedOptionsTests
{
    private static NeuralVaROptions<double> Options() => new() { NumFeatures = 4, Seed = 3 };

    private static NeuralVaR<double> Model(NeuralVaROptions<double> options, ILossFunction<double>? loss = null) => new(
        new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 4, outputSize: 1),
        options, lossFunction: loss);

    private static object? Loss(NeuralVaR<double> model) => typeof(NeuralVaR<double>)
        .GetField("_lossFunction", BindingFlags.Instance | BindingFlags.NonPublic)?.GetValue(model);

    [Fact]
    public void A_loss_given_to_one_model_does_not_reach_the_next_one()
    {
        var shared = Options();
        string before = OptionsText.Of(shared);
        using var custom = Model(shared, new MeanAbsoluteErrorLoss<double>());
        using var standard = Model(shared);
        Assert.IsType<MeanAbsoluteErrorLoss<double>>(Loss(custom));
        Assert.IsType<QuantileLoss<double>>(Loss(standard));
        Assert.Equal(before, OptionsText.Of(shared));

        // A copy keeps the loss although the options no longer carry it.
        using var copy = Assert.IsType<NeuralVaR<double>>(custom.DeepCopy());
        Assert.IsType<MeanAbsoluteErrorLoss<double>>(Loss(copy));
    }

    [Fact]
    public void Models_sharing_options_train_like_models_on_their_own()
    {
        var x = new Tensor<double>(new[] { 8, 4 });
        var y = new Tensor<double>(new[] { 8, 1 });
        for (int i = 0; i < x.Length; i++) x[i / 4, i % 4] = Math.Sin(i);
        for (int i = 0; i < 8; i++) y[i, 0] = Math.Cos(i);
        double[] Trained(NeuralVaROptions<double> options)
        {
            using var model = Model(options);
            for (int i = 0; i < 3; i++) model.Train(x, y);
            return model.Predict(x).ToArray();
        }

        var shared = Options();
        string before = OptionsText.Of(shared);
        double[] first = Trained(shared), second = Trained(shared);
        Assert.Equal(Trained(Options()), first);
        Assert.Equal(first, second);
        Assert.Equal(before, OptionsText.Of(shared));
    }
}
