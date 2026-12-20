using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.MetaLearning;
using AiDotNet.MetaLearning.Algorithms;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.IntegrationTests.MetaLearning;
using Xunit;

namespace AiDotNet.Tests.UnitTests.MetaLearning;

/// <summary>
/// Issue #2979: gradient-based classification meta-learners defaulted to categorical cross-entropy, which reads the
/// model's outputs as probabilities and clamps them at epsilon. On a network that outputs raw scores, every score at
/// or below zero got no gradient, so the inner loop could not follow the support labels (see
/// <see cref="GradientMetaLearnerRelabelTests"/> for OpenMAML and BayProNet on the relabeled episode). Every one of
/// these learners, built with only a raw-score meta-model, must default to softmax cross-entropy on its scores.
/// </summary>
public class GradientMetaLearnerDefaultLossTests
{
    public static TheoryData<string> Algorithms() => new()
    {
        "ACL",
        "ActiveTransFSL",
        "AutoLoRA",
        "BMAML",
        "BayTransProto",
        "DiscoRL",
        "DynamicTaskSampling",
        "ETPN",
        "FreqPrior",
        "FreqPrompt",
        "HyperCLIP",
        "HyperMAML",
        "ICMFusion",
        "JMP",
        "LFT",
        "LoRARecycle",
        "MAMLPlusPlus",
        "MCL",
        "MOCA",
        "MPTS",
        "MetaCollaborative",
        "MetaDiff",
        "MetaFDMixup",
        "MetaLoRA",
        "MetaLoRABank",
        "MetaPACOH",
        "MetaTask",
        "OML",
        "OpenMAMLPlus",
        "PACOH",
        "RecurrentHyperNet",
        "SDCL",
        "SImPa",
        "SparseMAML",
        "TaskCondHyperNet",
        "UnsupervisedMetaLearn",
        "WarpGrad",
        "iTAML",
    };

    private static NeuralNetwork<double> RawScoreNetwork()
    {
        var net = new NeuralNetwork<double>(new NeuralNetworkArchitecture<double>(InputType.OneDimensional,
            NeuralNetworkTaskType.Regression, inputSize: 3, outputSize: 3,
            layers: new List<ILayer<double>> { new DenseLayer<double>(3) }) { RandomSeed = 3 });
        net.Predict(new Tensor<double>(new[] { 1, 3 }));
        return net;
    }

    private static readonly Assembly Library = typeof(MAMLAlgorithm<,,>).Assembly;

    /// <summary>Builds the algorithm from its options' defaults over a raw-score model, trying the model shapes it accepts.</summary>
    private static object Create(string name)
    {
        var algorithmType = Library.GetTypes().Single(t => t.Name == name + "Algorithm`3");
        var optionsType = Library.GetTypes().Single(t => t.Name == name + "Options`3");
        var candidates = new (Type[] Args, Func<object> Model)[]
        {
            (new[] { typeof(double), typeof(Tensor<double>), typeof(Tensor<double>) }, RawScoreNetwork),
            (new[] { typeof(double), typeof(Matrix<double>), typeof(Tensor<double>) }, () => new TensorEmbeddingModel(3, 3)),
            (new[] { typeof(double), typeof(Matrix<double>), typeof(Vector<double>) }, () => new LinearVectorModel(3)),
        };
        Exception? last = null;
        foreach (var (args, model) in candidates)
        {
            try
            {
                var options = Activator.CreateInstance(optionsType.MakeGenericType(args), model())!;
                return Activator.CreateInstance(algorithmType.MakeGenericType(args), options)!;
            }
            catch (Exception e)
            {
                last = e is TargetInvocationException { InnerException: not null } t ? t.InnerException : e;
            }
        }

        throw new InvalidOperationException($"{name} could not be built over a raw-score model: {last?.Message}", last);
    }

    private static object? Loss(object algorithm)
    {
        for (var type = algorithm.GetType(); type is not null; type = type.BaseType)
        {
            if (type.IsGenericType && type.GetGenericTypeDefinition() == typeof(MetaLearnerBase<,,>))
            {
                return type.GetField("LossFunction", BindingFlags.Instance | BindingFlags.NonPublic)!.GetValue(algorithm);
            }
        }

        throw new InvalidOperationException("Not a MetaLearnerBase.");
    }

    [Theory]
    [Trait("category", "unit")]
    [MemberData(nameof(Algorithms))]
    public void Default_loss_is_softmax_cross_entropy_on_raw_scores(string name)
    {
        var loss = Loss(Create(name));
        Assert.True(loss is CrossEntropyWithLogitsLoss<double>,
            $"{name} defaults to {loss?.GetType().Name}, which reads raw scores as probabilities.");
    }
}
