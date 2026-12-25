using AiDotNet.Classification.Meta;
using AiDotNet.Classification.NaiveBayes;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Models;

/// <summary>Array options of real models survive saving, loading and cloning.</summary>
public sealed class ArrayOptionsOfModelsTests
{
    private static readonly Matrix<double> X = new(new[,] { { 0.0, 1.0 }, { 1.0, 0.0 }, { 0.5, 0.4 }, { 3.0, 4.0 }, { 4.0, 3.0 }, { 3.5, 3.2 } });
    private static readonly Vector<double> Y = new(new[] { 0.0, 0.0, 0.0, 1.0, 1.0, 1.0 });

    [Fact]
    public void NaiveBayes_KeepsItsClassPriors()
    {
        var options = new NaiveBayesOptions<double> { ClassPriors = new[] { 0.9, 0.1 } };
        var model = new GaussianNaiveBayes<double>(options);
        model.Train(X, Y);
        var loaded = new GaussianNaiveBayes<double>();
        loaded.Deserialize(model.Serialize());

        Assert.Equal(options.ClassPriors, Assert.IsType<NaiveBayesOptions<double>>(loaded.GetOptions()).ClassPriors);
        AssertRealCopy(options.ClassPriors, Assert.IsType<NaiveBayesOptions<double>>(((GaussianNaiveBayes<double>)model.Clone()).GetOptions()).ClassPriors);
    }

    [Fact]
    public void Voting_KeepsItsWeights()
    {
        var options = new VotingClassifierOptions<double> { Weights = new[] { 5.0, 1.0 } };
        var model = new VotingClassifier<double>(Members(), options);
        model.Train(X, Y);
        var loaded = new VotingClassifier<double>(Members());
        loaded.Deserialize(model.Serialize());

        Assert.Equal(options.Weights, Assert.IsType<VotingClassifierOptions<double>>(loaded.GetOptions()).Weights);
        AssertRealCopy(options.Weights, Assert.IsType<VotingClassifierOptions<double>>(((VotingClassifier<double>)model.Clone()).GetOptions()).Weights);
    }

    private static IClassifier<double>[] Members() => new IClassifier<double>[] { new GaussianNaiveBayes<double>(), new BernoulliNaiveBayes<double>() };

    private static void AssertRealCopy(double[] original, double[]? copy)
    {
        Assert.Equal(original, copy);
        Assert.NotSame(original, copy);
    }
}
