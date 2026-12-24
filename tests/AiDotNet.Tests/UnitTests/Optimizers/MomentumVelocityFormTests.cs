using System.Collections.Generic;
using System.Linq;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Moq;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Optimizers;

/// <summary>
/// Where the learning rate enters the momentum update, checked with a rate that changes at every step. The expected values
/// are torch 2.9.1's (torch.optim.SGD and RMSprop, float64, with param_groups[0]['lr'] set before each step); those of the
/// classic form, which keeps the rate in the velocity, are its two-line recurrence run in Python.
/// </summary>
public class MomentumVelocityFormTests
{
    private static readonly double[] Rates = { 0.1, 0.05, 0.2, 0.01, 0.08, 0.02 };

    private static readonly double[][] Gradients =
    {
        new[] { 0.5, -1.25, 2.0 }, new[] { -0.75, 0.4, 1.0 }, new[] { 1.5, 0.2, -0.6 },
        new[] { 0.3, -0.9, 0.8 }, new[] { -1.1, 0.7, 0.45 }, new[] { 0.6, -0.35, -1.4 },
    };

    private static GradientBasedOptimizerBase<double, Tensor<double>, Tensor<double>> Create(string kind, bool? classic = null)
    {
        GradientBasedOptimizerBase<double, Tensor<double>, Tensor<double>> RmsProp(bool centered)
        {
            var options = Configured(new RootMeanSquarePropagationOptimizerOptions<double, Tensor<double>, Tensor<double>>
            {
                Decay = 0.9, Epsilon = 1e-8, Momentum = 0.9, Centered = centered,
            });
            if (classic is { } form) options.VelocityIncludesLearningRate = form;
            return new RootMeanSquarePropagationOptimizer<double, Tensor<double>, Tensor<double>>(null, options);
        }

        switch (kind)
        {
            case "Momentum":
                var options = Configured(new MomentumOptimizerOptions<double, Tensor<double>, Tensor<double>>());
                if (classic is { } form) options.VelocityIncludesLearningRate = form;
                return new MomentumOptimizer<double, Tensor<double>, Tensor<double>>(null, options);
            case "Nesterov":
                return new NesterovAcceleratedGradientOptimizer<double, Tensor<double>, Tensor<double>>(null,
                    Configured(new NesterovAcceleratedGradientOptimizerOptions<double, Tensor<double>, Tensor<double>>()));
            case "RMSProp":
                return RmsProp(centered: false);
            default:
                return RmsProp(centered: true);
        }
    }

    private static TOptions Configured<TOptions>(TOptions options)
        where TOptions : GradientBasedOptimizerOptions<double, Tensor<double>, Tensor<double>>
    {
        options.InitialLearningRate = 0.1;
        options.InitialMomentum = 0.9;
        options.UseAdaptiveMomentum = false;
        options.UseAdaptiveLearningRate = false;
        options.EnableGradientClipping = false;
        return options;
    }

    private static Tensor<double> Start() => new(new[] { 1.0, -2.0, 0.5 }, new[] { 3 });

    private static void Steps(GradientBasedOptimizerBase<double, Tensor<double>, Tensor<double>> optimizer,
        Tensor<double> parameter, int from, int to)
    {
        for (int s = from; s < to; s++)
        {
            optimizer.SetScheduledLearningRate(Rates[s]);
            var gradient = new Tensor<double>((double[])Gradients[s].Clone(), new[] { 3 });
            optimizer.Step(new TapeStepContext<double>(new[] { parameter },
                new Dictionary<Tensor<double>, Tensor<double>> { [parameter] = gradient }, 0.0));
        }
    }

    private static void AssertValues(double[] expected, Tensor<double> actual, int precision = 12)
    {
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], actual[i], precision);
    }

    [Theory]
    [InlineData("Momentum", 0.6766326, -1.68147805, -0.4883496)]
    [InlineData("Nesterov", 0.46946934, -1.688330245, -0.53551464)]
    [InlineData("RMSProp", -0.06357440683553274, -1.2005090740909339, -1.0403532075548434)]
    public void WithAChangingRate_MatchesPyTorch(string kind, double p0, double p1, double p2)
    {
        var parameter = Start();
        Steps(Create(kind), parameter, 0, Rates.Length);
        AssertValues(new[] { p0, p1, p2 }, parameter);
    }

    [Theory]
    [InlineData("Momentum", 0.03465675, -1.70877325, -0.291273)]
    [InlineData("RMSProp", -1.5911280707196331, -1.2363191894458134, -0.7665947938788924)]
    public void ClassicForm_KeepsEachGradientAtItsOwnRate(string kind, double p0, double p1, double p2)
    {
        var parameter = Start();
        Steps(Create(kind, classic: true), parameter, 0, Rates.Length);
        AssertValues(new[] { p0, p1, p2 }, parameter);
    }

    /// <summary>
    /// State saved by 0.236.1, whose velocity carried the rate: the first resumed step is the one that version would have
    /// taken, and the steps after it follow PyTorch's form.
    /// </summary>
    [Theory]
    [InlineData("Momentum", false)]
    [InlineData("Momentum", true)]
    [InlineData("RMSProp", false)]
    [InlineData("CenteredRMSProp", false)]
    public void StateOfAnEarlierVersion_Continues(string kind, bool savedAgainBeforeStepping)
    {
        var earlier = Create(kind, classic: true);
        var parameter = Start();
        Steps(earlier, parameter, 0, 3);
        byte[] state = AsWrittenBy0236(earlier.Serialize());
        var resumed = new Tensor<double>(parameter.ToArray(), new[] { 3 });

        var restored = Create(kind);
        restored.Deserialize(state);
        if (savedAgainBeforeStepping)
        {
            byte[] again = restored.Serialize();
            restored = Create(kind);
            restored.Deserialize(again);
        }

        Steps(restored, resumed, 3, 4);
        Steps(earlier, parameter, 3, 4);
        AssertValues(parameter.ToArray(), resumed);

        if (kind == "Momentum")
        {
            // v after the resumed step is (old v)/η; recover it from the step itself and go on in PyTorch's form.
            var before = Start();
            var reference = Create(kind, classic: true);
            Steps(reference, before, 0, 3);
            var expected = resumed.ToArray();
            for (int i = 0; i < 3; i++)
            {
                double v = (before[i] - expected[i]) / Rates[3];
                for (int s = 4; s < Rates.Length; s++)
                {
                    v = 0.9 * v + Gradients[s][i];
                    expected[i] -= Rates[s] * v;
                }
            }

            Steps(restored, resumed, 4, Rates.Length);
            AssertValues(expected, resumed, 10);
        }
    }

    /// <summary>An optimizer configured with the classic form keeps it, and the saved velocity, unchanged.</summary>
    [Theory]
    [InlineData("Momentum")]
    [InlineData("RMSProp")]
    public void StateOfAnEarlierVersion_InTheClassicForm_ContinuesUnchanged(string kind)
    {
        var earlier = Create(kind, classic: true);
        var parameter = Start();
        Steps(earlier, parameter, 0, 3);
        byte[] state = AsWrittenBy0236(earlier.Serialize());
        var resumed = new Tensor<double>(parameter.ToArray(), new[] { 3 });

        var restored = Create(kind, classic: true);
        restored.Deserialize(state);

        Steps(earlier, parameter, 3, Rates.Length);
        Steps(restored, resumed, 3, Rates.Length);
        AssertValues(parameter.ToArray(), resumed);
    }

    [Fact]
    public void StateOfAnEarlierVersion_AtARateOfZero_IsRefused()
    {
        var earlier = Create("Momentum", classic: true);
        var parameter = Start();
        Steps(earlier, parameter, 0, 3);
        var restored = Create("Momentum");
        restored.Deserialize(AsWrittenBy0236(earlier.Serialize()));
        restored.SetScheduledLearningRate(0.0);

        var gradient = new Tensor<double>((double[])Gradients[3].Clone(), new[] { 3 });
        var refused = Assert.Throws<InvalidOperationException>(() => restored.Step(new TapeStepContext<double>(
            new[] { parameter }, new Dictionary<Tensor<double>, Tensor<double>> { [parameter] = gradient }, 0.0)));
        Assert.Contains("VelocityIncludesLearningRate", refused.Message);
    }

    [Theory]
    [InlineData(OptimizerKind.SgdMomentum)]
    [InlineData(OptimizerKind.RmsProp)]
    public void Recipe_ChoosesTheVelocityForm(OptimizerKind kind)
    {
        var model = new Mock<IFullModel<double, object, object>>().Object;
        foreach (bool classic in new[] { false, true })
        {
            var recipe = new PaperOptimizerAttribute(kind) { Source = "Synthetic fixture", Momentum = 0.85, VelocityIncludesLearningRate = classic };
            var options = PaperOptimizerFactory.CreateFromRecipe(model, recipe).GetOptions();
            if (kind == OptimizerKind.RmsProp)
            {
                var rms = Assert.IsType<RootMeanSquarePropagationOptimizerOptions<double, object, object>>(options);
                Assert.Equal(0.85, rms.Momentum);
                Assert.Equal(0.0, rms.InitialMomentum);
            }
            Assert.Equal(classic, options switch
            {
                MomentumOptimizerOptions<double, object, object> momentum => momentum.VelocityIncludesLearningRate,
                RootMeanSquarePropagationOptimizerOptions<double, object, object> rmsProp => rmsProp.VelocityIncludesLearningRate,
                _ => throw new InvalidOperationException($"unexpected options {options.GetType().Name}"),
            });
        }
    }

    /// <summary>
    /// The state of a classic-form optimizer as 0.236.1 wrote it: the velocity under its old name, and options that know
    /// nothing of the velocity form. Both names keep their length, so every length prefix stays right.
    /// </summary>
    internal static byte[] AsWrittenBy0236(byte[] state)
    {
        byte[] result = Replace(state, "\"VelocityIncludesLearningRate\"", "\"UnknownToThatVersionOfAiDotNet\"".Substring(0, 29) + "\"");
        return Replace(result, "_tapeMomentum", "_tapeVelocity");
    }

    private static byte[] Replace(byte[] data, string from, string to)
    {
        byte[] old = System.Text.Encoding.UTF8.GetBytes(from), replacement = System.Text.Encoding.UTF8.GetBytes(to);
        Assert.Equal(old.Length, replacement.Length);
        var result = (byte[])data.Clone();
        int found = 0;
        for (int i = 0; i + old.Length <= data.Length; i++)
        {
            if (!data.AsSpan(i, old.Length).SequenceEqual(old)) continue;
            replacement.CopyTo(result, i);
            found++;
        }

        Assert.True(found > 0, $"the saved state does not contain {from}.");
        return result;
    }
}
