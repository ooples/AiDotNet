using System;
using System.Collections.Generic;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNetTests.UnitTests.Optimizers;

/// <summary>
/// Verifies bit-exact parity between eager <see cref="NesterovAcceleratedGradientOptimizer{T,TInput,TOutput}"/>
/// and the compiled <c>FusedOptimizer</c> SGDMomentum+Nesterov kernel across AVX2 vector lanes and scalar tails
/// for both <see cref="float"/> and <see cref="double"/>.
/// </summary>
public class NesterovFmaParityTests
{
    [Theory]
    [InlineData(1)]
    [InlineData(3)]
    [InlineData(7)]
    [InlineData(8)]
    [InlineData(9)]
    [InlineData(15)]
    [InlineData(23)]
    [InlineData(37)]
    public void EagerNagFloat_MatchesFusedOptimizerBitExactly(int length)
    {
        const int steps = 25;
        const double lr = 0.037f;
        const double mom = 0.89f;
        var rng = RandomHelper.CreateSeededRandom(343800 + length);
        var w0 = new float[length];
        for (int i = 0; i < length; i++)
            w0[i] = (float)(rng.NextDouble() * 2.0 - 1.0);

        var grads = new float[steps][];
        for (int s = 0; s < steps; s++)
        {
            grads[s] = new float[length];
            for (int i = 0; i < length; i++)
                grads[s][i] = (float)((rng.NextDouble() * 2.0 - 1.0) * 0.05);
        }

        var options = new NesterovAcceleratedGradientOptimizerOptions<float, Tensor<float>, Tensor<float>>
        {
            InitialLearningRate = lr,
            InitialMomentum = mom,
            UseAdaptiveLearningRate = false,
            UseAdaptiveMomentum = false,
        };
        var eagerOpt = new NesterovAcceleratedGradientOptimizer<float, Tensor<float>, Tensor<float>>(null, options);
        Assert.True(NeuralNetworkBase<float>.TryMapToFusedOptimizerConfig(eagerOpt, out var config));

        // Compiled fused optimizer path
        var engine = new CpuEngine();
        var wFused = new Tensor<float>(new[] { length }, new Vector<float>((float[])w0.Clone()));
        var gFused = new Tensor<float>(new[] { length });
        ICompiledTrainingPlan<float> plan;
        using (var scope = GraphMode.Enable())
        {
            engine.ReduceSum(engine.TensorMultiply(wFused, gFused), null);
            plan = scope.CompileTraining(new[] { wFused });
        }
        using (plan)
        {
            plan.ConfigureOptimizer(config.Type, config.LearningRate, config.Beta1, config.Beta2, config.Epsilon, config.WeightDecay, config.Extras);
            for (int s = 0; s < steps; s++)
            {
                for (int i = 0; i < length; i++) gFused[i] = grads[s][i];
                plan.Step();
            }
        }

        // Eager tape optimizer path
        var wEager = new Tensor<float>(new[] { length }, new Vector<float>((float[])w0.Clone()));
        for (int s = 0; s < steps; s++)
        {
            var gStep = new Tensor<float>(new[] { length }, new Vector<float>((float[])grads[s].Clone()));
            eagerOpt.Step(new TapeStepContext<float>(
                new[] { wEager },
                new Dictionary<Tensor<float>, Tensor<float>> { [wEager] = gStep },
                0f));
        }

        for (int i = 0; i < length; i++)
        {
            int fusedBits = BitConverter.ToInt32(BitConverter.GetBytes(wFused[i]), 0);
            int eagerBits = BitConverter.ToInt32(BitConverter.GetBytes(wEager[i]), 0);
            Assert.True(fusedBits == eagerBits,
                $"float length={length} idx={i}: fused={wFused[i]:R} (0x{fusedBits:X8}) != eager={wEager[i]:R} (0x{eagerBits:X8})");
        }
    }

    [Theory]
    [InlineData(1)]
    [InlineData(3)]
    [InlineData(4)]
    [InlineData(5)]
    [InlineData(11)]
    [InlineData(19)]
    public void EagerNagDouble_MatchesFusedOptimizerBitExactly(int length)
    {
        const int steps = 25;
        const double lr = 0.037f;
        const double mom = 0.89f;
        var rng = RandomHelper.CreateSeededRandom(343900 + length);
        var w0 = new double[length];
        for (int i = 0; i < length; i++)
            w0[i] = rng.NextDouble() * 2.0 - 1.0;

        var grads = new double[steps][];
        for (int s = 0; s < steps; s++)
        {
            grads[s] = new double[length];
            for (int i = 0; i < length; i++)
                grads[s][i] = (rng.NextDouble() * 2.0 - 1.0) * 0.05;
        }

        var options = new NesterovAcceleratedGradientOptimizerOptions<double, Tensor<double>, Tensor<double>>
        {
            InitialLearningRate = lr,
            InitialMomentum = mom,
            UseAdaptiveLearningRate = false,
            UseAdaptiveMomentum = false,
        };
        var eagerOpt = new NesterovAcceleratedGradientOptimizer<double, Tensor<double>, Tensor<double>>(null, options);
        Assert.True(NeuralNetworkBase<double>.TryMapToFusedOptimizerConfig(eagerOpt, out var config));

        // Compiled fused optimizer path
        var engine = new CpuEngine();
        var wFused = new Tensor<double>(new[] { length }, new Vector<double>((double[])w0.Clone()));
        var gFused = new Tensor<double>(new[] { length });
        ICompiledTrainingPlan<double> plan;
        using (var scope = GraphMode.Enable())
        {
            engine.ReduceSum(engine.TensorMultiply(wFused, gFused), null);
            plan = scope.CompileTraining(new[] { wFused });
        }
        using (plan)
        {
            plan.ConfigureOptimizer(config.Type, config.LearningRate, config.Beta1, config.Beta2, config.Epsilon, config.WeightDecay, config.Extras);
            for (int s = 0; s < steps; s++)
            {
                for (int i = 0; i < length; i++) gFused[i] = grads[s][i];
                plan.Step();
            }
        }

        // Eager tape optimizer path
        var wEager = new Tensor<double>(new[] { length }, new Vector<double>((double[])w0.Clone()));
        for (int s = 0; s < steps; s++)
        {
            var gStep = new Tensor<double>(new[] { length }, new Vector<double>((double[])grads[s].Clone()));
            eagerOpt.Step(new TapeStepContext<double>(
                new[] { wEager },
                new Dictionary<Tensor<double>, Tensor<double>> { [wEager] = gStep },
                0.0));
        }

        for (int i = 0; i < length; i++)
        {
            long fusedBits = BitConverter.DoubleToInt64Bits(wFused[i]);
            long eagerBits = BitConverter.DoubleToInt64Bits(wEager[i]);
            Assert.True(fusedBits == eagerBits,
                $"double length={length} idx={i}: fused={wFused[i]:R} (0x{fusedBits:X16}) != eager={wEager[i]:R} (0x{eagerBits:X16})");
        }
    }
}
