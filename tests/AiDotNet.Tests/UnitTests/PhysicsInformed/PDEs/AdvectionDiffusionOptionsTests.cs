using AiDotNet.PhysicsInformed.Interfaces;
using AiDotNet.PhysicsInformed.Options;
using AiDotNet.PhysicsInformed.PDEs;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.Helpers;
using Xunit;

namespace AiDotNet.Tests.UnitTests.PhysicsInformed.PDEs;

/// <summary>
/// Regression tests for issue #2913 item 2: the advection-diffusion equation takes its dimension from the options'
/// velocity length, so a 2D configuration can no longer be built as a 1D equation with the y-velocity read as S.
/// </summary>
public class AdvectionDiffusionOptionsTests
{
    private static PDEDerivatives<double> Derivatives(int inputs, Func<int, double> first, Func<int, double> second)
    {
        var d1 = new double[1, inputs];
        var d2 = new double[1, inputs, inputs];
        for (int i = 0; i < inputs; i++)
        {
            d1[0, i] = first(i);
            d2[0, i, i] = second(i);
        }

        return new PDEDerivatives<double>
        {
            FirstDerivatives = PdeTestTensors.From(d1),
            SecondDerivatives = PdeTestTensors.From(d2),
        };
    }

    [Theory(Timeout = 60000)]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    public async Task Residual_MatchesHandComputedValue(int dimensions)
    {
        await Task.Yield();
        double d = 0.3, s = 0.25;
        var velocity = new[] { 1.5, -0.5, 0.75 }.Take(dimensions).ToArray();
        var pde = new AdvectionDiffusionEquation<double>(
            new AdvectionDiffusionOptions<double> { DiffusionCoefficient = d, Velocity = velocity, SourceTerm = s });

        Assert.Equal(dimensions + 1, pde.InputDimension);

        // c_{x_i} = 0.2 (i + 1), c_{x_i x_i} = -0.4 (i + 1), c_t = 0.9 (the time input is last).
        var derivatives = Derivatives(dimensions + 1, i => i == dimensions ? 0.9 : 0.2 * (i + 1), i => i == dimensions ? 7.0 : -0.4 * (i + 1));
        double expected = 0.9 - s;
        for (int i = 0; i < dimensions; i++)
        {
            expected += velocity[i] * 0.2 * (i + 1) - d * (-0.4 * (i + 1));
        }

        var inputs = new Vector<double>(new double[dimensions + 1]);
        var outputs = new Vector<double>(new double[] { 1.0 });
        Assert.Equal(expected, pde.ComputeResidual(inputs, outputs, derivatives), 12);

        var gradient = pde.ComputeResidualGradient(inputs, outputs, derivatives);
        Assert.Equal(1.0, gradient.FirstDerivatives[0, dimensions], 12);
        for (int i = 0; i < dimensions; i++)
        {
            Assert.Equal(velocity[i], gradient.FirstDerivatives[0, i], 12);
            Assert.Equal(-d, gradient.SecondDerivatives[0, i, i], 12);
        }
    }

    [Fact(Timeout = 60000)]
    public async Task TwoVelocityComponents_BuildTheTwoDimensionalEquation()
    {
        await Task.Yield();
        var pde = new AdvectionDiffusionEquation<double>(
            new AdvectionDiffusionOptions<double> { DiffusionCoefficient = 0.1, Velocity = new[] { 1.0, 0.5 } });
        Assert.Equal(3, pde.InputDimension);
        Assert.StartsWith("2D", pde.Name);

        // Exact 2D solution from the issue: c = exp(-D (k1^2 + k2^2) t) sin(k1 (x - vx t)) sin(k2 (y - vy t)).
        double dc = 0.1, vx = 1.0, vy = 0.5, k1 = 2, k2 = 1, x = 0.3, y = 0.7, t = 0.2;
        double decay = Math.Exp(-dc * (k1 * k1 + k2 * k2) * t);
        double sx = Math.Sin(k1 * (x - vx * t)), cx = Math.Cos(k1 * (x - vx * t));
        double sy = Math.Sin(k2 * (y - vy * t)), cy = Math.Cos(k2 * (y - vy * t));
        double c = decay * sx * sy;
        double cX = decay * k1 * cx * sy, cY = decay * k2 * sx * cy;
        double cXX = -k1 * k1 * c, cYY = -k2 * k2 * c;
        double cT = -dc * (k1 * k1 + k2 * k2) * c - vx * cX - vy * cY;
        var derivatives = Derivatives(3, i => i switch { 0 => cX, 1 => cY, _ => cT }, i => i switch { 0 => cXX, 1 => cYY, _ => 0.0 });

        double residual = pde.ComputeResidual(new Vector<double>(new[] { x, y, t }), new Vector<double>(new[] { c }), derivatives);
        Assert.True(Math.Abs(residual) < 1e-12, $"residual {residual}");
    }

    public static IEnumerable<object[]> InvalidOptions() => new[]
    {
        new object[] { new AdvectionDiffusionOptions<double> { DiffusionCoefficient = -0.1 } },
        new object[] { new AdvectionDiffusionOptions<double> { DiffusionCoefficient = double.NaN } },
        new object[] { new AdvectionDiffusionOptions<double> { Velocity = Array.Empty<double>() } },
        new object[] { new AdvectionDiffusionOptions<double> { Velocity = new[] { 1.0, 2.0, 3.0, 4.0 } } },
        new object[] { new AdvectionDiffusionOptions<double> { Velocity = new[] { 1.0, double.PositiveInfinity } } },
        new object[] { new AdvectionDiffusionOptions<double> { SourceTerm = double.NegativeInfinity } },
    };

    [Theory(Timeout = 60000)]
    [MemberData(nameof(InvalidOptions))]
    public async Task InvalidOptions_Throw(AdvectionDiffusionOptions<double> options)
    {
        await Task.Yield();
        Assert.Throws<ArgumentOutOfRangeException>(() => new AdvectionDiffusionEquation<double>(options));
    }

    [Fact(Timeout = 60000)]
    public async Task OptionsAreCopied_SoLaterChangesDoNotAffectTheEquation()
    {
        await Task.Yield();
        var options = new AdvectionDiffusionOptions<double> { Velocity = new[] { 1.0, 0.5 } };
        var pde = new AdvectionDiffusionEquation<double>(options);
        options.Velocity[1] = 99.0;
        var gradient = pde.ComputeResidualGradient(
            new Vector<double>(new double[3]), new Vector<double>(new[] { 0.0 }), Derivatives(3, _ => 0.0, _ => 0.0));
        Assert.Equal(0.5, gradient.FirstDerivatives[0, 1], 12);
    }
}
