using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.PhysicsInformed.Options;

/// <summary>
/// Configuration of the advection-diffusion equation <c>∂c/∂t + v·∇c = D∇²c + S</c>.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> The equation describes a substance that is carried along by a flow (advection, with
/// velocity <see cref="Velocity"/>) while it also spreads out (diffusion, with coefficient
/// <see cref="DiffusionCoefficient"/>), and is added or removed at a constant rate (<see cref="SourceTerm"/>).
/// The number of velocity components sets the number of spatial dimensions: one value models a line (inputs
/// <c>[x, t]</c>), two a plane (<c>[x, y, t]</c>), three a volume (<c>[x, y, z, t]</c>).
/// </para>
/// <para>
/// The dimension is part of the configuration rather than of a constructor overload, so a 2D equation cannot be
/// built by accident as a 1D one whose second velocity is read as the source term.
/// </para>
/// </remarks>
public class AdvectionDiffusionOptions<T>
{
    private static readonly INumericOperations<T> Ops = MathHelper.GetNumericOperations<T>();

    /// <summary>
    /// Gets or sets the diffusion coefficient D (finite, non-negative). Default: <c>0.1</c>.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> How fast the substance spreads from high to low concentration. Zero gives pure
    /// advection (the profile is carried along unchanged).</para>
    /// </remarks>
    public T DiffusionCoefficient { get; set; } = Ops.FromDouble(0.1);

    /// <summary>
    /// Gets or sets the advection velocity, one finite component per spatial axis (1 to 3 components).
    /// Default: <c>[1.0]</c> (a 1D equation).
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> How fast and in which direction the flow carries the substance. Its length is
    /// the number of spatial dimensions of the equation.</para>
    /// </remarks>
    public T[] Velocity { get; set; } = new[] { Ops.One };

    /// <summary>
    /// Gets or sets the constant source (positive) or sink (negative) term S (finite). Default: <c>0</c>.
    /// </summary>
    public T SourceTerm { get; set; } = Ops.Zero;

    /// <summary>
    /// Throws when a value on this instance cannot describe a well-posed equation.
    /// </summary>
    /// <exception cref="ArgumentNullException"><see cref="Velocity"/> is null.</exception>
    /// <exception cref="ArgumentOutOfRangeException">A coefficient is NaN or infinite, D is negative, or
    /// <see cref="Velocity"/> does not have 1 to 3 components.</exception>
    public void Validate()
    {
        RequireFinite(DiffusionCoefficient, nameof(DiffusionCoefficient));
        if (Ops.LessThan(DiffusionCoefficient, Ops.Zero))
        {
            throw new ArgumentOutOfRangeException(nameof(DiffusionCoefficient), DiffusionCoefficient,
                "The diffusion coefficient must be non-negative.");
        }

        if (Velocity is null) throw new ArgumentNullException(nameof(Velocity));
        if (Velocity.Length < 1 || Velocity.Length > 3)
        {
            throw new ArgumentOutOfRangeException(nameof(Velocity), Velocity.Length,
                "The velocity must have one component per spatial axis: 1, 2 or 3 components.");
        }

        for (int i = 0; i < Velocity.Length; i++)
        {
            RequireFinite(Velocity[i], $"{nameof(Velocity)}[{i}]");
        }

        RequireFinite(SourceTerm, nameof(SourceTerm));
    }

    private static void RequireFinite(T value, string name)
    {
        if (Ops.IsNaN(value) || Ops.IsInfinity(value))
        {
            throw new ArgumentOutOfRangeException(name, value, $"{name} must be finite.");
        }
    }
}
