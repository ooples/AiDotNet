namespace AiDotNet.Enums;

/// <summary>
/// The adapter a LoRA configuration puts on each target layer.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> all of these teach a finished model something new by training a small add-on and
/// leaving the model itself alone. They differ in the shape of the add-on.</para>
/// </remarks>
public enum LoRAAdapterKind
{
    /// <summary>LoRA (Hu et al. 2021): a low-rank update <c>A B</c>.</summary>
    LoRA,

    /// <summary>LoRA+ (Hayou et al. 2024): LoRA whose B factor learns faster than its A factor.</summary>
    LoRAPlus,

    /// <summary>DoRA (Liu et al. 2024): LoRA on the direction of the weights, with a trained magnitude.</summary>
    DoRA,

    /// <summary>AdaLoRA (Zhang et al. 2023): LoRA that drops the ranks that matter least.</summary>
    AdaLoRA,

    /// <summary>VeRA (Kopiczko et al. 2024): fixed random factors shared by all layers, with two trained vectors per layer.</summary>
    VeRA,

    /// <summary>LoHa (Hyeon-Woo et al. 2022): the element-wise product of two low-rank updates.</summary>
    LoHa,

    /// <summary>LoKr: a Kronecker-product update.</summary>
    LoKr,

    /// <summary>QLoRA (Dettmers et al. 2023): LoRA on a base layer stored in 4 bits.</summary>
    QLoRA
}
