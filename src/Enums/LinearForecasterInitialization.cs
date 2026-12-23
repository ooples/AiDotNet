namespace AiDotNet.Enums;

/// <summary>The weights a DLinear or NLinear model starts training from.</summary>
public enum LinearForecasterInitialization
{
    /// <summary>PyTorch's <c>nn.Linear</c> default, uniform in ±1/√LookbackWindow: what the authors' code trains from.</summary>
    Uniform = 0,

    /// <summary>
    /// Every weight 1/LookbackWindow, so the first forecast is the average of what the map reads. The offsets start as in
    /// <see cref="Uniform"/>.
    /// </summary>
    /// <remarks>
    /// This is the authors' variant for looking at trained weights: models/DLinear.py and models/NLinear.py in
    /// cure-lab/LTSF-Linear carry these lines commented out, "if you want to visualize the weights". Weights that start equal
    /// show a clean pattern after training, such as the length of the season.
    /// </remarks>
    Average = 1,
}
