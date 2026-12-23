namespace AiDotNet.TextToSpeech.FrontEnd;

/// <summary>The notice for models that train behind a frozen, pretrained text encoder which was never loaded.</summary>
internal static class FrozenTextEncoder
{
    /// <summary>Tells the user that <paramref name="encoder"/> keeps its random starting weights while the rest of the model trains.</summary>
    /// <param name="model">The model's name.</param>
    /// <param name="encoder">The encoder's name.</param>
    /// <param name="loader">The method that loads the encoder's weights.</param>
    /// <param name="alternative">What else gives the encoder trained weights, as an instruction; null when only the loader does.</param>
    public static void WarnOfRandomWeights(string model, string encoder, string loader, string? alternative) =>
        System.Diagnostics.Trace.TraceWarning(
            $"{model} trains with a frozen {encoder}, and no {encoder} weights were loaded with {loader}. Unless they were set in another way, "
            + $"the encoder keeps its random starting weights. Call {loader} first{(alternative is null ? "" : ", or " + alternative)}.");
}
